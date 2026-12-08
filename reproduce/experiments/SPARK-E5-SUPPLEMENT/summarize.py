"""Qualify Spark lifecycle traces and report serialized request throughput."""

import argparse
import csv
import json
import math
from contextlib import redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import median


H100_SUMMARY = Path(__file__).resolve().parents[1] / "H100-E5-LIFECYCLE" / "summarize.py"
spec = spec_from_file_location("e5_lifecycle_summary", H100_SUMMARY)
lifecycle = module_from_spec(spec)
spec.loader.exec_module(lifecycle)


def metric(samples, value):
    try:
        measurement = float(value.strip())
    except ValueError:
        return
    if math.isfinite(measurement):
        samples.append(measurement)


def summary(values, statistic):
    return statistic(values) if values else None


def board_summary(path):
    watts, utilization, memory = [], [], []
    with path.open(newline="") as source:
        for row in csv.reader(source):
            if len(row) == 4:
                for samples, value in zip((watts, utilization, memory), row[1:]):
                    metric(samples, value)
    return {
        "power_valid_samples": len(watts),
        "utilization_valid_samples": len(utilization),
        "memory_valid_samples": len(memory),
        "board_watts_min": summary(watts, min),
        "board_watts_median": summary(watts, median),
        "board_watts_max": summary(watts, max),
        "gpu_utilization_median_percent": summary(utilization, median),
        "gpu_peak_memory_MiB": summary(memory, max),
    }


def throughput(run, config):
    rows = []
    for index in (1, 2):
        for mode in lifecycle.MODES:
            record = lifecycle.load(run / f"round-{index}" / f"{mode}.json")
            for request in record["requests"]:
                if request["warmup"]:
                    continue
                elapsed = (request["request_finished_ns"] - request["request_start_ns"]) / 1e9
                tokens = len(request["output_token_ids"])
                if elapsed <= 0 or tokens != config["models"]["qwen"]["generation_tokens"]:
                    raise RuntimeError("invalid request duration or generated-token count")
                rows.append({
                    "round": index,
                    "mode": mode,
                    "seed": request["seed"],
                    "generated_tokens": tokens,
                    "request_wall_ms": round(elapsed * 1000, 6),
                    "request_generated_tokens_per_s": round(tokens / elapsed, 6),
                })
    lifecycle.write_csv(run / "generation-throughput.csv", rows)
    result = {}
    for mode in lifecycle.MODES:
        per_pair = [
            median(row["request_generated_tokens_per_s"] for row in rows
                   if row["mode"] == mode and row["round"] == index)
            for index in (1, 2)
        ]
        result[mode] = {
            "median_of_process_pair_medians_tokens_per_s": round(median(per_pair), 6),
            "process_pair_median_range_tokens_per_s": [min(per_pair), max(per_pair)],
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    # GB10 exposes power and utilization independently of optional device memory.
    lifecycle.board_summary = board_summary
    with redirect_stdout(None):
        lifecycle.summarize(args.run)
    result = lifecycle.load(args.run / "summary.json")
    result["run"] = (args.run / "run-id.txt").read_text().strip()
    result["serial_checkpoint_request_output_tokens_per_s"] = throughput(
        args.run, lifecycle.load(args.run / "config.json")
    )
    result["power_scope"] = "nvidia-smi reported GPU power over each engine process phase"
    formatted = json.dumps(result, indent=2) + "\n"
    (args.run / "summary.json").write_text(formatted)
    print(formatted, end="")


if __name__ == "__main__":
    main()
