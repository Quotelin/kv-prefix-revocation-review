"""Verify request-level GPU versus CPU-only prefix provenance."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median, stdev

from summarize import write_csv


def analyze(directory, experiment):
    config = json.loads((directory / "config.json").read_text())
    storage = json.loads((directory / f"{experiment}-storage.json").read_text())
    if storage["block_files"] or storage["block_file_bytes"]:
        raise ValueError("memory experiment unexpectedly produced filesystem blocks")
    phases = (("cold", "gpu_dominant_repeat", "dram") if experiment == "cpu"
              else ("cold", "gpu"))
    keys = {(length, seed, condition) for length in config["prompt_lengths"]
            for seed in config["prompt_seeds"] for condition in phases}
    pairs = {}
    for line in (directory / f"{experiment}.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["condition"] == "memory":
            row["condition"] = "gpu_dominant_repeat"
        if row["condition"] not in phases:
            continue
        key = row["prompt_tokens"], row["seed"], row["condition"]
        if key in pairs:
            raise ValueError(f"duplicate observation {key}")
        pairs[key] = row
    if set(pairs) != keys:
        raise ValueError("missing matched observations")

    samples = []
    for length in sorted(config["prompt_lengths"]):
        for seed in sorted(config["prompt_seeds"]):
            matched = [pairs[length, seed, condition] for condition in phases]
            if len({tuple(row["generated_tokens"]) for row in matched}) != 1:
                raise ValueError(f"generated-token mismatch for {length} prompt tokens, seed {seed}")
            for row in matched:
                sources = row["prompt_sources"]
                threshold = length - config["block_size"]
                if sum(sources.values()) != length:
                    raise ValueError("prompt token sources do not cover the complete request")
                valid_origin = {
                    "cold": sources["computed"] == length and row["cached_tokens"] == 0,
                    "gpu_dominant_repeat": (sources["gpu_hit"] >= threshold
                                            and sources["connector_hit"] <= config["block_size"]),
                    "dram": sources["connector_hit"] >= threshold and sources["gpu_hit"] == 0,
                    "gpu": sources["gpu_hit"] >= threshold and sources["connector_hit"] == 0,
                }
                if not valid_origin[row["condition"]]:
                    raise ValueError(f"unverified prompt provenance in {row}")
                samples.append({
                    "prompt_tokens": length, "seed": seed, "condition": row["condition"],
                    "ttft_ms": row["ttft_ms"], "cached_tokens": row["cached_tokens"],
                    **sources, "generated_token_ids": " ".join(map(str, row["generated_tokens"])),
                })

    summary = []
    for length in sorted(config["prompt_lengths"]):
        for condition in phases:
            selected = [row for row in samples
                        if row["prompt_tokens"] == length and row["condition"] == condition]
            times = [row["ttft_ms"] for row in selected]
            if len(times) != 3:
                raise ValueError("the configured protocol requires three prompt seeds")
            center = mean(times)
            half_width = 4.302652729911275 * stdev(times) / math.sqrt(len(times))
            summary.append({
                "prompt_tokens": length, "condition": condition, "seeds": len(times),
                "median_ttft_ms": median(times), "mean_ttft_ms": center,
                "mean_ttft_95ci_low_ms": center - half_width,
                "mean_ttft_95ci_high_ms": center + half_width,
                "minimum_gpu_hit_tokens": min(row["gpu_hit"] for row in selected),
                "minimum_dram_hit_tokens": min(row["connector_hit"] for row in selected),
            })
    return summary, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--experiment", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples-out", type=Path, required=True)
    args = parser.parse_args()
    summary, samples = analyze(args.run, args.experiment)
    write_csv(args.out, summary)
    write_csv(args.samples_out, samples)


if __name__ == "__main__":
    main()
