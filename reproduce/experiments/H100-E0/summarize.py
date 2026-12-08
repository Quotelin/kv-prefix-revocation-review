"""Validate Qwen prefix provenance and summarize measured first-token latency."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median, stdev

MEASURED_CONDITIONS = {"memory", "restore", "empty"}


def run_rows(directory):
    config = json.loads((directory / "config.json").read_text())
    inputs = {
        (length, seed)
        for length in config["prompt_lengths"]
        for seed in config["prompt_seeds"]
    }
    measurements = {}
    for phase in ("populate", "restore", "empty"):
        for line in (directory / f"{phase}.jsonl").read_text().splitlines():
            measurement = json.loads(line)
            condition = measurement["condition"]
            if condition not in MEASURED_CONDITIONS:
                continue
            key = (measurement["prompt_tokens"], measurement["seed"], condition)
            if key in measurements:
                raise ValueError(f"duplicate observation {key}")
            measurements[key] = measurement
    if set(measurements) != {(*key, condition) for key in inputs
                            for condition in MEASURED_CONDITIONS}:
        raise ValueError("incomplete matched first-token observations")

    observations = []
    for length, seed in sorted(inputs):
        compared = [measurements[length, seed, condition]
                    for condition in sorted(MEASURED_CONDITIONS)]
        if len({tuple(row["generated_tokens"]) for row in compared}) != 1:
            raise ValueError(f"generated-token mismatch for {length} prompt tokens, seed {seed}")
        for row in compared:
            if row["condition"] == "empty":
                expected = row["cached_tokens"] == 0
            else:
                expected = row["cached_tokens"] >= length - config["block_size"]
            if not expected:
                raise ValueError(f"unexpected cache hit count in {row}")
            observations.append(row)

    output = []
    for length in sorted(config["prompt_lengths"]):
        for condition in sorted(MEASURED_CONDITIONS):
            subset = [row for row in observations if row["prompt_tokens"] == length
                      and row["condition"] == condition]
            times = [row["ttft_ms"] for row in subset]
            if len(times) != 3:
                raise ValueError("the configured E0 protocol requires three prompt seeds")
            center = mean(times)
            # Two-sided 95% Student t interval with n - 1 = 2 degrees of freedom.
            half_width = 4.302652729911275 * stdev(times) / math.sqrt(len(times))
            output.append({
                "prompt_tokens": length, "condition": condition, "seeds": len(times),
                "median_ttft_ms": median(times), "mean_ttft_ms": center,
                "mean_ttft_95ci_low_ms": center - half_width,
                "mean_ttft_95ci_high_ms": center + half_width,
                "minimum_cached_tokens": min(row["cached_tokens"] for row in subset),
                "maximum_cached_tokens": max(row["cached_tokens"] for row in subset),
            })
    sample_rows = [{
        "prompt_tokens": row["prompt_tokens"],
        "seed": row["seed"],
        "condition": row["condition"],
        "ttft_ms": row["ttft_ms"],
        "cached_tokens": row["cached_tokens"],
        "generated_token_ids": " ".join(map(str, row["generated_tokens"])),
    } for row in observations]
    return output, sample_rows


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples-out", type=Path)
    args = parser.parse_args()
    summary, samples = run_rows(args.run)
    write_csv(args.out, summary)
    if args.samples_out:
        write_csv(args.samples_out, samples)


if __name__ == "__main__":
    main()
