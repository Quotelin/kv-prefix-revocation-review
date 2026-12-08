"""Summarize paired CPU reuse latency while retaining unverified trials."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from summarize import write_csv


def source_matches(row, token_count, reusable):
    return row["prompt_sources"] == {
        "computed": token_count - reusable, "gpu_hit": 0, "connector_hit": reusable
    } and row["cached_tokens"] == reusable


def analyze(run):
    config = json.loads((run / "config.json").read_text())
    design = json.loads((run / "crossover-config.json").read_text())
    log = run / "crossover.jsonl"
    records = defaultdict(dict)
    if log.exists():
        for line in log.read_text().splitlines():
            row = json.loads(line)
            condition = row["condition"]
            if condition not in ("recompute", "dram"):
                continue
            key = row["prompt_tokens"], row["planned_reuse_tokens"], row["seed"]
            if condition in records[key]:
                raise ValueError(f"duplicate observation for {key} {condition}")
            records[key][condition] = row

    paired = []
    summary = []
    for case in design["cases"]:
        length = case["prompt_tokens"]
        for reusable in case["reuse_tokens"]:
            rows = []
            for seed in config["prompt_seeds"]:
                record = records[length, reusable, seed]
                cold, dram = record.get("recompute"), record.get("dram")
                failures = []
                if cold is None or dram is None:
                    failures.append("incomplete")
                if cold is not None and not source_matches(cold, length, 0):
                    failures.append("cold-source")
                if dram is not None and not source_matches(dram, length, reusable):
                    failures.append("reuse-source")
                if cold and dram and cold["generated_tokens"] != dram["generated_tokens"]:
                    failures.append("generated-token-mismatch")

                row = {"prompt_tokens": length, "planned_reuse_tokens": reusable,
                       "seed": seed, "verified": not failures, "issues": "|".join(failures)}
                for condition, observation in (("cold", cold), ("read", dram)):
                    row[f"{condition}_ttft_ms"] = observation["ttft_ms"] if observation else ""
                    for source in ("computed", "gpu_hit", "connector_hit"):
                        row[f"{condition}_{source}_tokens"] = (
                            observation["prompt_sources"][source] if observation else ""
                        )
                    row[f"{condition}_generated_token_ids"] = (
                        " ".join(map(str, observation["generated_tokens"])) if observation else ""
                    )
                row["paired_read_minus_cold_ms"] = (
                    dram["ttft_ms"] - cold["ttft_ms"] if not failures else ""
                )
                rows.append(row)
            valid = [row for row in rows if row["verified"]]
            deltas = [row["paired_read_minus_cold_ms"] for row in valid]
            summary.append({
                "prompt_tokens": length, "planned_reuse_tokens": reusable,
                "attempted_seeds": len(rows), "verified_seeds": len(valid),
                "median_cold_ttft_ms": median(row["cold_ttft_ms"] for row in valid) if valid else "",
                "median_read_ttft_ms": median(row["read_ttft_ms"] for row in valid) if valid else "",
                "median_paired_read_minus_cold_ms": median(deltas) if deltas else "",
                "seeds_faster_on_read": sum(delta < 0 for delta in deltas),
            })
            paired.extend(rows)
    return summary, paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples-out", type=Path, required=True)
    args = parser.parse_args()
    summary, samples = analyze(args.run)
    write_csv(args.out, summary)
    write_csv(args.samples_out, samples)


if __name__ == "__main__":
    main()
