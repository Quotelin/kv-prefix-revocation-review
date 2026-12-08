"""Validate paired managed, stock, and recompute measurements and report medians."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

PHASES = ("stock-populate", "managed-populate", "recompute", "managed-restore", "stock-restore")


def summarize(run):
    config = json.loads((run / "config.json").read_text())
    records = {phase: json.loads((run / f"{phase}.json").read_text()) for phase in PHASES}
    if len({record["driver_process"] for record in records.values()}) != len(PHASES):
        raise RuntimeError("all benchmark phases must start a fresh Python engine")
    request_map = {
        phase: {request["seed"]: request for request in record["requests"]}
        for phase, record in records.items()
    }
    first = records[PHASES[0]]
    length = first["prompt_tokens"]
    blocks = first["expected_blocks"]
    expected_seeds = {config["warmup_seed"], *config["prompt_seeds"]}
    count = len(expected_seeds)
    block_bytes = first["model_layout"]["block_bytes"]
    if any(
        record["phase"] != phase or record["model"] != first["model"]
        or record["prompt_tokens"] != length or record["expected_blocks"] != blocks
        or record["model_layout"] != first["model_layout"]
        or set(request_map[phase]) != expected_seeds or len(record["requests"]) != count
        for phase, record in records.items()
    ):
        raise RuntimeError("conditions disagree on workload or model layout")
    stock_files = count * blocks
    if records["stock-populate"]["storage_files"] != stock_files:
        raise RuntimeError("stock persistence inventory mismatch")
    if records["stock-populate"]["storage_logical_bytes"] != stock_files * block_bytes:
        raise RuntimeError("stock persistence bytes mismatch")
    managed_files = records["managed-populate"]["snapshot_logical_bytes"]
    if len(managed_files) != count or any(size <= blocks * block_bytes for size in managed_files.values()):
        raise RuntimeError("managed persistence inventory mismatch")

    samples = []
    for seed, original in request_map[PHASES[0]].items():
        output = original["generated_token_ids"]
        for phase, phase_records in request_map.items():
            request = phase_records[seed]
            cache_hit = phase.endswith("restore")
            expected_cached = length if cache_hit else 0
            expected_promoted = blocks if cache_hit else 0
            if (
                request["cached_tokens"] != expected_cached
                or request["promoted_blocks"] != expected_promoted
                or request["failed_blocks"] != 0
                or request["generated_token_ids"] != output
                or request["warmup"] != (seed == config["warmup_seed"])
            ):
                raise RuntimeError(f"{phase} seed {seed} observed a cache, promotion or generation mismatch")
            if not request["warmup"] and phase in {"stock-restore", "managed-restore", "recompute"}:
                samples.append({
                    "condition": phase, "seed": seed, "prompt_tokens": length,
                    "ttft_ms": round(request["ttft_ms"], 6),
                    "cached_tokens": request["cached_tokens"], "promoted_blocks": request["promoted_blocks"],
                })

    by_seed = {
        seed: {item["condition"]: item["ttft_ms"] for item in samples if item["seed"] == seed}
        for seed in sorted({item["seed"] for item in samples})
    }
    conditions = ("stock-restore", "managed-restore", "recompute")
    summary = {
        "run": run.name, "model": first["model"], "prompt_tokens": length, "block_bytes": block_bytes,
        "layout": first["model_layout"], "fresh_engine_processes": len(PHASES),
        "matched_seeds": sorted(by_seed),
        "median_ttft_ms": {
            condition: round(median(row[condition] for row in by_seed.values()), 6) for condition in conditions
        },
        "median_paired_managed_minus_stock_ms": round(
            median(row["managed-restore"] - row["stock-restore"] for row in by_seed.values()), 6
        ),
        "median_paired_managed_minus_stock_percent": round(
            median(100 * (row["managed-restore"] / row["stock-restore"] - 1) for row in by_seed.values()), 6
        ),
        "stock_files_after_populate": stock_files,
        "stock_logical_bytes_after_populate": records["stock-populate"]["storage_logical_bytes"],
        "managed_files_after_populate": len(managed_files),
        "managed_logical_bytes_after_populate": records["managed-populate"]["storage_logical_bytes"],
        "exact_generated_token_match": True,
        "exact_promotion_count_match": True,
        "per_condition_promotion_blocks": {"stock-restore": blocks, "managed-restore": blocks, "recompute": 0},
        "packages": json.loads((run / "packages.json").read_text()),
        "gpu": (run / "gpu.csv").read_text().strip(),
        "filesystem": (run / "filesystem.txt").read_text().strip(),
    }
    with (run / "samples.csv").open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(samples[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(samples)
    (run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    summarize(parser.parse_args().run)
