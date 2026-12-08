"""Validate provenance and summarize independent counterbalanced E5 rounds."""

import argparse
import csv
import json
import re
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import median

CONDITIONS = ("stock-restore", "managed-restore", "recompute")


def digest(path):
    total = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            total.update(chunk)
    return total.hexdigest()


def percentile(samples, fraction):
    point = (len(samples) - 1) * fraction
    lower = int(point)
    upper = min(lower + 1, len(samples) - 1)
    return samples[lower] + (point - lower) * (samples[upper] - samples[lower])


def resampling_band(by_order, seed, draws):
    rng = Random(seed)
    replicates = sorted(
        median([rng.choice(values) for values in by_order.values() for _ in values])
        for _ in range(draws)
    )
    return [round(percentile(replicates, q), 6) for q in (0.025, 0.975)]


def engine_pid(log):
    pids = set(re.findall(r"\(EngineCore pid=(\d+)\)", log.read_text()))
    if len(pids) != 1:
        raise RuntimeError(f"expected one engine process in {log}")
    return int(pids.pop())


def read_round(run, index, first):
    root = run / f"round-{index}"
    summary = json.loads((root / "summary.json").read_text())
    opposite = "managed" if first == "stock" else "stock"
    with (root / "phase-order.csv").open(newline="") as source:
        order = list(csv.reader(source))
    if [phase for phase, _ in order] != [f"{first}-restore", "recompute", f"{opposite}-restore"]:
        raise RuntimeError(f"round {index} order did not match its plan")
    for path in ("stock", "managed", "stock-populate.json", "managed-populate.json"):
        if (root / path).resolve(strict=True) != (run / path).resolve(strict=True):
            raise RuntimeError(f"round {index} does not use the original run corpus")

    processes = []
    records = {}
    for phase, stamp in order:
        record = root / f"{phase}.json"
        payload = json.loads(record.read_text())
        parser = {row["seed"]: row for row in payload["requests"] if not row["warmup"]}
        if summary["matched_seeds"] != sorted(parser):
            raise RuntimeError(f"round {index} {phase} changed the measured prompt seeds")
        if phase.endswith("restore"):
            populated = json.loads((run / phase.replace("-restore", "-populate")).with_suffix(".json").read_text())
            if (
                payload["storage_files"] != populated["storage_files"]
                or payload["storage_logical_bytes"] != populated["storage_logical_bytes"]
                or payload["snapshot_logical_bytes"] != populated["snapshot_logical_bytes"]
            ):
                raise RuntimeError(f"round {index} {phase} changed the populated layout")
        records[phase] = parser
        processes.append({
            "phase": phase, "start_utc": stamp, "driver_pid": payload["driver_process"],
            "engine_pid": engine_pid(root / f"{phase}.log"), "record_sha256": digest(record),
        })

    samples = []
    for seed in summary["matched_seeds"]:
        output_ids = {tuple(records[phase][seed]["generated_token_ids"]) for phase in CONDITIONS}
        if len(output_ids) != 1:
            raise RuntimeError(f"round {index} seed {seed} generation changed")
        output_ids = output_ids.pop()
        fields = {
            "round": index, "first_restore": first, "seed": seed,
            "generated_token_ids_sha256": sha256(json.dumps(output_ids).encode()).hexdigest(),
        }
        for phase in CONDITIONS:
            fields[f"{phase.replace('-', '_')}_ms"] = round(records[phase][seed]["ttft_ms"], 6)
        fields["managed_minus_stock_ms"] = round(fields["managed_restore_ms"] - fields["stock_restore_ms"], 6)
        samples.append(fields)
    return summary, processes, samples


def write_csv(path, rows):
    with path.open("x", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(run):
    config = json.loads((run / "repeat-config.json").read_text())
    order = config["first_restore_by_round"]
    if order.count("stock") != order.count("managed") or set(order) != {"stock", "managed"}:
        raise RuntimeError("repeat order is not balanced")
    rows, samples, provenance = [], [], []
    differences = defaultdict(list)
    for index, first in enumerate(order, 1):
        result, processes, pairs = read_round(run, index, first)
        samples.extend(pairs)
        provenance.extend({"round": index, **process} for process in processes)
        delta = result["median_paired_managed_minus_stock_ms"]
        differences[first].append(delta)
        rows.append({
            "round": index, "first_restore": first, "seeds": len(pairs),
            **{f"{mode.replace('-', '_')}_median_ms": result["median_ttft_ms"][mode] for mode in CONDITIONS},
            "paired_median_managed_minus_stock_ms": delta,
        })
    if any(len({process[key] for process in provenance}) != len(provenance) for key in ("engine_pid", "driver_pid")):
        raise RuntimeError("benchmark observations did not use independent process starts")

    all_differences = [row["paired_median_managed_minus_stock_ms"] for row in rows]
    summary = {
        "run": run.name,
        "model": result["layout"],
        "prompt_tokens": result["prompt_tokens"],
        "process_pairs": len(rows),
        "restore_processes": 2 * len(rows),
        "recompute_processes": len(rows),
        "shared_populate_processes": 2,
        "seeds_nested_in_each_process_pair": rows[0]["seeds"],
        "median_round_ttft_ms": {
            condition: round(median(row[f"{condition.replace('-', '_')}_median_ms"] for row in rows), 6)
            for condition in CONDITIONS
        },
        "median_round_paired_managed_minus_stock_ms": round(median(all_differences), 6),
        "round_paired_difference_range_ms": [min(all_differences), max(all_differences)],
        "round_paired_median_difference_by_order_ms": {
            name: round(median(values), 6) for name, values in sorted(differences.items())
        },
        "order_stratified_bootstrap_95_percent_band_ms": resampling_band(
            differences, config["bootstrap_seed"], config["bootstrap_draws"]
        ),
        "bootstrap_unit": "median paired seed difference per fresh process pair, stratified by restore order",
        "exact_outputs_and_promotion_counts_each_round": True,
        "per_restore_promotion_blocks": result["per_condition_promotion_blocks"],
        "source_base_commit": (run / "base-commit.txt").read_text().strip(),
        "engine_config_sha256": digest(run / "config.json"),
        "repeat_config_sha256": digest(run / "repeat-config.json"),
        "stock_population_record_sha256": digest(run / "stock-populate.json"),
        "managed_population_record_sha256": digest(run / "managed-populate.json"),
        "gpu": result["gpu"],
        "filesystem": result["filesystem"],
        "packages": result["packages"],
    }
    write_csv(run / "rounds.csv", rows)
    write_csv(run / "paired-samples.csv", samples)
    (run / "round-provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    summarize(parser.parse_args().run)
