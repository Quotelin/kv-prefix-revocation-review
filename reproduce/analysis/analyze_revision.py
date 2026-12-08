"""Rebuild Spark v2 confidence intervals, payload check and host-tier fit."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import median

import matplotlib
import numpy as np

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / "experiments"
CLEAN = EXPERIMENTS / "SPARK-E5/results/clean-confirmation"
CONTROLS = EXPERIMENTS / "SPARK-PREFIX-CONTROLS/results"
CPU_SWEEP = CONTROLS / "crossover/crossover-summary.csv"
CPU_CONTROL = CONTROLS / "cpu/cpu-summary.csv"
AES = EXPERIMENTS / "SPARK-E5-SUPPLEMENT/ablation/spark-arm-aes-gcm-cpu-5.csv"


def rows(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def bootstrap(rounds_path):
    design = json.loads((CLEAN / "repeat-config.json").read_text())
    routes = ("stock_restore_ms", "managed_restore_ms", "recompute_ms")
    samples = defaultdict(dict)
    for row in rows(CLEAN / "paired-samples.csv"):
        order = row["first_restore"]
        key = int(row["round"]), int(row["seed"])
        if key in samples[order]:
            raise ValueError(f"duplicate clean sample {key}")
        triplet = {route: float(row[route]) for route in routes}
        triplet["protected_minus_recompute_ms"] = triplet["managed_restore_ms"] - triplet["recompute_ms"]
        triplet["protected_minus_native_ms"] = triplet["managed_restore_ms"] - triplet["stock_restore_ms"]
        samples[order][key] = triplet
    strata = {}
    pair_medians = []
    for order, observations in samples.items():
        groups = defaultdict(dict)
        for (round_index, seed), values in observations.items():
            if design["first_restore_by_round"][round_index - 1] != order:
                raise ValueError("sample order does not match the protocol")
            groups[round_index][seed] = values
        strata[order] = []
        for index, seeds in groups.items():
            values = {metric: median(row[metric] for row in seeds.values()) for metric in next(iter(seeds.values()))}
            strata[order].append(values)
            pair_medians.append({"round": index, "first_restore": order, **values})
        if len(groups) != 2 or any(len(seeds) != 3 for seeds in groups.values()):
            raise ValueError("unexpected clean cohort replication")
    if set(strata) != {"stock", "managed"}:
        raise ValueError("incomplete clean cohort")
    with rounds_path.open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(pair_medians[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(pair_medians, key=lambda row: row["round"]))
    rounds = [row for stratum in strata.values() for row in stratum]
    rng = Random(design["bootstrap_seed"])
    draws = [[rng.choice(group) for group in strata.values() for _ in group]
             for _ in range(design["bootstrap_draws"])]
    return {
        "process_pairs": len(rounds), "prompt_seeds_per_pair": 3, "pairs_by_first_restore": {"stock": 2, "managed": 2},
        "resampling_unit": "joint median across matched prompt seeds for each process pair; stratified by first restore",
        "seed": design["bootstrap_seed"], "draws": len(draws), "source": str((CLEAN / "paired-samples.csv").relative_to(ROOT)),
        "metrics": {metric: {
            "median": median(row[metric] for row in rounds),
            "order_stratified_percentile_95_interval": [
                float(q) for q in np.quantile([median(pair[metric] for pair in sample) for sample in draws], [0.025, 0.975])
            ],
            "process_pair_medians": [row[metric] for row in rounds],
        } for metric in rounds[0]},
    }


def payload_check(model_config):
    cfg_bytes = model_config.read_bytes()
    approved_hash = json.loads((CLEAN / "model-files-sha256.json").read_text())["config.json"]
    observed_hash = hashlib.sha256(cfg_bytes).hexdigest()
    if observed_hash != approved_hash:
        raise ValueError("the model config does not match Spark's archived model hash")
    config = json.loads(cfg_bytes)
    fields = {name: config[name] for name in ("num_hidden_layers", "num_key_value_heads", "head_dim")}
    kv_bytes = 2 * 2 * int(np.prod(list(fields.values())))
    row, = [row for row in rows(AES) if int(row["chunk_bytes"]) == 1 << 20]
    seal_rate = float(row["seal_GBps_median"])
    return {
        "config_sha256": observed_hash, **fields, "bf16_element_bytes": 2,
        "kv_bytes_per_token": kv_bytes, "prefix_tokens": 2048,
        "prefix_bytes": 2048 * kv_bytes, "prefix_mib": 2048 * kv_bytes / (1 << 20),
        "seal_GB_per_second": seal_rate, "seal_rate_source": str(AES.relative_to(ROOT)),
        "ideal_seal_ms": 2048 * kv_bytes / (seal_rate * 1e6),
    }


def fit(payload, figure_path):
    sweep = rows(CPU_SWEEP)
    total = 2048
    points = [(int(row["planned_reuse_tokens"]), float(row["median_paired_read_minus_cold_ms"]))
              for row in sweep if int(row["prompt_tokens"]) == total and int(row["verified_seeds"]) == 3]
    points = [(h, delta) for h, delta in points if h > 0]
    training, held_out = points[:-1], points[-1]
    if held_out[0] != total:
        raise ValueError("missing the full-reuse checkpoint")
    x, y = np.array(training).T
    slope, setup = map(float, np.polyfit(x, y, 1))
    prediction = setup + slope * held_out[0]
    control = {int(row["prompt_tokens"]): float(row["median_ttft_ms"])
               for row in rows(CPU_CONTROL) if row["condition"] == "cold"}
    prefill_ms_per_token = (control[8192] - control[2048]) / (8192 - 2048)
    implied_ms_per_token = prefill_ms_per_token + slope
    if implied_ms_per_token <= 0:
        raise ValueError("fit and proxy prefill rate imply a nonphysical service rate")
    figure, ax = plt.subplots(figsize=(6.7, 3.6), layout="constrained")
    samples = np.linspace(0, total, 100)
    ax.plot(samples, setup + slope * samples, color="#23546f", label="Fit on partial reuse")
    ax.scatter(x, y, color="#23546f", edgecolor="white", s=50, zorder=4, label="Fit observations")
    ax.scatter(*held_out, marker="D", color="#b85b34", s=46, zorder=4, label="Held-out full reuse")
    ax.axhline(0, color="#777", linewidth=.8)
    ax.set(xlabel="Reusable prefix (tokens)", ylabel="Host read minus recompute (ms)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=.24)
    figure.savefig(figure_path, metadata={"CreationDate": None})
    return {
        "prompt_tokens": total, "route": "logical host tier", "input": str(CPU_SWEEP.relative_to(ROOT)),
        "prefill_proxy_source": str(CPU_CONTROL.relative_to(ROOT)),
        "fit_samples": [{"prefix_tokens": h, "observed_ms": delta, "predicted_ms": setup + slope * h}
                        for h, delta in training],
        "intercept_ms": setup, "combined_slope_ms_per_token": slope,
        "predicted_break_even_tokens": -setup / slope,
        "prefill_proxy_tokens_per_ms": 1 / prefill_ms_per_token,
        "conditional_host_rate_GB_per_second": payload["kv_bytes_per_token"] / implied_ms_per_token / 1e6,
        "held_out": {"prefix_tokens": held_out[0], "observed_ms": held_out[1], "predicted_ms": prediction,
                     "absolute_error_ms": abs(prediction - held_out[1])},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    options.out.mkdir(parents=True, exist_ok=True)
    payload = payload_check(options.model_config)
    data = {"clean_bootstrap": bootstrap(options.out / "clean-pair-medians.csv"), "payload_check": payload,
            "host_fit": fit(payload, options.out / "crossover-fit.pdf")}
    (options.out / "analysis.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
