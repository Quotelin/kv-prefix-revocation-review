"""Validate E5 lifecycle boundaries and summarize nested process-pair samples."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

MODES = ("stock", "protected")


def load(path):
    return json.loads(path.read_text())


def ms(nanoseconds):
    return round(nanoseconds / 1e6, 6)


def one(events, name):
    matches = [row for row in events if row["event"] == name]
    if len(matches) != 1:
        raise RuntimeError(f"expected exactly one {name} boundary")
    return matches[0]


def read_scope(mode, trace, request, expected, block_bytes):
    events = [row for row in trace if row["scope"] == request["scope"]]
    submits = [row for row in events if row["event"] == "store_submitted"]
    if len({event["pid"] for event in events}) != 1 or not submits:
        raise RuntimeError("scope did not report a trace in one EngineCore process")
    start = min(submits, key=lambda item: item["monotonic_ns"])
    if mode == "stock":
        batches = [row for row in events if row["event"] == "stock_blocks_available"]
        keys = [key for batch in batches for key in batch["keys"]]
        expected_bytes = expected * block_bytes
        if (
            len(keys) != expected or len(set(keys)) != expected
            or any(not batch["success"] or batch["groups"] != [0] for batch in batches)
            or sum(batch["logical_bytes"] for batch in batches) != expected_bytes
        ):
            raise RuntimeError("stock publication did not account for every unique block")
        finish = max(batches, key=lambda item: item["monotonic_ns"])
        durable_ms = ""
        worker_cpu_ms = ""
    else:
        capture = one(events, "managed_capture_ready")
        publish = one(events, "managed_publish_begin")
        durable = one(events, "managed_durable_payload")
        finish = one(events, "managed_reference_available")
        values = [step["monotonic_ns"] for step in (start, capture, publish, durable, finish)]
        if (
            capture["block_count"] != expected or capture["groups"] != [0]
            or durable["logical_bytes"] != request["snapshot_logical_bytes"]
            or values != sorted(values) or publish["tid"] != durable["tid"]
            or durable["logical_bytes"] <= expected * block_bytes
        ):
            raise RuntimeError("protected durable publication boundaries or size were inconsistent")
        expected_bytes = durable["logical_bytes"]
        durable_ms = ms(durable["monotonic_ns"] - start["monotonic_ns"])
        worker_cpu_ms = ms(durable["thread_cpu_ns"] - publish["thread_cpu_ns"])
    wall = finish["monotonic_ns"] - start["monotonic_ns"]
    cpu = finish["process_cpu_ns"] - start["process_cpu_ns"]
    if wall <= 0 or cpu <= 0 or start["monotonic_ns"] < request["request_start_ns"]:
        raise RuntimeError("invalid monotonic publication interval")
    return {
        "seed": request["seed"], "mode": mode, "engine_pid": start["pid"], "blocks": expected,
        "logical_bytes": expected_bytes,
        "publication_boundary": finish["event"],
        "store_submit_to_available_ms": ms(wall),
        "request_start_to_available_ms": ms(finish["monotonic_ns"] - request["request_start_ns"]),
        "available_minus_request_finish_ms": ms(finish["monotonic_ns"] - request["request_finished_ns"]),
        "from_submit_to_payload_fsync_ms": durable_ms,
        "enginecore_process_cpu_ms": ms(cpu),
        "enginecore_mean_cpu_cores": round(cpu / wall, 6),
        "protected_payload_worker_cpu_ms": worker_cpu_ms,
        "logical_publication_GBps": round(expected_bytes / wall, 6),
    }


def board_summary(path):
    input_rows = []
    with path.open(newline="") as source:
        for row in csv.reader(source):
            try:
                input_rows.append(tuple(float(value.strip()) for value in row[1:]))
            except ValueError:
                continue
    rows = [row for row in input_rows if len(row) == 3]
    if not rows:
        raise RuntimeError(f"missing GPU board samples in {path}")
    watts, utilization, memory = zip(*rows)
    return {
        "valid_samples": len(rows), "board_watts_min": min(watts),
        "board_watts_median": median(watts), "board_watts_max": max(watts),
        "gpu_utilization_median_percent": median(utilization), "gpu_peak_memory_MiB": max(memory),
    }


def write_csv(path, rows):
    with path.open("x", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(run):
    config = load(run / "config.json")
    seeds = config["prompt_seeds"]
    warm = config["warmup_seed"]
    benchmark_rows, revocations, boards, rounds = [], [], [], []
    engine_pids, driver_pids, verified_outputs = set(), set(), {}
    verified_layout = None
    for index, first in enumerate(MODES, 1):
        root = run / f"round-{index}"
        by_mode = {mode: load(root / f"{mode}.json") for mode in MODES}
        with (root / "phase-order.csv").open(newline="") as source:
            order = [phase for phase, _ in csv.reader(source)]
        if order[0] != "initialize" or order[-1] != "revoke" or order[1] != first or set(order[1:-1]) != set(MODES):
            raise RuntimeError("the two recorded phases did not run in the planned opposite order")
        stock, protected = (by_mode[mode] for mode in MODES)
        if any(stock[key] != protected[key] for key in ("layout", "blocks_per_scope", "prompt_tokens")):
            raise RuntimeError("layouts do not match within the process pair")
        if verified_layout is not None and verified_layout != stock["layout"]:
            raise RuntimeError("checkpoint layout changed across process pairs")
        verified_layout = stock["layout"]
        block_bytes, blocks = stock["layout"]["block_bytes"], stock["blocks_per_scope"]
        per_seed_outputs = {"stock": {}, "protected": {}}
        timings = {}
        for mode, record in by_mode.items():
            if record["phase"] != mode or record["driver_pid"] in driver_pids:
                raise RuntimeError("mislabeled or reused driver process")
            driver_pids.add(record["driver_pid"])
            trace = [json.loads(line) for line in (root / f"{mode}-events.jsonl").read_text().splitlines()]
            measured, seen = [], set()
            logical = 0
            for request in record["requests"]:
                seed = request["seed"]
                if seed in seen or request["cached_tokens"] or request["warmup"] != (seed == warm):
                    raise RuntimeError("invalid publication request seed or cache state")
                seen.add(seed)
                per_seed_outputs[mode][seed] = request["output_token_ids"]
                sample = read_scope(mode, trace, request, blocks, block_bytes)
                logical += sample["logical_bytes"]
                if seed != warm:
                    measured.append({"round": index, "first": first, **sample})
            if (
                seen != {warm, *seeds} or logical != record["cache_logical_bytes"]
                or record["cache_files"] != len(seen) * (blocks if mode == "stock" else 1)
            ):
                raise RuntimeError("checkpoint file count or logical write volume did not verify")
            (pid,) = {row["engine_pid"] for row in measured}
            if pid in engine_pids:
                raise RuntimeError("engine process reused between conditions")
            engine_pids.add(pid)
            benchmark_rows.extend(measured)
            timings[mode] = {row["seed"]: row["store_submit_to_available_ms"] for row in measured}
            boards.append({"round": index, "mode": mode, **board_summary(root / f"{mode}-board.csv")})
        if per_seed_outputs["stock"] != per_seed_outputs["protected"]:
            raise RuntimeError("stock and protected output sequences differ")
        if verified_outputs and verified_outputs != per_seed_outputs["stock"]:
            raise RuntimeError("output sequences changed between process pairs")
        verified_outputs = per_seed_outputs["stock"]
        snapshots = {request["seed"]: request["snapshot_logical_bytes"] for request in protected["requests"]}
        seen = set()
        for row in load(root / "revocation.json"):
            seed = row["seed"]
            if seed in seen or row["snapshot_logical_bytes_removed"] != snapshots[seed]:
                raise RuntimeError("revoked logical bytes did not match the published snapshot")
            seen.add(seed)
            if seed == warm:
                continue
            step_names = ("authority_remove", "reference_remove", "wrapped_key_remove",
                          "snapshot_unlink", "snapshot_parent_fsync")
            revocations.append({
                "round": index, "seed": seed, "scope": row["scope"],
                "snapshot_logical_bytes_removed": row["snapshot_logical_bytes_removed"],
                **{f"{step}_ms": ms(row[step]["wall_ns"]) for step in step_names},
                "authority_reference_key_sum_ms": ms(sum(row[step]["wall_ns"] for step in step_names[:3])),
                "snapshot_unlink_and_parent_fsync_sum_ms": ms(sum(row[step]["wall_ns"] for step in step_names[3:])),
                "revocation_thread_cpu_sum_ms": ms(sum(row[step]["thread_cpu_ns"] for step in step_names[:3])),
                "cleanup_thread_cpu_sum_ms": ms(sum(row[step]["thread_cpu_ns"] for step in step_names[3:])),
            })
        if seen != {warm, *seeds}:
            raise RuntimeError("revocation did not measure each scope")
        rounds.append({
            "round": index, "first": first, "paired_seeds": len(seeds),
            **{f"{mode}_median_ms": median(timings[mode].values()) for mode in MODES},
            "median_seed_paired_protected_minus_stock_ms": round(
                median(timings["protected"][seed] - timings["stock"][seed] for seed in seeds), 6
            ),
        })
    publication_metrics = (
        "store_submit_to_available_ms", "logical_publication_GBps", "enginecore_process_cpu_ms",
        "enginecore_mean_cpu_cores",
    )
    timing_summary = {
        mode: {
            key: round(median(
                median(row[key] for row in benchmark_rows if row["mode"] == mode and row["round"] == index)
                for index in range(1, len(rounds) + 1)
            ), 6)
            for key in publication_metrics
        } for mode in MODES
    }
    for key in ("from_submit_to_payload_fsync_ms", "protected_payload_worker_cpu_ms"):
        timing_summary["protected"][key] = round(median(
            median(row[key] for row in benchmark_rows
                   if row["mode"] == "protected" and row["round"] == index)
            for index in range(1, len(rounds) + 1)
        ), 6)
    differences = [row["median_seed_paired_protected_minus_stock_ms"] for row in rounds]
    summary = {
        "run": run.name, "fresh_process_pairs": len(rounds), "paired_seeds_per_round": len(seeds),
        "model": stock["layout"], "prompt_tokens": stock["prompt_tokens"], "blocks_per_scope": blocks,
        "publication_median_of_round_medians": timing_summary,
        "paired_round_difference_range_ms": [min(differences), max(differences)],
        "logical_checkpoint_bytes_per_measured_scope": {
            mode: sorted({row["logical_bytes"] for row in benchmark_rows if row["mode"] == mode}) for mode in MODES
        },
        "revocation_median_ms_across_nested_scopes": {
            key: round(median(row[key] for row in revocations), 6)
            for key in ("wrapped_key_remove_ms", "authority_reference_key_sum_ms", "snapshot_unlink_ms",
                        "snapshot_parent_fsync_ms", "snapshot_unlink_and_parent_fsync_sum_ms")
        },
        "exact_generation_match": True,
        "gpu": (run / "gpu.csv").read_text().strip(),
        "filesystem": (run / "filesystem.txt").read_text().strip(),
        "packages": load(run / "packages.json"),
        "source_base_commit": (run / "base-commit.txt").read_text().strip(),
    }
    write_csv(run / "publication-samples.csv", benchmark_rows)
    write_csv(run / "revocation-samples.csv", revocations)
    write_csv(run / "gpu-board-summary.csv", boards)
    write_csv(run / "rounds.csv", rounds)
    (run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    summarize(parser.parse_args().run)
