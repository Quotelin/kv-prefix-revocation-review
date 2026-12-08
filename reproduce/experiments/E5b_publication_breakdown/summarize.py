"""Audit the E5b campaign and build publication results from completed traces."""
import argparse
import csv
import hashlib
import json
import re
import shutil
from collections import Counter
from itertools import permutations
from pathlib import Path
from statistics import median


ROUTES = ("native", "native-sync", "protected")
PUBLISH = ("aes_gcm_seal", "buffered_write", "payload_fsync",
           "manifest_serialize_seal", "rename_dir_sync")
STAGES = ("engine_staging", *PUBLISH, "reference_generation_publish",
          "snapshot_bookkeeping", "completion_acknowledgment")


def load(path):
    return json.loads(path.read_text())


def csv_records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def ms(ns):
    return f"{ns / 1_000_000:.7f}"


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def protected_stages(event):
    start, save, publish, durable, reference, end = (
        event[key] for key in ("start_ns", "save_start_ns", "publish_start_ns",
                               "publish_end_ns", "reference_end_ns", "end_ns"))
    require(start <= save <= publish <= durable <= reference <= end, "invalid protected window")
    stages = dict.fromkeys(PUBLISH, 0)
    seen = Counter()
    previous = publish
    for name, began, ended in event["stages"]:
        require(name in stages and previous <= began <= ended <= durable, "overlapping/invalid stage spans")
        stages[name] += ended - began
        seen[name] += 1
        previous = ended
    require(seen == {"aes_gcm_seal": event["expected_blocks"] + 1,
                     "buffered_write": event["expected_blocks"] + 3,
                     "payload_fsync": 1, "manifest_serialize_seal": 1, "rename_dir_sync": 1},
            f"unexpected write sequence: {seen}")
    stages.update(
        engine_staging=save - start,
        reference_generation_publish=publish - save + reference - durable,
        snapshot_bookkeeping=durable - publish - sum(stages.values()),
        completion_acknowledgment=end - reference,
    )
    require(min(stages.values()) >= 0 and sum(stages.values()) == end - start, "stage totals do not reconcile")
    return stages


def audit_arm(root, route, planned, engine_id, driver_id):
    record = load(root / f"{route}.json")
    trace = {}
    for line in (root / f"{route}-events.jsonl").read_text().splitlines():
        event = json.loads(line)
        require(event["event"] == "publication_complete" and event["scope"] not in trace, "unexpected trace event")
        trace[event["scope"]] = event
    require(len(trace) == len(planned) and record["route"] == route and record["prompt_tokens"] == 2048,
            "incomplete publication or wrong fixture")
    require(record["blocks"] == 128, "unexpected number of blocks")
    require(record["driver_pid"] not in driver_id, "driver process was reused")
    driver_id.add(record["driver_pid"])
    local_pids = {event["pid"] for event in trace.values()}
    require(len(local_pids) == 1 and not local_pids.intersection(engine_id), "EngineCore process was reused")
    marker, = local_pids
    require(set(re.findall(r"\(EngineCore pid=(\d+)\)", (root / f"{route}.log").read_text())) == {str(marker)},
            "trace is not attributable to the EngineCore log")
    engine_id.add(marker)

    result = {}
    require([row["seed"] for row in record["requests"]] == planned, "request seeds are incorrect")
    for index, request in enumerate(record["requests"]):
        event = trace[request["scope"]]
        total = event["end_ns"] - event["start_ns"]
        require(event["expected_blocks"] == record["blocks"] and total > 0
                and request["request_start_ns"] <= event["start_ns"]
                and request["cached_tokens"] == 0 and len(request["output_token_ids"]) == 4
                and request["warmup"] == (index == 0), "invalid request or timing boundary")
        expected_bytes = record["layout"]["block_bytes"] * record["blocks"]
        if route == "protected":
            require(event["logical_bytes"] > expected_bytes, "protected framing missing")
            stages = protected_stages(event)
        else:
            require(len(set(event["native_files"])) == 128 and event["logical_bytes"] == expected_bytes,
                    "native file count or size mismatch")
            payload = event["native_payload_fsync_ns"]
            directories = event["native_directory_sync_ns"]
            valid = payload > 0 and directories > 0 if route == "native-sync" else payload == directories == 0
            require(valid and event["start_ns"] <= event["native_available_ns"] <= event["end_ns"]
                    and payload + directories <= event["end_ns"] - event["native_available_ns"],
                    "native synchronization did not satisfy route completion")
            stages = {}
        result[request["seed"]] = (request, event, total, stages)
    return record["layout"], result


def analyze(raw):
    design = load(raw / "config.json")
    order = design["route_orders"]
    require(len(order) == 6 and set(map(tuple, order)) == set(permutations(ROUTES)),
            "every order must occur once")
    require((raw / "exit-status.txt").read_text().strip() == "0", "launcher did not pass")
    require(not (raw / "unexpected-compute-apps.csv").read_text().strip()
            and not any(csv_records(raw / f"compute-apps-{boundary}.csv") for boundary in ("before", "after")),
            "GPU background verification failed")
    with (raw / "compute-apps-during.csv").open(newline="") as stream:
        hosts = {row[1].strip() for row in csv.reader(stream)
                 if len(row) == 3 and row[2].strip() == "VLLM::EngineCore"}
    require(len(hosts) == 18, "wrong number of independently observed EngineCore processes")
    sync_plan = [(str(index), route, "0") for index, modes in enumerate(order, 1) for route in ("initialize", *modes)]
    phases = csv_records(raw / "status.csv")
    require([(row["round"], row["route"], row["exit_code"]) for row in phases] == sync_plan,
            "phase ledger differs from the intended order")

    seeds = [design["warmup_seed"], *design["measured_seeds"]]
    completed_samples, round_samples, stage_samples = [], [], []
    engine_id, driver_id = set(), set()
    reference_outputs = {}
    for index, modes in enumerate(order, 1):
        root = raw / f"round-{index}"
        observations = {}
        layouts = []
        for route in modes:
            layout, route_data = audit_arm(root, route, seeds, engine_id, driver_id)
            layouts.append(layout)
            observations[route] = route_data
        require(all(layout == layouts[0] for layout in layouts[1:]), "BF16 geometry differs across routes")
        per_round = {}
        for seed in seeds:
            native_request, native_event, _, _ = observations["native"][seed]
            outputs = native_request["output_token_ids"]
            require(len(outputs) == 4 and reference_outputs.setdefault(seed, outputs) == outputs,
                    "generation differs across process triplets")
            require(native_event["native_files"] == observations["native-sync"][seed][1]["native_files"],
                    "native and native-sync used different block identities")
            for route in ROUTES:
                request, event, total, stages = observations[route][seed]
                require(request["output_token_ids"] == outputs, "paired generation mismatch")
                if request["warmup"]:
                    continue
                completed_samples.append({
                    "round": index, "seed": seed, "route": route, "order": modes.index(route) + 1,
                    "engine_pid": event["pid"], "blocks": event["expected_blocks"],
                    "logical_bytes": event["logical_bytes"], "start_ns": event["start_ns"],
                    "end_ns": event["end_ns"], "publication_ms": ms(total),
                    "request_to_publication_ms": ms(event["end_ns"] - request["request_start_ns"]),
                    "native_payload_fsync_ms": ms(event.get("native_payload_fsync_ns", 0)) if route != "protected" else "",
                    "native_directory_sync_ms": ms(event.get("native_directory_sync_ns", 0)) if route != "protected" else "",
                    "generated_ids_sha256": hashlib.sha256(json.dumps(outputs).encode()).hexdigest(),
                })
                if stages:
                    stage_samples.append({"round": index, "seed": seed, "total_ns": total, **stages})
                per_round.setdefault((route, "total"), []).append(total)
                for key, value in stages.items():
                    per_round.setdefault((route, key), []).append(value)
        deltas = {}
        for comparator in ("native", "native-sync"):
            for candidate in ROUTES[ROUTES.index(comparator) + 1:]:
                paired = [observations[candidate][seed][2] - observations[comparator][seed][2]
                          for seed in seeds[1:]]
                deltas[f"{candidate}_minus_{comparator}"] = median(paired)
        round_samples.append((index, per_round, deltas))
    require(len(completed_samples) == 54 and len(stage_samples) == 18, "wrong paired sample count")
    return completed_samples, stage_samples, round_samples


def summarize(raw, out):
    samples, stages, rounds = analyze(raw)
    routes = []
    for index, route in enumerate(ROUTES):
        totals = [median(values[(route, "total")]) for _, values, _ in rounds]
        delta_n = [deltas[f"{route}_minus_native"] for _, _, deltas in rounds] if index else []
        delta_s = [deltas["protected_minus_native-sync"] for _, _, deltas in rounds] if index == 2 else []
        routes.append({
            "route": route, "processes": len(totals), "measured_seeds_per_process": 3,
            "median_publication_ms": ms(median(totals)),
            "min_round_median_ms": ms(min(totals)), "max_round_median_ms": ms(max(totals)),
            "paired_minus_native_ms": ms(median(delta_n)) if delta_n else "",
            "paired_minus_native_sync_ms": ms(median(delta_s)) if delta_s else "",
        })
    typical = {name: median(median(values["protected", name]) for _, values, _ in rounds)
               for name in (*STAGES, "total")}
    adjustment = typical["total"] - sum(typical[name] for name in STAGES)
    allocated = [{ "stage": name, "median_ms": ms(typical[name]), "kind": "measured"}
                 for name in STAGES]
    allocated += [
        {"stage": "median_aggregation_adjustment", "median_ms": ms(adjustment), "kind": "arithmetic"},
        {"stage": "protected_total", "median_ms": ms(typical["total"]), "kind": "measured_total"},
    ]
    out.mkdir(parents=True)
    write_csv(out / "summary.csv", routes)
    write_csv(out / "protected-stage-medians.csv", allocated)
    write_csv(out / "samples.csv", samples)
    write_csv(out / "protected-stage-samples.csv", stages)
    write_csv(out / "round-medians.csv", [
        {"round": index, **{f"{route}_ms": ms(median(values[(route, "total")])) for route in ROUTES},
         **{f"{key}_ms": ms(delta) for key, delta in deltas.items()}}
        for index, values, deltas in rounds
    ])
    for name in ("env.json", "image.txt", "gpu.csv", "status.csv", "config.json", "base-commit.txt", "source-sha256.txt"):
        shutil.copyfile(raw / name, out / name)
    (out / "verification.json").write_text(json.dumps({
        "raw_run": raw.name, "qualified_process_triplets": len(rounds), "paired_seed_triplets": len(stages),
        "fresh_engine_processes": len(rounds) * 3, "exact_token_agreement": True,
        "every_protected_seed_reconciles_in_integer_nanoseconds": True,
        "stage_median_aggregation_adjustment_ms": ms(adjustment),
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    summarize(options.raw, options.out)


if __name__ == "__main__":
    main()
