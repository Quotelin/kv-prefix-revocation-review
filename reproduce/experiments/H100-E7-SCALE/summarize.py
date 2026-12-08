"""Validate each scale-cell arm and emit matched TTFT/reuse/capacity records."""

import argparse
import csv
import json
import re
from pathlib import Path
from statistics import median

POLICIES = ("D0", "D1", "D2-user")


def load(path):
    return json.loads(path.read_text())


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def engine_pid(path):
    found = set(re.findall(r"\(EngineCore pid=(\d+)\)", path.read_text()))
    if len(found) != 1:
        raise RuntimeError(f"unexpected EngineCore process evidence in {path}")
    return int(found.pop())


def validated_arm(arm, config, policy):
    manifest = load(arm / "manifest.json")
    writer = records(arm / "writer-requests.jsonl")
    reader = records(arm / "reader-requests.jsonl")
    writer_inventory = load(arm / "writer-inventory.json")
    reader_inventory = load(arm / "reader-inventory.json")
    phases = {
        phase: {"driver_pid": inventory["driver_pid"], "engine_pid": engine_pid(arm / f"{phase}.log")}
        for phase, inventory in (("writer", writer_inventory), ("reader", reader_inventory))
    }
    for identity in ("driver_pid", "engine_pid"):
        if len({record[identity] for record in phases.values()}) != 2:
            raise RuntimeError("writer and reader did not use separate processes")
    n, prefix, turns = manifest["sessions"], manifest["approved_prefix_tokens"], config["turns"]
    expected_sessions = [f"s{index:03}" for index in range(n)]
    planned_coordinates = [(session, turn) for turn in range(turns) for session in expected_sessions]
    if (
        [(record["session"], record["turn"]) for record in writer] != planned_coordinates[:n]
        or [(record["session"], record["turn"]) for record in reader] != planned_coordinates
    ):
        raise RuntimeError("requests did not follow the declared turn-major schedule")
    donors = {"D0": 0, "D1": 1, "D2-user": 2}[policy]
    for phase, rows in (("writer", writer), ("reader", reader)):
        for row in rows:
            index, turn = int(row["session"][1:]), row["turn"]
            cross = prefix if donors and index >= donors else 0
            expected_prompt = prefix + config["suffix_tokens"] + turn * config["turn_append_tokens"]
            expected_fs = cross if phase == "writer" else expected_prompt - (config["turn_append_tokens"] if turn else 0)
            if (
                len(row["output_tokens"]) != config["generation_tokens"] or row["prompt_tokens"] != expected_prompt
                or row["cross_session_tokens"] != cross or row["authenticated_fs_tokens"] != expected_fs
            ):
                raise RuntimeError(f"{policy}/{phase} differs from expected authorized source geometry")
    if any(old["output_tokens"] != new["output_tokens"] for old, new in zip(writer, reader)):
        raise RuntimeError("turn-0 restore changed a writer's output")
    for rows, before, after in ((writer, {}, writer_inventory), (reader, writer_inventory, reader_inventory)):
        for trace_field, inventory_field in (("logical_application_write_bytes", "logical_bytes"),
                                              ("new_catalog_objects", "objects")):
            if sum(row[trace_field] for row in rows) != after[inventory_field] - before.get(inventory_field, 0):
                raise RuntimeError(f"application side writes disagree with on-filesystem {inventory_field}")
    expected_inventory = manifest["estimated_final_inventory"]
    if any(reader_inventory[key] != expected_inventory[key] for key in ("objects", "logical_bytes")):
        raise RuntimeError("final inventory disagrees with the preflight allocation")

    cross_tokens = sum(row["cross_session_tokens"] for row in reader)
    prompt_tokens = sum(row["prompt_tokens"] for row in reader)
    approved = sum(row["authorized_other_session_tokens"] for row in reader)
    result = {
        "policy": policy, "sessions": n, "approved_prefix_tokens": prefix, "seed": manifest["seed"],
        "writer_requests": len(writer), "reader_requests": len(reader),
        "proven_fs_reader_requests": sum(row["authenticated_fs_tokens"] > 0 for row in reader),
        "proven_cross_session_reader_requests": sum(row["cross_session_tokens"] > 0 for row in reader),
        "reader_cross_session_tokens": cross_tokens,
        "reader_aligned_prompt_tokens": prompt_tokens,
        "reader_cross_session_token_fraction": round(cross_tokens / prompt_tokens, 8),
        "reader_cross_session_fraction_of_policy_shared_tokens": (
            round(cross_tokens / approved, 8) if approved else ""
        ),
        "reader_ttft_median_ms": round(median(row["ttft_ms"] for row in reader), 6),
        "writer_ttft_median_ms": round(median(row["ttft_ms"] for row in writer), 6),
        "writer_logical_bytes": writer_inventory["logical_bytes"],
        "reader_added_logical_bytes": reader_inventory["logical_bytes"] - writer_inventory["logical_bytes"],
        "final_logical_bytes": reader_inventory["logical_bytes"],
        "final_allocated_bytes": reader_inventory["allocated_bytes"],
        "final_catalog_bytes": reader_inventory["trusted_catalog_bytes"],
        "final_wrapped_key_bytes": reader_inventory["wrapped_key_bytes"],
        "final_objects": reader_inventory["objects"],
        "payload_cpu_tier_pressure": round(
            reader_inventory["objects"] * manifest["block_payload_bytes"] / manifest["cpu_tier_bytes"], 8
        ),
        "reader_logical_application_read_bytes": sum(row["logical_application_read_bytes"] for row in reader),
    }
    return manifest, result, writer, reader, phases


def summarize(run):
    config = load(run / "config.json")
    arms = {policy: validated_arm(run / policy, config, policy) for policy in POLICIES}
    if len({manifest["fixture_sha256"] for manifest, *_ in arms.values()}) != 1:
        raise RuntimeError("treatments did not use the same precomputed token IDs")
    for phase in (2, 3):
        output_ids = {tuple(tuple(row["output_tokens"]) for row in arm[phase]) for arm in arms.values()}
        if len(output_ids) != 1:
            raise RuntimeError("greedy generation differed across authenticated policies")
    samples = []
    summaries = []
    baseline = arms["D0"][3]
    for policy, (_, result, writer, reader, phases) in arms.items():
        result["paired_reader_ttft_minus_D0_median_ms"] = round(median(
            paired["ttft_ms"] - control["ttft_ms"] for paired, control in zip(reader, baseline, strict=True)
        ), 6)
        result["phase_engine_pids"] = ";".join(str(value["engine_pid"]) for value in phases.values())
        summaries.append(result)
        for phase, requests in (("writer", writer), ("reader", reader)):
            for request in requests:
                samples.append({
                    "policy": policy, "phase": phase, "session": request["session"], "turn": request["turn"],
                    "prompt_tokens": request["prompt_tokens"], "ttft_ms": round(request["ttft_ms"], 6),
                    "authenticated_fs_tokens": request["authenticated_fs_tokens"],
                    "cross_session_tokens": request["cross_session_tokens"],
                    "application_write_bytes": request["logical_application_write_bytes"],
                    "application_read_bytes": request["logical_application_read_bytes"],
                })
    for name, output in (("summary.csv", summaries), ("samples.csv", samples)):
        with (run / name).open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(output[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(output)
    (run / "phases.json").write_text(json.dumps({policy: arm[4] for policy, arm in arms.items()}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    summarize(parser.parse_args().run)
