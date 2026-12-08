"""Validate and archive the measured Spark engine rejection cases."""

import argparse
import csv
import json
import re
import shutil
from collections import Counter
from pathlib import Path


PHASES = ("prepare", "writer", "control", "deny-lookup", "deny-read", "revoke", "revoked")
READERS = ("control", "deny-lookup", "deny-read", "revoked")


def load(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def qualify(raw):
    require((raw / "exit-status.txt").read_text().strip() == "0", "the launcher did not pass")
    phases = read_csv(raw / "status.csv")
    require([(row["phase"], row["exit_code"]) for row in phases] == [(phase, "0") for phase in PHASES],
            "not all planned phases passed")
    reports = {phase: load(raw / "cell" / f"{phase}.json") for phase in PHASES}
    require(all(row["qualified"] is True and row["phase"] == phase for phase, row in reports.items()),
            "a probe's recorded qualification did not pass")
    require(len({row["driver_pid"] for row in reports.values()}) == len(PHASES),
            "a phase reused a driver process")
    require(not (raw / "unexpected-compute-apps.csv").read_text().strip(), "unrelated compute client")
    require(not any(read_csv(raw / f"compute-apps-{name}.csv") for name in ("before", "after")),
            "compute client was present at a launch boundary")
    with (raw / "compute-apps-during.csv").open(newline="") as stream:
        host_engines = {row[1].strip() for row in csv.reader(stream)
                        if len(row) == 3 and row[2].strip() == "VLLM::EngineCore"}
    engines = set()
    for phase in ("writer", *READERS):
        markers = set(re.findall(r"\(EngineCore pid=(\d+)\)", (raw / f"{phase}.log").read_text()))
        require(len(markers) == 1, f"{phase} has an ambiguous EngineCore log PID")
        engines.update(markers)
    require(len(host_engines) == len(engines) == 5, "engine process accounting does not match the plan")
    fingerprint = (raw / "checkpoint-before.sha256").read_text().strip()
    require(re.fullmatch(r"[0-9a-f]{64}", fingerprint)
            and fingerprint == (raw / "checkpoint-after.sha256").read_text().strip(),
            "retained checkpoint files changed across reader cases")

    writer = reports["writer"]["request"]
    manifest = load(raw / "cell/manifest.json")
    block_tokens = manifest["block_tokens"]
    block_bytes = manifest["block_payload_bytes"]
    blocks, remainder = divmod(writer["prompt_tokens"], block_tokens)
    require(blocks > 0 and not remainder, "writer did not generate a block-aligned checkpoint")
    rows = []
    for phase in READERS:
        report = reports[phase]
        expected_tokens = writer["output_tokens"] if phase != "revoked" else []
        require(report["output_tokens"] == expected_tokens, f"{phase} output disagrees with its control")
        event_path = raw / "cell" / f"{phase}-events.jsonl"
        events = [event for event in map(json.loads, event_path.read_text().splitlines())
                  if event["request"] == report["request"]]
        totals = Counter(event["event"] for event in events)
        successes = [event for event in events if event["event"] == "scoped_load_completed" and event["success"]]
        verified = sum(len(event["blocks"]) for event in successes if event["integrity_verified"])
        expected_blocks = blocks if phase == "control" else 0
        require(all(event["observed_ns"] <= report["first_token_ns"] for event in successes),
                f"{phase} observed successful slot authentication after generation")
        require(verified == report["completed_authenticated_blocks"] == expected_blocks,
                f"{phase} authenticated slot transfer did not match the policy")
        require(report["gpu_load_bytes"] == expected_blocks * block_bytes,
                f"{phase} GPU transfer completion bytes did not match the policy")
        require(report["prompt_sources"]["connector"] == expected_blocks * block_tokens,
                f"{phase} token attribution did not match the policy")
        case_event = {"deny-lookup": "lookup_refused", "deny-read": "authenticated_read_refused",
                      "revoked": "authority_rejected"}.get(phase)
        if case_event:
            require(totals[case_event] > 0, f"{phase} has no recorded rejection")
        rows.append({
            "phase": phase,
            "request": report["request"],
            "authenticated_blocks": verified,
            "gpu_promoted_blocks": report["gpu_load_bytes"] // block_bytes,
            "gpu_load_bytes": report["gpu_load_bytes"],
            "connector_tokens": report["prompt_sources"]["connector"],
            "computed_tokens": report["prompt_sources"]["computed"],
            "recorded_refusals": totals[case_event] if case_event else 0,
            "gpu_load_samples": report["gpu_load_samples"],
            "scheduler_samples": report["scheduler_samples"],
            "outcome": report["outcome"],
            "engine_error": report["engine_error"] or "",
            "generated_tokens": len(report["output_tokens"]),
        })
    return rows, fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    raw, out = args.raw, args.out
    rows, fingerprint = qualify(raw)
    out.mkdir(parents=True)
    for name in ("base-commit.txt", "image.txt", "source-sha256.txt", "env.json", "gpu.csv", "status.csv",
                 "compute-apps-before.csv", "compute-apps-after.csv", "unexpected-compute-apps.csv",
                 "exit-status.txt", "checkpoint-before.sha256", "checkpoint-after.sha256"):
        shutil.copyfile(raw / name, out / name)
    for phase in PHASES:
        shutil.copyfile(raw / "cell" / f"{phase}.json", out / f"{phase}.json")
    for phase in READERS:
        shutil.copyfile(raw / "cell" / f"{phase}-events.jsonl", out / f"{phase}-events.jsonl")
    shutil.copyfile(raw / "cell/manifest.json", out / "manifest.json")
    with (out / "summary.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out / "verification.json").write_text(json.dumps({
        "run": raw.name,
        "independent_engine_processes": 5,
        "qualified_reader_cases": len(rows),
        "checkpoint_sha256": fingerprint,
        "checkpoint_files_unchanged": True,
        "scope": "normal synthetic checkpoint; controlled rejection and real authority retirement",
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
