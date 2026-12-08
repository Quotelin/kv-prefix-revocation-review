"""Validate shared-SATA D3 qualification without reporting timing comparisons."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent.parent


def doc(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def qualify(run, matched, out):
    arm = run / "D3"
    plan = doc(run / "config.json")
    manifest = doc(arm / "manifest.json")
    assert manifest["measurement_label"] == "qualification_shared_sata"
    assert manifest["qualified_performance_comparison"] is False
    with (run / "status.csv").open(newline="") as source:
        status = list(csv.DictReader(source))
    assert [row["phase"] for row in status] == ["prepare", "writer", "reader"]
    assert all(row["exit_code"] == "0" for row in status)

    n, prefix, turns = manifest["sessions"], manifest["approved_prefix_tokens"], plan["turns"]
    writer, reader = (lines(arm / f"{phase}-requests.jsonl") for phase in ("writer", "reader"))
    counts = (n, n * turns)
    if tuple(map(len, (writer, reader))) != counts:
        raise RuntimeError("incomplete qualification schedule")
    expected = [(f"s{idx:03}", turn) for turn in range(turns) for idx in range(n)]
    assert [(row["session"], row["turn"]) for row in writer] == expected[:n]
    assert [(row["session"], row["turn"]) for row in reader] == expected
    assert all(a["output_tokens"] == b["output_tokens"] for a, b in zip(writer, reader))
    block = plan["block_tokens"]
    summary_rows = []
    peers = doc(matched / "config.json")
    assert peers == plan
    for policy in ("D0", "D1", "D2-user"):
        peer = doc(matched / policy / "manifest.json")
        for field in ("fixture_sha256", "model_identity", "block_tokens", "max_model_len", "gpu_slots"):
            assert peer[field] == manifest[field], (policy, field)
        for phase, local in (("writer", writer), ("reader", reader)):
            recorded = lines(matched / policy / f"{phase}-requests.jsonl")
            assert [row["output_tokens"] for row in recorded] == [row["output_tokens"] for row in local]

    inventories = {phase: doc(arm / f"{phase}-inventory.json") for phase in ("writer", "reader")}
    pids = {phase: sorted(set(re.findall(r"\(EngineCore pid=(\d+)\)",
                                         (arm / f"{phase}.log").read_text())))
            for phase in inventories}
    assert all(len(values) == 1 for values in pids.values()) and pids["writer"] != pids["reader"]
    assert inventories["writer"]["driver_pid"] != inventories["reader"]["driver_pid"]
    for phase, rows in (("writer", writer), ("reader", reader)):
        observations = lines(arm / f"{phase}-events.jsonl")
        read_events = {}
        for event in observations:
            if event["event"] == "scoped_load_completed":
                read_events.setdefault(event["request"], []).append(event)
        for row in rows:
            total = prefix + plan["suffix_tokens"] + row["turn"] * plan["turn_append_tokens"]
            shared = 0 if row["session"] == "s000" else prefix
            required = shared if phase == "writer" else total - (
                plan["turn_append_tokens"] if row["turn"] else 0
            )
            assert row["prompt_tokens"] == total and row["cross_session_tokens"] == shared
            assert row["authenticated_fs_tokens"] == required and row["prompt_sources"]["gpu"] == 0
            assert len(row["output_tokens"]) == plan["generation_tokens"]
            file_bytes = 0
            for event in read_events.get(row["request"], []):
                assert event["success"] and event["integrity_verified"]
                assert row["sent_ns"] <= event["job_start_ns"] <= event["job_finish_ns"]
                assert event["job_finish_ns"] <= event["observed_ns"] <= row["first_token_ns"]
                file_bytes += sum(event["application_read_bytes"])
            assert file_bytes == row["logical_application_read_bytes"]
            assert file_bytes == required // block * (manifest["block_payload_bytes"] + 28)
            summary_rows.append({
                "phase": phase, "session": row["session"], "turn": row["turn"],
                "prompt_tokens": total, "verified_fs_tokens": required, "other_session_tokens": shared,
                "new_token_records": row["new_token_records"], "new_content_files": row["new_content_files"],
                "logical_read_bytes": file_bytes, "logical_write_bytes": row["logical_application_write_bytes"],
                "output_ids_match_d0_d1_d2": True,
            })

    for phase, rows, prior in (("writer", writer, {}), ("reader", reader, inventories["writer"])):
        for series, key in (
            ("logical_application_write_bytes", "logical_bytes"),
            ("new_content_files", "objects"), ("new_token_records", "trusted_token_records"),
        ):
            assert sum(row[series] for row in rows) == inventories[phase][key] - prior.get(key, 0)
    upper = manifest["estimated_final_inventory_upper"]
    assert inventories["reader"]["objects"] <= upper["objects"]
    assert inventories["reader"]["logical_bytes"] <= upper["logical_bytes"]
    assert inventories["reader"]["wrapped_key_bytes"] == 0

    out.mkdir(parents=True)
    with (out / "samples.csv").open("w", newline="") as result:
        output = csv.DictWriter(result, fieldnames=list(summary_rows[0]), lineterminator="\n")
        output.writeheader()
        output.writerows(summary_rows)
    (out / "summary.json").write_text(json.dumps({
        "run": run.name, "matched_source_run": matched.name, "manifest": manifest,
        "phase_status_utc": status, "engine_pids": pids, "inventory": inventories,
        "exact_output_match_across_four_policies": True,
        "proven_other_session_reader_requests": sum(row["cross_session_tokens"] > 0 for row in reader),
        "reader_other_session_tokens": sum(row["cross_session_tokens"] for row in reader),
        "reader_application_read_bytes": sum(row["logical_application_read_bytes"] for row in reader),
        "packages": doc(run / "packages.json"), "gpu": (run / "gpu.csv").read_text().strip(),
        "filesystem": (run / "filesystem.txt").read_text().strip(),
        "source_commit": (run / "base-commit.txt").read_text().strip(),
        "code_sha256": {str(path.relative_to(WORKSPACE)): hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in (
                            *(HERE / name for name in ("measure.py", "d3_scale_tier.py", "run.sh", "summarize.py")),
                            WORKSPACE / "src/kvsec/convergent_batch.py",
                            WORKSPACE / "src/kvsec/vllm_convergent.py",
                        )},
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("matched_scale_run", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    qualify(args.run, args.matched_scale_run, args.out)
