"""Qualify tenant experiments and preserve measured discrepancies."""
from __future__ import annotations

import json
from statistics import median

from fixture import CONFIG, PREFIX, SUFFIX, verify_inputs
from summarize import engine_pid

PHASES = ("writer", "reader")


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def expected_blocks(fixture, phase, policy, session, block):
    assignments = fixture["assignments"]
    tenant = assignments[session]["tenant"]
    donor = next(label for label, assignment in assignments.items() if assignment["tenant"] == tenant)
    prefix = []
    if policy == "D2-user" and (phase == "reader" or donor != session):
        prefix = [{"block_index": index, "source_session": donor, "source_tenant": tenant, "slot_kind": "shared"}
                  for index in range(PREFIX // block)]
    if phase == "writer":
        return prefix
    private_start = PREFIX // block if policy == "D2-user" else 0
    private = [{"block_index": index, "source_session": session, "source_tenant": tenant, "slot_kind": "private"}
               for index in range(private_start, (PREFIX + SUFFIX) // block)]
    return prefix + private


def validate_arm(arm, fixture, policy):
    manifest = load(arm / "manifest.json")
    retained_fixture = load(arm / "fixture.json")
    verify_inputs(retained_fixture)
    if retained_fixture != fixture or manifest["policy"] != policy:
        raise ValueError("runner used a different fixture or policy")
    block = manifest["block_tokens"]
    result = {"processes": {}, "inventories": {}, "observations": {}}
    rows = {}
    errors = []
    for phase in PHASES:
        records = [json.loads(line) for line in (arm / f"{phase}-requests.jsonl").read_text().splitlines()]
        labels = fixture["reader_sessions"] if phase == "reader" else list(fixture["private"])
        if [(row["session"], row["turn"]) for row in records] != [(label, 0) for label in labels]:
            errors.append(f"{phase} did not complete the intended request sequence")
        inventory = load(arm / f"{phase}-inventory.json")
        result["processes"][phase] = {"driver_pid": inventory["driver_pid"],
                                      "engine_pid": engine_pid(arm / f"{phase}.log")}
        result["inventories"][phase] = inventory
        rows[phase] = {row["session"]: row for row in records}
        result["observations"][phase] = [
            {"session": row["session"], "ttft_ms": row["ttft_ms"], "output_tokens": row["output_tokens"],
             "fs_tokens": row["authenticated_fs_tokens"], "cross_session_tokens": row["cross_session_tokens"]}
            for row in records
        ]
        for row in records:
            session = row["session"]
            expected = expected_blocks(fixture, phase, policy, session, block)
            sources = row["prompt_sources"]
            fs = len(expected) * block
            cross = sum(slot["source_session"] != session for slot in expected) * block
            authorized = PREFIX if policy == "D2-user" else 0
            if (row["source_blocks"] != expected or row["authenticated_fs_tokens"] != fs
                    or row["cross_session_tokens"] != cross or sources["connector"] != fs or sources["gpu"] != 0
                    or row["authorized_other_session_tokens"] != authorized):
                errors.append(f"{phase}/{session} failed authenticated block source or scope checks")
            if (row["prompt_tokens"] != PREFIX + SUFFIX
                    or sources["computed"] + sources["gpu"] + sources["connector"] != row["prompt_tokens"]
                    or len(row["output_tokens"]) != CONFIG["generation_tokens"]):
                errors.append(f"{phase}/{session} failed prompt or output accounting")

    if any(result["processes"]["writer"][key] == result["processes"]["reader"][key]
           for key in ("driver_pid", "engine_pid")):
        errors.append("writer and reader did not use fresh processes")
    writer, reader = (result["inventories"][phase] for phase in PHASES)
    for field in ("objects", "logical_bytes"):
        if writer[field] != reader[field] or writer[field] != manifest["estimated_final_inventory"][field]:
            errors.append(f"unexpected inventory accounting for {field}")
    write_total = sum(row["logical_application_write_bytes"] for row in rows["writer"].values())
    if (write_total != writer["logical_bytes"]
            or any(row["logical_application_write_bytes"] for row in rows["reader"].values())):
        errors.append("publication byte totals do not agree with inventory")
    if "retire" in fixture:
        retirement = load(arm / "retirement.json")
        denied = load(arm / "reader-retired-ticket.json")
        result["retirement"] = retirement
        result["old_ticket_check"] = denied
        if (retirement["session"] != fixture["retire"] or denied["session"] != fixture["retire"]
                or not denied["old_ticket_denied"] or denied["reader_driver_pid"] != reader["driver_pid"]
                or not retirement["retained_ciphertext_unchanged"] or not retirement["mirror_removed"]
                or retirement["private_references_retired"] != SUFFIX // block):
            errors.append("retired session did not meet the revocation checks")
    result["errors"] = errors
    return result, rows


def compare(before, after):
    mismatches = []
    for label in after:
        if label not in before:
            continue
        left, right = before[label]["output_tokens"], after[label]["output_tokens"]
        if left != right:
            first_difference = next((i for i, pair in enumerate(zip(left, right)) if pair[0] != pair[1]),
                                    min(len(left), len(right)))
            mismatches.append({"session": label, "first_different_output_index": first_difference,
                               "reference": left, "candidate": right})
    return mismatches


def validate_group(group, fixture, policies, failures):
    report = {"errors": list(failures), "arms": {}, "exact_mismatches": {}}
    observed = {}
    for policy in policies:
        try:
            arm, rows = validate_arm(group / policy, fixture, policy)
            report["arms"][policy] = arm
            report["errors"].extend(f"{policy}: {error}" for error in arm["errors"])
            report["exact_mismatches"][f"{policy}:writer_to_reader"] = compare(rows["writer"], rows["reader"])
            observed[policy] = rows
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            report["errors"].append(f"{policy}: {exc}")
    if {"D0", "D2-user"} <= observed.keys():
        for phase in PHASES:
            report["exact_mismatches"][f"{phase}:D2-user_vs_D0"] = compare(
                observed["D0"][phase], observed["D2-user"][phase],
            )
    report["qualified"] = not report["errors"] and not any(report["exact_mismatches"].values())
    if report["qualified"] and len(policies) == 2:
        d0 = report["arms"]["D0"]["inventories"]["writer"]["logical_bytes"]
        d2 = report["arms"]["D2-user"]["inventories"]["writer"]["logical_bytes"]
        report["paired"] = {"D0_logical_bytes": d0, "D2_user_logical_bytes": d2,
                            "saved_bytes": d0 - d2, "saved_percent": 100 * (d0 - d2) / d0, "phases": {}}
        for phase in PHASES:
            before, after = observed["D0"][phase], observed["D2-user"][phase]
            deltas = {label: row["ttft_ms"] - before[label]["ttft_ms"] for label, row in after.items()}
            report["paired"]["phases"][phase] = {
                "D0_cross_session_hits": sum(row["cross_session_tokens"] > 0 for row in before.values()),
                "D2_user_cross_session_hits": sum(row["cross_session_tokens"] > 0 for row in after.values()),
                "D2_user_cross_session_tokens": sum(row["cross_session_tokens"] for row in after.values()),
                "D0_median_ttft_ms": median(row["ttft_ms"] for row in before.values()),
                "D2_user_median_ttft_ms": median(row["ttft_ms"] for row in after.values()),
                "paired_median_delta_ms": median(deltas.values()), "delta_by_ticket_ms": deltas,
            }
    save(group / "qualification.json", report)
    return report
