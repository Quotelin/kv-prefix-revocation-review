"""Archive completed attempts and reduce qualified pairs into two independent tables."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from fixture import CONFIG

def load(path):
    return json.loads(path.read_text())


def csv_table(path, rows, fields):
    with path.open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sharing_tables(directory, attempts):
    fields = (
        "attempt", "group", "tenants", "seed", "policies_in_order", "source_and_exact_qualified",
        "timing_qualified", "input_sha256", "D0_logical_bytes", "D2_user_logical_bytes", "saved_bytes",
        "saved_percent", "writer_D0_hits", "writer_D2_user_hits", "writer_D2_user_hit_tokens",
        "reader_D0_hits", "reader_D2_user_hits", "reader_D2_user_hit_tokens", "writer_D0_median_ttft_ms",
        "writer_D2_user_median_ttft_ms", "writer_paired_median_delta_ms", "reader_D0_median_ttft_ms",
        "reader_D2_user_median_ttft_ms", "reader_paired_median_delta_ms",
    )
    rows = []
    for attempt, run in attempts:
        for group in attempt["groups"]:
            qualification = load(run / group["label"] / "qualification.json")
            qualified = group["qualified"]
            timing = qualified and attempt["clean_gpu"]
            row = {"attempt": run.name, "group": group["label"], "tenants": group["tenants"],
                   "seed": group["seed"], "policies_in_order": ";".join(group["policies_in_order"]),
                   "source_and_exact_qualified": qualified, "timing_qualified": timing,
                   "input_sha256": group["input_sha256"]}
            if qualified:
                paired = qualification["paired"]
                row.update({key: paired[key] for key in ("D0_logical_bytes", "D2_user_logical_bytes",
                                                          "saved_bytes", "saved_percent")})
                for phase, result in paired["phases"].items():
                    row.update({f"{phase}_D0_hits": result["D0_cross_session_hits"],
                                f"{phase}_D2_user_hits": result["D2_user_cross_session_hits"],
                                f"{phase}_D2_user_hit_tokens": result["D2_user_cross_session_tokens"]})
                    if timing:
                        for field in ("D0_median_ttft_ms", "D2_user_median_ttft_ms", "paired_median_delta_ms"):
                            row[f"{phase}_{field}"] = result[field]
            rows.append(row)

    csv_table(directory / "pairs.csv", rows, fields)
    metrics = fields[8:]
    summary = []
    for count in CONFIG["sharing_tenant_counts"]:
        matching = [row for row in rows if row["tenants"] == count]
        qualified = [row for row in matching if row["source_and_exact_qualified"]]
        timed = [row for row in qualified if row["timing_qualified"]]
        # A retry can retain failed attempts; qualified timings must represent distinct seeds.
        if len({row["seed"] for row in timed}) != len(timed):
            raise ValueError("multiple timing-qualified attempts for one seed; explicitly select the intended cohort")
        record = {"tenants": count, "attempted_pairs": len(matching), "source_and_exact_qualified": len(qualified),
                  "timing_qualified": len(timed), "timing_seeds": ";".join(str(row["seed"]) for row in timed)}
        for field in metrics:
            values = [row[field] for row in qualified if field in row]
            if values:
                record[field] = median(values)
        summary.append(record)
    csv_table(directory / "summary.csv", summary,
              ("tenants", "attempted_pairs", "source_and_exact_qualified", "timing_qualified", "timing_seeds", *metrics))


def isolation_tables(directory, attempts):
    repeats, rows = [], []
    for attempt, run in attempts:
        for group in attempt["groups"]:
            path = run / group["label"]
            qualification = load(path / "qualification.json")
            arm = qualification["arms"].get("D2-user", {})
            denied = arm.get("old_ticket_check", {}).get("old_ticket_denied")
            retire = arm.get("retirement", {})
            repeats.append({"attempt": run.name, "repeat": group["label"], "qualified": group["qualified"],
                            "driver_and_engine_fresh": group["independent_processes"], "old_A_ticket_denied": denied,
                            "A_private_references_retired": retire.get("private_references_retired"),
                            "A_private_mirror_removed": retire.get("mirror_removed"),
                            "A_ciphertext_unchanged": retire.get("retained_ciphertext_unchanged"),
                            "reader_requests": len(arm.get("observations", {}).get("reader", []))})
            assignments = load(path / "fixture-input.json")["assignments"]
            tokens_by_session = {}
            for phase in ("writer", "reader"):
                request_file = path / "D2-user" / f"{phase}-requests.jsonl"
                if not request_file.exists():
                    continue
                for line in request_file.read_text().splitlines():
                    row = json.loads(line)
                    session = row["session"]
                    tenant = assignments[session]["tenant"]
                    sources = row["source_blocks"]
                    if phase == "writer":
                        tokens_by_session[session] = row["output_tokens"]
                    rows.append({"attempt": run.name, "repeat": group["label"], "phase": phase,
                                 "session": session, "tenant": tenant, "agent": assignments[session]["agent"],
                                 "shared_blocks": sum(source["slot_kind"] == "shared" for source in sources),
                                 "private_blocks": sum(source["slot_kind"] == "private" for source in sources),
                                 "source_sessions": ";".join(sorted({source["source_session"] for source in sources})),
                                 "source_tenants": ";".join(sorted({source["source_tenant"] for source in sources})),
                                 "out_of_tenant_blocks": sum(source["source_tenant"] != tenant for source in sources),
                                 "generation_ids": json.dumps(row["output_tokens"]),
                                 "exact_vs_writer": (row["output_tokens"] == tokens_by_session.get(session)
                                                     if phase == "reader" else "")})
    csv_table(directory / "summary.csv", repeats,
              ("attempt", "repeat", "qualified", "driver_and_engine_fresh", "old_A_ticket_denied",
               "A_private_references_retired", "A_private_mirror_removed", "A_ciphertext_unchanged", "reader_requests"))
    csv_table(directory / "requests.csv", rows,
              ("attempt", "repeat", "phase", "session", "tenant", "agent", "shared_blocks", "private_blocks",
               "source_sessions", "source_tenants", "out_of_tenant_blocks", "generation_ids", "exact_vs_writer"))


def archive(study, raw_runs, destination):
    destination.mkdir(parents=True, exist_ok=True)
    attempts = []
    for run in raw_runs:
        if not run.name.startswith(study + "-") or not (run / "exit-status.txt").is_file():
            raise ValueError(f"not a completed {study} attempt: {run}")
        gate = load(run / "gate.json") if (run / "gate.json").is_file() else {}
        final_status = int((run / "exit-status.txt").read_text())
        campaign_status = run / "campaign-exit-status.txt"
        metadata = {"run": run.name, "exit_status": final_status,
                    "campaign_exit_status": int(campaign_status.read_text()) if campaign_status.exists() else None,
                    "clean_gpu": final_status != 75, "groups": gate.get("repeats" if study == "isolation" else "pairs", [])}
        attempts.append((metadata, run))
    (destination / "attempts.json").write_text(json.dumps([metadata for metadata, _ in attempts], indent=2) + "\n")
    (isolation_tables if study == "isolation" else sharing_tables)(destination, attempts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("isolation", "sharing"))
    parser.add_argument("raw_runs", type=Path, nargs="+")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    archive(args.study, args.raw_runs, args.out)


if __name__ == "__main__":
    main()
