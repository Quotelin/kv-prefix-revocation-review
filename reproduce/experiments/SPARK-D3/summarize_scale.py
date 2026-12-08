"""Qualify a D3 scale cell and report paired Spark timings for verified endpoints."""

import argparse
import csv
import json
import runpy
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def timestamp_rows(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def runtime_window(arm, phase):
    bounds = []
    for boundary in ("before-engine", "after-engine"):
        path = arm / f"{phase}-resources-{boundary}.json"
        bounds.append(datetime.fromisoformat(json.loads(path.read_text())["utc"]))
    if bounds[0] > bounds[1]:
        raise RuntimeError(f"invalid execution window for {arm}/{phase}")
    return bounds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("matched_run", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    source = Path(__file__).resolve().parent.parent / "H100-E7-D3-SCALE/summarize.py"
    runpy.run_path(str(source))["qualify"](args.run, args.matched_run, args.out)
    qualified = json.loads((args.out / "summary.json").read_text())
    windows = []
    for run, policies in ((args.run, ("D3",)), (args.matched_run, ("D0", "D1", "D2-user"))):
        for policy in policies:
            for phase in ("writer", "reader"):
                began, ended = runtime_window(run / policy, phase)
                windows.append((began, ended, policy, phase))
    windows.sort()
    for previous, current in zip(windows, windows[1:]):
        if previous[1] > current[0]:
            raise RuntimeError(f"engine windows overlap: {previous[2:]} and {current[2:]}")

    timings = []
    values = defaultdict(list)
    for phase in ("writer", "reader"):
        d3 = read_rows(args.run / "D3" / f"{phase}-requests.jsonl")
        for policy in ("D0", "D1", "D2-user"):
            peer = read_rows(args.matched_run / policy / f"{phase}-requests.jsonl")
            for projected, reference in zip(d3, peer, strict=True):
                endpoint = (projected["session"], projected["turn"])
                if endpoint != (reference["session"], reference["turn"]):
                    raise RuntimeError(f"{policy} {phase} endpoint order disagrees with D3")
                delta_ms = projected["ttft_ms"] - reference["ttft_ms"]
                timings.append({
                    "phase": phase, "peer": policy, "session": endpoint[0], "turn": endpoint[1],
                    "d3_ms": projected["ttft_ms"], "peer_ms": reference["ttft_ms"],
                    "d3_minus_peer_ms": delta_ms,
                })
                values[(phase, policy)].append(delta_ms)

    report = {
        "d3_run": args.run.name,
        "matched_run": args.matched_run.name,
        "fixture_sha256": qualified["manifest"]["fixture_sha256"],
        "d3_phase_times": timestamp_rows(args.run / "status.csv"),
        "engine_windows_utc": [
            {"started": began.isoformat(), "ended": ended.isoformat(), "policy": policy, "phase": phase}
            for began, ended, policy, phase in windows
        ],
        "scope": "Descriptive verified endpoints from two sequential campaigns on Spark.",
        "aggregates": [
            {"phase": phase, "peer": policy, "rows": len(deltas),
             "median_d3_minus_peer_ms": median(deltas)}
            for (phase, policy), deltas in values.items()
        ],
    }
    with (args.out / "timing-samples.csv").open("x", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(timings[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(timings)
    (args.out / "timing-summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
