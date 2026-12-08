"""Recheck the independent Spark E5 cohort and preserve its paired outcomes."""

import argparse
import csv
import json
import runpy
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
E5 = HERE.parent / "H100-E5"
REPEAT = HERE.parent / "H100-E5-REPEAT"
SCHEDULE = ["stock", "managed", "managed", "stock", "managed", "stock", "stock", "managed"]


def read_csv(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def read_json(path):
    return json.loads(path.read_text())


def verify_monitor(raw, count):
    if (raw / "exit-status.txt").read_text().strip() != "0":
        raise ValueError("the Spark launcher did not complete with a clean exit")
    for boundary in ("before", "after"):
        if read_csv(raw / f"compute-apps-{boundary}.csv"):
            raise ValueError(f"a compute client was present {boundary} the cohort")
    if (raw / "unexpected-compute-apps.csv").read_text().strip():
        raise ValueError("the compute monitor recorded unexpected activity")
    with (raw / "compute-apps-during.csv").open(newline="") as source:
        engines = {row[1].strip() for row in csv.reader(source)
                   if len(row) == 3 and row[2].strip() == "VLLM::EngineCore"}
    if len(engines) != count:
        raise ValueError(f"monitor observed {len(engines)} named engines, expected {count}")
    return len(engines)


def verify_rounds(raw, order):
    expected = {(0, phase) for phase in ("initialize", "managed-populate", "stock-populate")}
    expected.update((index, phase) for index in range(1, len(order) + 1)
                    for phase in ("stock-restore", "managed-restore", "recompute", "verification"))
    phases = [row for row in read_csv(raw / "status.csv") if row["phase"] != "io-probe"]
    if len(phases) != len(expected) or {(int(row["round"]), row["phase"]) for row in phases} != expected:
        raise ValueError("the phase ledger does not cover every planned round")
    if any(row["exit_code"] != "0" for row in phases):
        raise ValueError("the phase ledger contains an unsuccessful phase")

    verify = runpy.run_path(str(REPEAT / "summarize.py"))["read_round"]
    samples, processes = [], []
    with TemporaryDirectory(prefix="kvsec-e5-eight-recheck-") as temporary:
        for index, first in enumerate(order, 1):
            recorded = raw / f"round-{index}"
            staged = Path(temporary) / recorded.name
            staged.mkdir()
            for name in ("config.json", "packages.json", "gpu.csv", "filesystem.txt",
                         "stock-populate.json", "managed-populate.json", "managed-restore.json",
                         "stock-restore.json", "recompute.json"):
                (staged / name).symlink_to(recorded / name)
            subprocess.run([sys.executable, str(E5 / "summarize.py"), str(staged)],
                           check=True, stdout=subprocess.DEVNULL)
            for name in ("summary.json", "samples.csv"):
                if (recorded / name).read_bytes() != (staged / name).read_bytes():
                    raise ValueError(f"round {index} {name} differs after a fresh reduction")
            _, new_processes, new_samples = verify(raw, index, first)
            samples.extend(new_samples)
            processes.extend({"round": index, **item} for item in new_processes)

    for key in ("engine_pid", "driver_pid"):
        if len({item[key] for item in processes}) != 3 * len(order):
            raise ValueError(f"rounds reused a {key}")
    for name, reconstructed in (("paired-samples.csv", samples), ("round-provenance.json", processes)):
        if name.endswith(".csv"):
            replay = [{key: str(value) for key, value in item.items()} for item in reconstructed]
            checked = read_csv(raw / name)
        else:
            replay = reconstructed
            checked = read_json(raw / name)
        if replay != checked:
            raise ValueError(f"the fresh reduction disagrees with {name}")
    return samples


def reduce_pairs(samples):
    by_round = defaultdict(list)
    by_order = defaultdict(list)
    for row in samples:
        by_round[row["round"], row["first_restore"]].append(row)
    pairs = []
    for (index, first), rows in by_round.items():
        delta = round(median(row["managed_restore_ms"] - row["recompute_ms"] for row in rows), 6)
        by_order[first].append(delta)
        pairs.append({"round": index, "first_restore": first, "prompt_seeds": len(rows),
                      "protected_minus_recompute_ms": delta})
    values = [row["protected_minus_recompute_ms"] for row in pairs]
    return pairs, by_order, values


def archive(raw, out):
    design = read_json(raw / "repeat-config.json")
    order = design["first_restore_by_round"]
    if order != SCHEDULE:
        raise ValueError("the recorded eight-round order differs from the prescribed order")
    engines = verify_monitor(raw, 2 + 3 * len(order))
    samples = verify_rounds(raw, order)

    pairs, by_order, values = reduce_pairs(samples)
    resample = runpy.run_path(str(REPEAT / "summarize.py"))["resampling_band"]
    report = {
        "raw_run": raw.name,
        "independent_process_pairs": len(pairs),
        "matched_seed_triplets": len(samples),
        "observed_engine_processes": engines,
        "all_seeds_exact_with_three_routes": True,
        "expected_promotions_verified_per_request": True,
        "primary_endpoint": "paired protected filesystem restore minus recompute TTFT",
        "median_ms": median(values),
        "observed_range_ms": [min(values), max(values)],
        "pairs_faster_than_recompute": sum(value < 0 for value in values),
        "order_stratified_bootstrap_95_percent_interval_ms": resample(
            by_order, design["bootstrap_seed"], design["bootstrap_draws"]),
        "scope": "one Spark, fixed fixture and storage protocol",
    }
    out.mkdir(parents=True)
    for name in ("base-commit.txt", "config.json", "exit-status.txt", "filesystem.txt", "gpu.csv", "image.txt",
                 "model-files-sha256.json", "packages.json", "paired-samples.csv", "repeat-config.json",
                 "round-provenance.json", "rounds.csv", "status.csv", "summary.json"):
        shutil.copyfile(raw / name, out / name)
    with (out / "pair-medians.csv").open("x", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(pairs[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(pairs)
    (out / "replication.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    options = parser.parse_args()
    archive(options.run.resolve(), options.out)


if __name__ == "__main__":
    main()
