"""Run the gated tenant studies on the Spark GPU."""
from __future__ import annotations

import argparse
import csv
import ctypes
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from campaign import CONFIG as SCALE
from campaign import model_provenance, resource_check, run_phase, utc
from fixture import CONFIG, PREFIX, build_tickets, prepare_fixture, verify_inputs
from validate import load, save, validate_group

ROOT = Path(__file__).resolve().parents[2]
WORK = Path("/work")
H100 = ROOT / "experiments/H100-E7-SCALE"
MODEL = Path("/hub/models--Qwen--Qwen3-8B/snapshots") / SCALE["revision"]
POLICIES = ("D0", "D2-user")


def cuda_capacity():
    gpu_query = ["nvidia-smi", "--id=0", "--query-gpu=name,compute_cap", "--format=csv,noheader,nounits"]
    name, capability = subprocess.check_output(gpu_query, text=True).strip().split(", ")
    if capability != "12.1" or "GB10" not in name:
        raise RuntimeError(f"expected GB10 at compute capability 12.1, got {name} {capability}")
    driver = ctypes.CDLL("libcuda.so.1")
    device, total = ctypes.c_int(), ctypes.c_size_t()
    if (driver.cuInit(0) or driver.cuDeviceGet(ctypes.byref(device), 0)
            or driver.cuDeviceTotalMem_v2(ctypes.byref(total), device) or not total.value):
        raise RuntimeError("unable to query total Spark GPU memory without making a CUDA context")
    save(WORK / "cuda-environment.json", {"gpu": name, "compute_capability": capability,
                                        "cuda_reported_total_bytes": total.value})
    return total.value


def stop_if_requested():
    if (ROOT / "STOP").exists():
        raise SystemExit(2)


def new_group(study, label, seed, count, fixture, policies, hardware):
    stop_if_requested()
    group = WORK / label
    group.mkdir()
    verify_inputs(fixture)
    save(group / "fixture-input.json", fixture)
    save(group / "schedule.json", {"study": study, "label": label, "seed": seed, "tenants": count,
                                  "policies_in_order": policies})
    errors = []
    with (group / "phases.csv").open("x", newline="") as output:
        log = csv.writer(output, lineterminator="\n")
        log.writerow(("policy", "phase", "exit_code", "started_utc", "ended_utc"))
        for policy in policies:
            arm = group / policy
            arm.mkdir()
            (arm / "gpu-total-mib.txt").write_text(f"{hardware[2] // (1 << 20)}\n")
            sessions = len(fixture["assignments"])
            try:
                resource_check(arm, *hardware, sessions, PREFIX, "D0")
            except RuntimeError as exc:
                errors.append(f"{policy}/resources: {exc}")
                continue
            with TemporaryDirectory(prefix=".payload-", dir=arm) as payload, \
                 TemporaryDirectory(prefix="kvsec-e7-tenant-", dir="/dev/shm") as trust:
                phases = ("prepare", "writer", "revoke", "reader") if study == "isolation" else (
                    "prepare", "writer", "reader",
                )
                for phase in phases:
                    stop_if_requested()
                    started = utc()
                    command = [sys.executable, str(H100 / "measure.py"), phase, str(arm),
                               str(Path(payload) / "cache"), trust, str(MODEL), str(sessions), str(PREFIX),
                               str(seed), policy, "--fixture-input", str(group / "fixture-input.json")]
                    code = run_phase(command, arm / f"{phase}.log", CONFIG["phase_timeout_seconds"])
                    log.writerow((policy, phase, code, started, utc()))
                    output.flush()
                    print(f"{label} {policy}/{phase} returned {code}", flush=True)
                    if code:
                        errors.append(f"{policy}/{phase}: exit {code}")
                        break
    return validate_group(group, fixture, policies, errors)


def isolation(tokenizer, hardware, limit):
    seed = CONFIG["isolation_seed"]
    fixture = prepare_fixture(build_tickets(tokenizer, seed, list("ABCDE")), "isolation")
    reports = []
    for repeat in range(1, limit + 1):
        label = f"repeat-{repeat}"
        report = new_group("isolation", label, seed, 3, fixture, ("D2-user",), hardware)
        previous_pids = {key: {phase[key] for old in reports for phase in old["processes"].values()}
                         for key in ("driver_pid", "engine_pid")}
        processes = report["arms"].get("D2-user", {}).get("processes", {})
        independence = all(not previous_pids[key].intersection(phase[key] for phase in processes.values())
                           for key in previous_pids)
        reports.append({"label": label, "qualified": report["qualified"] and independence,
                        "processes": processes, "independent_processes": independence})
        save(WORK / "gate.json", {"requested_repeats": limit, "repeats": reports})
        if repeat == 1 and not reports[0]["qualified"]:
            print("Isolation pilot did not qualify; independent repeats are gated.", flush=True)
            break
    return len(reports) == limit and all(report["qualified"] for report in reports)


def sharing(tokenizer, hardware, pilot_only):
    labels = [f"s{index:03}" for index in range(CONFIG["sharing_tickets"])]
    counts, seeds = CONFIG["sharing_tenant_counts"], CONFIG["sharing_seeds"]
    if pilot_only:
        seeds = seeds[:1]
    reports = []
    for seed_index, seed in enumerate(seeds):
        inputs = build_tickets(tokenizer, seed, labels)
        fixtures = {count: prepare_fixture(inputs, "sharing", count) for count in counts}
        for count_index, count in enumerate(counts):
            fixture = fixtures[count]
            verify_inputs(fixture)
            if set(Counter(row["tenant"] for row in fixture["assignments"].values()).values()) != {len(labels) // count}:
                raise ValueError("tickets were not distributed evenly")
            if any([x["agent"] for x in candidate["assignments"].values()]
                   != [x["agent"] for x in fixture["assignments"].values()] for candidate in fixtures.values()):
                raise ValueError("agent assignments changed with the tenant count")
            policies = POLICIES if (seed_index + count_index) % 2 == 0 else POLICIES[::-1]
            label = f"tenants-{count}-seed-{seed}"
            report = new_group("sharing", label, seed, count, fixture, policies, hardware)
            reports.append({"label": label, "tenants": count, "seed": seed, "input_sha256": inputs["input_sha256"],
                            "policies_in_order": policies, "qualified": report["qualified"]})
            save(WORK / "gate.json", {"requested_pairs": len(counts) * len(seeds), "pairs": reports})
        if seed_index == 0 and not all(report["qualified"] for report in reports):
            print("One or more pilot pairs did not qualify; expansion is gated.", flush=True)
            break
    return len(reports) == len(counts) * len(seeds) and all(report["qualified"] for report in reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("isolation", "sharing"))
    parser.add_argument("--pilot-only", action="store_true")
    args = parser.parse_args()
    if any(os.environ.get(key) != value for key, value in CONFIG["environment"].items()):
        raise RuntimeError("runner must use the declared numeric profile")
    model_provenance(MODEL)
    total = cuda_capacity()
    hardware = load(MODEL / "config.json"), load(MODEL / "model.safetensors.index.json")["metadata"]["total_size"], total
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    if args.study == "isolation":
        passed = isolation(tokenizer, hardware, 1 if args.pilot_only else CONFIG["isolation_repeats"])
    else:
        passed = sharing(tokenizer, hardware, args.pilot_only)
    raise SystemExit(int(not passed))


if __name__ == "__main__":
    main()
