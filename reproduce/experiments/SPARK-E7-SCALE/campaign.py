"""Schedule unchanged H100 E7 arms on a single GB10 with unified-memory checks."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

ROOT = Path(__file__).resolve().parents[2]
H100 = ROOT / "experiments/H100-E7-SCALE"
CONFIG = json.loads((H100 / "config.json").read_text())
WORK = Path("/work")
HUB = Path("/hub")
GIB = 1 << 30
MIB = 1 << 20
ROTATIONS = (("D0", "D1", "D2-user"), ("D1", "D2-user", "D0"), ("D2-user", "D0", "D1"))
FIELDS = ("sessions", "prefix_tokens", "seed", "run", "status", "started_utc", "ended_utc", "exit_code")


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def utc():
    return datetime.now(timezone.utc).isoformat()


def geometry(value):
    try:
        n, prefix = map(int, value.split(":"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected sessions:prefix_tokens") from exc
    if n not in CONFIG["sessions"] or prefix not in CONFIG["approved_prefix_tokens"]:
        raise argparse.ArgumentTypeError("outside the declared E7 matrix")
    return n, prefix


def model_provenance(model):
    source = ROOT / "experiments/H100-SUPPORT-AUTHENTICATED/results/env.json"
    expected = load(source)["provenance"]["model_files_sha256"]
    digests = {}
    for name, digest in expected.items():
        with (model / name).open("rb") as handle:
            observed = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != observed:
            raise ValueError(f"Pinned Qwen hash mismatch for {name}")
        digests[name] = observed
    versions = {}
    for name in ("vllm", "torch", "transformers", "cryptography", "flashinfer-python", "flashinfer-cubin"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    save(WORK / "provenance.json", {"revision": CONFIG["revision"], "model_files_sha256": digests,
                                    "reference": str(source.relative_to(ROOT)), "versions": versions})


def resource_check(arm, model_config, weight_bytes, cuda_total, sessions, prefix, policy):
    block = CONFIG["block_tokens"]
    suffix = CONFIG["suffix_tokens"] + (CONFIG["turns"] - 1) * CONFIG["turn_append_tokens"]
    longest = prefix + suffix + CONFIG["generation_tokens"]
    chain = (longest + block - 1) // block
    slot = 2 * model_config["num_hidden_layers"] * model_config["num_key_value_heads"]
    slot *= model_config["head_dim"] * 2 * block
    slots = chain + 32
    cpu_tier = CONFIG["cpu_tier_bytes"]
    required = weight_bytes + slots * slot + cpu_tier + 2 * chain * slot + 24 * GIB
    memory = next(int(row.split()[1]) * 1024 for row in Path("/proc/meminfo").read_text().splitlines()
                  if row.startswith("MemAvailable:"))
    group_count = {"D0": sessions, "D1": 1, "D2-user": min(2, sessions)}[policy]
    objects = group_count * (prefix // block) + sessions * (suffix // block)
    disk = os.statvfs(arm)
    disk_available = disk.f_bavail * disk.f_frsize
    disk_required = objects * (slot + 33 + disk.f_frsize) + 16 * GIB
    shm = shutil.disk_usage("/dev/shm").free
    projections = {
        "memory_source": "/proc/meminfo MemAvailable, shared CPU/GPU memory",
        "mem_available_bytes": memory, "unified_projection_bytes": required,
        "cuda_reported_total_bytes": cuda_total, "projected_model_context_tokens": chain * block,
        "projected_gpu_slots": slots, "projected_block_bytes": slot,
        "expected_objects": objects, "application_payload_bytes": objects * slot,
        "disk_available_bytes": disk_available, "disk_required_with_reserve_bytes": disk_required,
        "disk_available_inodes": disk.f_favail, "tmpfs_available_bytes": shm,
        "mapped_cpu_tier_bytes": cpu_tier,
    }
    save(arm / "spark-resources-before.json", projections)
    if (required >= memory or disk_required >= disk_available or objects + 1024 >= disk.f_favail
            or cpu_tier + GIB > shm or chain * slot > cpu_tier):
        raise RuntimeError("insufficient projected memory, tmpfs, blocks, disk, or inodes")


def phase_timeout(sessions, prefix):
    # This deadline spreads up to four reader turns over the largest cells.
    # It controls job lifetime and plays no role in admission or qualification.
    return max(1800, 600 + (sessions * prefix + 255) // 256)


def run_phase(command, log, timeout_s):
    with log.open("x") as output:
        return subprocess.run(["timeout", "--kill-after=10s", f"{timeout_s}s", *command],
                              stdout=output, stderr=subprocess.STDOUT, check=False).returncode


def record_quality(run):
    observed = {}
    unreadable = []
    for policy in CONFIG["policies"]:
        arm = run / policy
        streams = {}
        for phase in ("writer", "reader"):
            path = arm / f"{phase}-requests.jsonl"
            if path.is_file():
                streams[phase] = {}
                for number, line in enumerate(path.read_text().splitlines(), start=1):
                    try:
                        row = json.loads(line)
                        streams[phase][row["session"], row["turn"]] = row["output_tokens"]
                    except (ValueError, KeyError, TypeError):
                        unreadable.append({"policy": policy, "phase": phase, "line": number})
        observed[policy] = streams

    def deltas(reference, candidate):
        rows = []
        for key in sorted(reference.keys() & candidate.keys()):
            before, after = reference[key], candidate[key]
            if before != after:
                rows.append({"session": key[0], "turn": key[1], "reference": before, "candidate": after})
        return rows

    restore = {policy: deltas(data.get("writer", {}), data.get("reader", {}))
               for policy, data in observed.items()}
    comparisons = {policy: {phase: deltas(observed["D0"].get(phase, {}), data.get(phase, {}))
                            for phase in ("writer", "reader")}
                   for policy, data in observed.items() if policy != "D0"}
    save(run / "output-comparison.json", {
        "rows": {policy: {phase: len(rows) for phase, rows in data.items()} for policy, data in observed.items()},
        "writer_to_reader_mismatches": restore, "cross_policy_mismatches_vs_D0": comparisons,
        "unreadable_request_rows": unreadable,
    })
    return any(restore.values()) or any(deltas for phases in comparisons.values() for deltas in phases.values())


def run_cell(sessions, prefix, seed, model, model_config, weight_bytes, cuda_total, timeout_s):
    run = Path(mkdtemp(dir=WORK, prefix=f"scale-{sessions}-{prefix}-{seed}-"))
    print(run.name, flush=True)
    shutil.copyfile(H100 / "config.json", run / "config.json")
    bad_phases = []
    with (run / "status.csv").open("x", newline="") as status_file:
        status = csv.writer(status_file, lineterminator="\n")
        status.writerow(("policy", "phase", "exit_code", "started_utc", "ended_utc"))
        for policy in ROTATIONS[seed - 1]:
            if (ROOT / "STOP").exists():
                return run.name, "stopped", 2
            arm = run / policy
            arm.mkdir()
            (arm / "gpu-total-mib.txt").write_text(f"{cuda_total // MIB}\n")
            started = utc()
            try:
                resource_check(arm, model_config, weight_bytes, cuda_total, sessions, prefix, policy)
            except RuntimeError as exc:
                (arm / "resources.log").write_text(str(exc) + "\n")
                status.writerow((policy, "resources", 1, started, utc()))
                status_file.flush()
                bad_phases.append("resources")
                continue
            with TemporaryDirectory(prefix=".payload-", dir=arm) as storage, \
                 TemporaryDirectory(prefix="kvsec-e7-scale-", dir="/dev/shm") as trust:
                for phase in ("prepare", "writer", "reader"):
                    started = utc()
                    cmd = [sys.executable, str(H100 / "measure.py"), phase, str(arm),
                           str(Path(storage) / "cache"), trust, str(model),
                           str(sessions), str(prefix), str(seed), policy]
                    exit_code = run_phase(cmd, arm / f"{phase}.log", timeout_s)
                    status.writerow((policy, phase, exit_code, started, utc()))
                    status_file.flush()
                    if exit_code:
                        bad_phases.append(phase)
                        print(f"{run.name} {policy}/{phase} failed ({exit_code})", flush=True)
                        break
    mismatched = record_quality(run)
    if bad_phases:
        return run.name, "resource_rejected" if set(bad_phases) == {"resources"} else "phase_failed", 1
    code = run_phase([sys.executable, str(H100 / "summarize.py"), str(run)],
                     run / "summarize.log", timeout_s)
    if code:
        return run.name, "measured_output_mismatch" if mismatched else "unqualified", code
    return run.name, "validated", 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", action="append", type=geometry, help="include a sessions:prefix pair")
    parser.add_argument("--skip-cell", action="append", type=geometry, default=[], help="skip a previously run pair")
    parser.add_argument("--seed", action="append", type=int, choices=(1, 2, 3))
    parser.add_argument("--phase-timeout", type=int, metavar="SECONDS", help="override the per-cell deadline")
    args = parser.parse_args()
    if args.phase_timeout is not None and args.phase_timeout < 1:
        parser.error("--phase-timeout must be positive")
    grid = args.cell or [(n, prefix) for prefix in CONFIG["approved_prefix_tokens"] for n in CONFIG["sessions"]]
    cells = [cell for cell in dict.fromkeys(grid) if cell not in args.skip_cell]
    seeds = list(dict.fromkeys(args.seed or (1, 2, 3)))
    if not cells:
        parser.error("selection contains no cells")
    deadlines = {(n, p): args.phase_timeout or phase_timeout(n, p) for n, p in cells}
    save(WORK / "campaign-plan.json", {
        "cells": [{"sessions": n, "prefix_tokens": p, "phase_timeout_seconds": deadlines[n, p]}
                  for n, p in cells],
        "seeds": seeds,
        "batch_invariant": os.getenv("VLLM_BATCH_INVARIANT", "0"),
        "rowwise_residual_norm": os.getenv("KVSEC_ROW_RESIDUAL_NORM", "0"),
    })

    model = HUB / "models--Qwen--Qwen3-8B/snapshots" / CONFIG["revision"]
    model_config = load(model / "config.json")
    weight_bytes = load(model / "model.safetensors.index.json")["metadata"]["total_size"]
    model_provenance(model)
    import torch
    gpu = torch.cuda.get_device_properties(0)
    if (gpu.major, gpu.minor) != (12, 1) or "GB10" not in gpu.name:
        raise RuntimeError(f"Expected Spark GB10 at compute capability 12.1, got {gpu.name}")
    save(WORK / "cuda-environment.json", {"gpu": gpu.name, "compute_capability": [gpu.major, gpu.minor],
                                         "cuda_reported_total_bytes": gpu.total_memory})
    failed = False
    with (WORK / "cells.csv").open("x", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(FIELDS)
        for seed in seeds:
            for n, prefix in cells:
                if (ROOT / "STOP").exists():
                    raise SystemExit(2)
                started = utc()
                run, status, code = run_cell(n, prefix, seed, model, model_config, weight_bytes,
                                             gpu.total_memory, deadlines[n, prefix])
                writer.writerow((n, prefix, seed, run, status, started, utc(), code))
                output.flush()
                print(f"{n}/{prefix}/{seed}: {status}", flush=True)
                failed |= code != 0
    raise SystemExit(int(failed))


if __name__ == "__main__":
    main()
