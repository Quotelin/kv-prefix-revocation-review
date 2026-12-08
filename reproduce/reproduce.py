#!/usr/bin/env python3
"""Rerun the principal DGX Spark experiments from the concise paper."""

import argparse
import csv
import fcntl
import hashlib
import itertools
import json
import os
import platform
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT / "experiments"
OUTPUTS = ROOT / "runs"
IMAGE = "vllm/vllm-openai@sha256:e51157695347d2cee1b13f1ac05369df6216af5d2991b6ad5a2e700861cba4b1"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
MODEL_HASHES = EXPERIMENTS / "H100-SUPPORT-AUTHENTICATED/results/env.json"
SESSIONS = (4, 16, 64)
PREFIXES = (2048, 8192, 32768)
SEEDS = (1, 2, 3)
CAMPAIGNS = ("engine", "revocation", "sharing", "restore", "publication",
             "host-tier", "memory", "lifecycle", "ablation", "scale")


def checked_output(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def require_idle():
    if checked_output("nvidia-smi", "-i", "0", "--query-compute-apps=pid",
                      "--format=csv,noheader"):
        raise RuntimeError("GPU 0 has active compute clients. Use an idle Spark.")


def preflight(verify_model=False):
    if platform.system() != "Linux" or platform.machine() != "aarch64":
        raise RuntimeError("Expected an ARM64 DGX Spark running Linux.")
    gpu = checked_output("nvidia-smi", "-i", "0",
                         "--query-gpu=name,driver_version,compute_cap", "--format=csv,noheader")
    if "GB10" not in gpu or gpu.split(",")[-1].strip() != "12.1":
        raise RuntimeError(f"Expected Spark GB10 (compute capability 12.1). Found {gpu}.")
    if checked_output("docker", "image", "inspect", "--format", "{{.Architecture}}", IMAGE) != "arm64":
        raise RuntimeError("Expected the pinned ARM64 image. See README.md.")
    hub = Path(os.environ.get("KVSEC_HF_HUB", Path.home() / ".cache/huggingface/hub")).resolve()
    snapshot = hub / "models--Qwen--Qwen3-8B" / "snapshots" / REVISION
    expected = json.loads(MODEL_HASHES.read_text())["provenance"]["model_files_sha256"]
    for name, digest in expected.items():
        path = snapshot / name
        if not path.is_file():
            raise RuntimeError(f"The pinned model is missing {name}. See README.md.")
        if verify_model:
            with path.open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                    raise RuntimeError(f"Pinned model hash disagrees for {name}.")
    print(f"GPU: {gpu}\nPinned ARM64 image and model files present.", flush=True)
    if verify_model:
        print(f"Model SHA-256 verified for {len(expected)} files.", flush=True)


def command(args, log, **overrides):
    if (ROOT / "STOP").exists():
        raise RuntimeError("STOP exists at the kit root.")
    args = [str(value) for value in args]
    print(f"{shlex.join(args)}\n  log: {log.relative_to(ROOT)}", flush=True)
    env = {**os.environ, "KVSEC_REQUIRE_IDLE": "1", "PYTHONDONTWRITEBYTECODE": "1",
           **overrides}
    with log.open("x") as output:
        return subprocess.run(args, cwd=ROOT, env=env, stdout=output,
                              stderr=subprocess.STDOUT, check=False).returncode


def launch(campaign, log, *args, **overrides):
    require_idle()
    status = command(["bash", EXPERIMENTS / campaign / "run.sh", *args], log, **overrides)
    with log.open() as output:
        name = output.readline().strip()
    raw = Path(name).resolve()
    expected = EXPERIMENTS / campaign / "results/raw"
    if not name or raw.parent != expected.resolve() or not raw.is_dir():
        raise RuntimeError(f"Launcher did not provide a run directory (exit {status}). See {log}.")
    return status, raw


def reduce(script, log, *args, **overrides):
    status = command([sys.executable, ROOT / script, *args], log, **overrides)
    if status:
        raise RuntimeError(f"Analysis failed with exit {status}. See {log}.")


def run_campaign(name, output):
    if name == "ablation":
        script = "experiments/SPARK-E5-SUPPLEMENT/ablation"
        samples = output / "samples.csv"
        reduce(f"{script}/publication.py", output / "measure.log", samples,
               PYTHONPATH=str(ROOT / "src"))
        reduce(f"{script}/summarize.py", output / "summary.json", samples)
        return
    if name == "memory":
        for mode in ("cpu", "gpu"):
            status, raw = launch("SPARK-PREFIX-CONTROLS", output / f"{mode}-measure.log", mode)
            if status:
                raise RuntimeError(f"{mode} control returned {status}. Records: {raw}")
            reduce("experiments/H100-E0/summarize_memory.py", output / f"{mode}-reduce.log",
                   raw, "--experiment", mode, "--out", output / f"{mode}-summary.csv",
                   "--samples-out", output / f"{mode}-samples.csv")
        return

    if name == "host-tier":
        campaign = "SPARK-PREFIX-CONTROLS"
        status, raw = launch(campaign, output / "measure.log", "crossover")
        if status:
            raise RuntimeError(f"{campaign} returned {status}. Records: {raw}")
        reduce("experiments/H100-E0/summarize_crossover.py", output / "reduce.log", raw,
               "--out", output / "summary.csv",
               "--samples-out", output / "samples.csv")
        return

    campaign, args = {
        "engine": ("SPARK-ENGINE-REJECTION", ()),
        "revocation": ("SPARK-E7-TENANTS", ("isolation",)),
        "sharing": ("SPARK-E7-TENANTS", ("sharing",)),
        "restore": ("SPARK-E5", ("--pairs", "8")),
        "publication": ("E5b_publication_breakdown", ()),
        "lifecycle": ("SPARK-E5-SUPPLEMENT", ()),
    }[name]
    status, raw = launch(campaign, output / "measure.log", *args)
    (output / "raw-path.txt").write_text(f"{raw.relative_to(ROOT)}\n")
    if status:
        raise RuntimeError(f"{campaign} returned {status}. Records: {raw}")

    script = f"experiments/{campaign}"
    if name == "restore":
        reduce(f"{script}/archive_clean_eight.py", output / "reduce.log", raw,
               "--out", output / "summary")
    if name == "engine" or name == "publication":
        reduce(f"{script}/summarize.py", output / "reduce.log", raw,
               "--out", output / "summary")
    if name == "publication":
        reduce(f"{script}/analyze_paired.py", output / "paired-bootstrap.csv", output / "summary")
    if name in ("revocation", "sharing"):
        reduce(f"{script}/archive.py", output / "reduce.log", *args, raw,
               "--out", output / "summary")


def coordinate(value):
    try:
        sessions, prefix, seed = map(int, value.split(":"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("use SESSIONS:PREFIX:SEED") from error
    if sessions not in SESSIONS or prefix not in PREFIXES or seed not in SEEDS:
        raise argparse.ArgumentTypeError("coordinate outside the Spark scale grid")
    return sessions, prefix, seed


def run_scale(output, cells, original):
    profile = "0" if original else "1"
    numerics = {"VLLM_BATCH_INVARIANT": profile, "KVSEC_ROW_RESIDUAL_NORM": profile}
    tested = []
    for sessions, prefix, seed in cells:
        cell = output / f"{sessions}-{prefix}-{seed}"
        cell.mkdir()
        scoped_rc, matrix = launch("SPARK-E7-SCALE", cell / "scoped.log",
                                   "--cell", f"{sessions}:{prefix}", "--seed", seed, **numerics)
        with (matrix / "cells.csv").open(newline="") as source:
            entry, = csv.DictReader(source)
        scoped = matrix / entry["run"]
        timeout = str(1800 + sessions * prefix // 96)
        d3_rc, d3 = launch("SPARK-D3", cell / "d3.log", "scale", sessions, prefix, seed,
                           KVSEC_D3_PHASE_TIMEOUT_S=timeout, **numerics)
        matched = cell / "matched"
        matched_rc = ""
        if scoped_rc == d3_rc == 0:
            matched_rc = command([sys.executable, EXPERIMENTS / "SPARK-D3/summarize_scale.py",
                                   d3, scoped, "--out", matched], cell / "matched.log")
        tested.append({
            "sessions": sessions, "prefix_tokens": prefix, "seed": seed,
            "status": "pass" if scoped_rc == d3_rc == matched_rc == 0 else "unqualified",
            "scoped_exit_code": scoped_rc, "d3_exit_code": d3_rc, "matched_exit_code": matched_rc,
            "scoped_detail": entry["status"], "scoped_run": scoped.relative_to(ROOT),
            "d3_run": d3.relative_to(ROOT), "matched_run": matched.relative_to(ROOT),
        })
        with (output / "coverage.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(tested[0]))
            writer.writeheader()
            writer.writerows(tested)
    if any(row["status"] == "pass" for row in tested):
        summary = output / "qualified-cell-costs.csv"
        reduce("experiments/SPARK-E7-SCALE/summarize_qualified_cost.py",
               output / "reduce.log", "--coverage", output / "coverage.csv", "--out", summary)
        reduce("experiments/SPARK-E7-SCALE/aggregate_geometry.py",
               output / "aggregate.log", summary, output / "qualified-by-geometry.csv")
    qualified = sum(row["status"] == "pass" for row in tested)
    print(f"Scale: {qualified}/{len(tested)} cells qualified.")
    return 0 if original or qualified == len(tested) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", choices=("check", "all", *CAMPAIGNS))
    parser.add_argument("--cell", action="append", type=coordinate, help="scale only, repeatable")
    parser.add_argument("--original", action="store_true", help="scale only: use original numerical profile")
    args = parser.parse_args()
    if (args.cell or args.original) and args.campaign != "scale":
        parser.error("--cell and --original apply to scale")
    if args.campaign == "check":
        preflight(verify_model=True)
        require_idle()
        return 0

    plan = CAMPAIGNS if args.campaign == "all" else (args.campaign,)
    if any(name != "ablation" for name in plan):
        preflight()
    OUTPUTS.mkdir(exist_ok=True)
    with (OUTPUTS / ".spark.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another process is running this kit.") from error
        output = Path(tempfile.mkdtemp(prefix=f"{args.campaign}-", dir=OUTPUTS))
        print(f"Run: {output}", flush=True)
        status = 0
        for name in plan:
            destination = output / name
            destination.mkdir()
            if name == "scale":
                cells = args.cell or [(n, p, seed) for seed, p, n in
                                      itertools.product(SEEDS, PREFIXES, SESSIONS)]
                status = run_scale(destination, list(dict.fromkeys(cells)), args.original)
            else:
                run_campaign(name, destination)
        return status


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"Spark reproduction: {error}", file=sys.stderr)
        raise SystemExit(1)
