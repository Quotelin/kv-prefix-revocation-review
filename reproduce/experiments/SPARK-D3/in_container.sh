#!/usr/bin/env bash
set -euo pipefail
mode=$1
shift
run=/work
arm="$run/D3"
experiments=/repo/experiments
model="$run/model"
trust=$(mktemp -d /dev/shm/kvsec-spark-d3-XXXXXXXX)
mkdir "$arm"
printf 'phase,exit_code,started_utc,finished_utc\n' >"$run/status.csv"

phase_run() {
    local phase=$1 timeout_s=$2 started status=0
    shift 2
    started=$(date -u +%FT%TZ)
    timeout --kill-after=10s "${timeout_s}s" "$@" >"$arm/$phase.log" 2>&1 || status=$?
    printf '%s,%s,%s,%s\n' "$phase" "$status" "$started" "$(date -u +%FT%TZ)" >>"$run/status.csv"
    if (( status != 0 )); then
        tail -40 "$arm/$phase.log" >&2
        return "$status"
    fi
}

python3 - "$model" <<'PY'
import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys

root = Path("/work")
model = Path(sys.argv[1])
experiments = Path("/repo/experiments")
config = json.loads((experiments / "H100-SUPPORT/config.json").read_text())
env = json.loads((experiments / "H100-SUPPORT-AUTHENTICATED/results/env.json").read_text())
revision = config["revision"]
source = Path("/hub/models--Qwen--Qwen3-8B/snapshots") / revision
metadata = model / ".cache/huggingface/download"
metadata.mkdir(parents=True)
for path in source.iterdir():
    (model / path.name).symlink_to(path)
digests = {}
for name, expected in env["provenance"]["model_files_sha256"].items():
    with (model / name).open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != expected:
        raise RuntimeError(f"model digest differs for {name}")
    if name.endswith(".safetensors"):
        (metadata / f"{name}.metadata").write_text(f"{revision}\n{digest}\n0\n")
    digests[name] = digest
(root / "model-files-sha256.json").write_text(json.dumps(digests, indent=2) + "\n")
packages = {}
for name in ("vllm", "torch", "transformers", "cryptography", "flashinfer-python", "flashinfer-cubin"):
    try:
        packages[name] = version(name)
    except PackageNotFoundError:
        packages[name] = None
(root / "packages.json").write_text(json.dumps(packages, indent=2) + "\n")
PY

if [[ $mode == support ]]; then
    python3 "$experiments/H100-SUPPORT-AUTHENTICATED/measure.py" \
        initialize "$run" "$model" /fixture.json >"$run/initialize.log" 2>&1 || {
        tail -40 "$run/initialize.log" >&2
        exit 1
    }
    source="$experiments/H100-E7-D3"
    for phase in prepare writer revoke reader; do
        phase_run "$phase" 600 python3 "$source/measure.py" "$phase" "$run" "$arm" "$trust" "$model"
    done
    python3 "$source/summarize.py" "$run" --out "$run/report"
else
    cp "$experiments/H100-E7-SCALE/config.json" "$run/config.json"
    python3 - "$model" "$1" "$2" <<'PY'
import json
import runpy
import sys
from pathlib import Path

import torch

gpu = torch.cuda.get_device_properties(0)
if (gpu.major, gpu.minor) != (12, 1) or "GB10" not in gpu.name:
    raise RuntimeError("D3 scale run requires NVIDIA GB10")
# Use the same device total as the scoped preflight without querying live CUDA allocations.
total = gpu.total_memory
arm = Path("/work/D3")
(arm / "gpu-total-mib.txt").write_text(f"{total // (1 << 20)}\n")
model = Path(sys.argv[1])
model_config = json.loads((model / "config.json").read_text())
weight_bytes = json.loads((model / "model.safetensors.index.json").read_text())["metadata"]["total_size"]
sessions, prefix = map(int, sys.argv[2:])
resource_check = runpy.run_path(
    "/repo/experiments/SPARK-E7-SCALE/campaign.py"
)["resource_check"]
# D3 has the same conservative object-count upper bound as D1.
resource_check(arm, model_config, weight_bytes, total, sessions, prefix, "D1")
PY
    source="$experiments/H100-E7-D3-SCALE"
    timeout_s=${KVSEC_D3_PHASE_TIMEOUT_S:-$(python3 -c 'import json; print(json.load(open("/work/config.json"))["phase_timeout_s"])')}
    [[ $timeout_s =~ ^[1-9][0-9]*$ ]]
    printf '%s\n' "$timeout_s" >"$run/phase-timeout.txt"
    scratch=$(mktemp -d "$arm/.payload-XXXXXXXX")
    trap 'rm -rf -- "$scratch"' EXIT
    for phase in prepare writer reader; do
        phase_run "$phase" "$timeout_s" python3 "$source/measure.py" \
            "$phase" "$arm" "$scratch/cache" "$trust" "$model" "$@"
    done
fi
