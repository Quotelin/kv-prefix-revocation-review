#!/usr/bin/env bash
# Qualification only, potentially concurrent with the authorized GPU1 campaign.
set -euo pipefail
experiment=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$experiment/../.." && pwd)
python=${KVSEC_ENGINE_PYTHON:-"$repo/.venv/h100-engine/bin/python"}
model="$repo/experiments/H100-E0/results/raw/Qwen3-8B-b968826"
sessions=${1:-4}
prefix=${2:-2048}
seed=${3:-1}
[[ $seed == 1 || $seed == 2 || $seed == 3 ]]
test -f "$model/model.safetensors.index.json"
[[ $(findmnt -n -o FSTYPE -T /dev/shm) == tmpfs ]]
read -r uuid model_name total used < <(
    nvidia-smi -i 2 --query-gpu=uuid,name,memory.total,memory.used --format=csv,noheader,nounits |
        awk -F ', ' '{gsub(/ /, "_", $2); print $1, $2, $3, $4}'
)
if [[ "$model_name" != *H100* || "$used" != 0 ]]; then
    printf 'Physical GPU 2 must be an idle H100\n' >&2
    exit 1
fi
if [[ -n $(nvidia-smi -i 2 --query-compute-apps=pid --format=csv,noheader,nounits) ]]; then
    printf 'Physical GPU 2 has active compute processes\n' >&2
    exit 1
fi
mkdir -p "$experiment/results/raw"
run=$(mktemp -d "$experiment/results/raw/scale-$sessions-$prefix-$seed-XXXXXXXX")
arm="$run/D3"
mkdir "$arm"
scratch=$(mktemp -d "$arm/.payload-XXXXXXXX")
trust=$(mktemp -d /dev/shm/kvsec-e7-d3-scale-XXXXXXXX)
cleanup() {
    "$python" - "$scratch" "$trust" "$arm" <<'PY'
from pathlib import Path
from shutil import rmtree
import sys

payload, authority, arm = map(Path, sys.argv[1:])
if payload.parent != arm or not payload.name.startswith(".payload-"):
    raise RuntimeError("unexpected transient cache path")
if authority.parent != Path("/dev/shm") or not authority.name.startswith("kvsec-e7-d3-scale-"):
    raise RuntimeError("unexpected authority path")
rmtree(payload)
rmtree(authority)
PY
}
trap cleanup EXIT
printf 'Qualification directory %s\n' "$run"
printf '%s\n' "$total" >"$arm/gpu-total-mib.txt"
printf 'phase,exit_code,started_utc,finished_utc\n' >"$run/status.csv"
cp "$repo/experiments/H100-E7-SCALE/config.json" "$run/config.json"
nvidia-smi -i 2 --query-gpu=index,name,driver_version,compute_cap,memory.total --format=csv >"$run/gpu.csv"
findmnt -T "$run" -n -o SOURCE,FSTYPE >"$run/filesystem.txt"
cat "$repo/SOURCE_COMMIT" >"$run/base-commit.txt"
export CUDA_VISIBLE_DEVICES="$uuid" PYTHONPATH="$repo/src:$experiment${PYTHONPATH:+:$PYTHONPATH}"
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONHASHSEED=0
export VLLM_HOST_IP=127.0.0.1 VLLM_USE_FLASHINFER_SAMPLER=0
export HF_HOME="$run/hf" XDG_CACHE_HOME="$run/xdg" TRITON_CACHE_DIR="$run/triton"
export TORCHINDUCTOR_CACHE_DIR="$run/torchinductor" FLASHINFER_WORKSPACE_BASE="$run/flashinfer"
"$python" - <<'PY' >"$run/packages.json"
from importlib.metadata import version
import json
packages = ("vllm", "torch", "transformers", "cryptography", "flashinfer-python", "flashinfer-cubin")
print(json.dumps({name: version(name) for name in packages}, indent=2))
PY
timeout_s=$("$python" -c 'from pathlib import Path; import json,sys; print(json.loads(Path(sys.argv[1]).read_text())["phase_timeout_s"])' "$run/config.json")
for phase in prepare writer reader; do
    began=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    arguments=("$phase" "$arm" "$scratch/cache" "$trust" "$model" "$sessions" "$prefix" "$seed")
    if timeout --kill-after=10s "${timeout_s}s" "$python" "$experiment/measure.py" "${arguments[@]}" >"$arm/$phase.log" 2>&1; then
        printf '%s,0,%s,%s\n' "$phase" "$began" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >>"$run/status.csv"
    else
        rc=$?
        printf '%s,%s,%s,%s\n' "$phase" "$rc" "$began" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >>"$run/status.csv"
        tail -24 "$arm/$phase.log" >&2
        exit "$rc"
    fi
done
