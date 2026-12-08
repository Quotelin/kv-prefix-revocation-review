#!/usr/bin/env bash
# Run the paired E5 restore protocol on the pinned Spark engine.
set -euo pipefail

pairs=4
if (( $# )); then
    if [[ $# != 2 || $1 != --pairs || $2 != 8 ]]; then
        printf 'Usage: %s [--pairs 8]\n' "$0" >&2
        exit 2
    fi
    pairs=8
fi

experiment=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$experiment/../.." && pwd)
source "$repo/scripts/spark_idle_guard.sh"
spark_idle_lock "$repo"
test ! -e "$repo/STOP"
hub=$(realpath "${KVSEC_HF_HUB:-"$HOME/.cache/huggingface/hub"}")
image=vllm/vllm-openai@sha256:e51157695347d2cee1b13f1ac05369df6216af5d2991b6ad5a2e700861cba4b1
revision=b968826d9c46dd6066d109eabc6255188de91218
snapshot="models--Qwen--Qwen3-8B/snapshots/$revision"
test -s "$hub/$snapshot/model.safetensors.index.json"
[[ $(docker image inspect --format '{{.Architecture}}' "$image") == arm64 ]]
gpu=$(nvidia-smi --id=0 --query-gpu=name,driver_version,compute_cap --format=csv,noheader)
[[ $gpu == *GB10* ]]

mkdir -p "$experiment/results/raw"
run=$(mktemp -d "$experiment/results/raw/qwen-balanced-XXXXXXXX")
printf '%s\n' "$run"
printf '%s\n' "$gpu" >"$run/gpu.csv"
printf '%s\n' "$image" >"$run/image.txt"
nvidia-smi --query-compute-apps=process_name,used_gpu_memory --format=csv >"$run/compute-apps-before.csv"
spark_idle_start "$run"
findmnt -T "$run" -n -o SOURCE,FSTYPE >"$run/filesystem.txt"
cat "$repo/SOURCE_COMMIT" >"$run/base-commit.txt"
cp "$repo/experiments/H100-E5/config.json" "$run/config.json"
cp "$repo/experiments/H100-E5-REPEAT/config.json" "$run/repeat-config.json"
if [[ $pairs == 8 ]]; then
    python3 - "$run/repeat-config.json" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
config = json.loads(path.read_text())
config["first_restore_by_round"].extend(["managed", "stock", "stock", "managed"])
path.write_text(json.dumps(config, indent=2) + "\n")
PY
fi

if docker run --rm --pull never --network none --gpus device=0 --shm-size 10g \
    --ulimit core=0 --user "$(id -u):$(id -g)" \
    -e HOME=/work -e USER=kvsec -e PYTHONDONTWRITEBYTECODE=1 \
    -e PYTHONPATH=/repo/src:/repo/experiments/H100-E5:/repo/experiments/H100-DEFENSE \
    -e PYTHONHASHSEED=0 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    -e VLLM_HOST_IP=127.0.0.1 -e VLLM_USE_FLASHINFER_SAMPLER=0 \
    --mount "type=bind,source=$repo,target=/repo,readonly" \
    --mount "type=bind,source=$run,target=/work" \
    --mount "type=bind,source=$hub,target=/hub,readonly" \
    --entrypoint bash "$image" /repo/experiments/SPARK-E5/in_container.sh "/hub/$snapshot" \
    >"$run/runner.log" 2>&1; then
    status=0
else
    status=$?
fi
nvidia-smi --query-compute-apps=process_name,used_gpu_memory --format=csv >"$run/compute-apps-after.csv"
spark_idle_finish "$run" || status=$?
printf '%s\n' "$status" >"$run/exit-status.txt"
tail -40 "$run/runner.log"
exit "$status"
