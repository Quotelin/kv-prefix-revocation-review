#!/usr/bin/env bash
# Execute pinned prefix controls on GB10, serialized with Spark diagnostics.
set -euo pipefail
umask 077
experiment=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$experiment/../.." && pwd)
mode=$1
case "$mode" in cpu|gpu|crossover) ;; *) exit 2 ;; esac
hub=$(realpath "${KVSEC_HF_HUB:-"$HOME/.cache/huggingface/hub"}")
model=/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218
image=vllm/vllm-openai@sha256:e51157695347d2cee1b13f1ac05369df6216af5d2991b6ad5a2e700861cba4b1
mkdir -p "$experiment/results/raw" "$repo/experiments/SPARK-E7-DIAGNOSTICS/results/raw"
exec {gpu_lock}>"$repo/experiments/SPARK-E7-DIAGNOSTICS/results/raw/.diagnostics.lock"
flock "$gpu_lock"
test ! -e "$repo/STOP"
run=$(mktemp -d "$experiment/results/raw/$mode-XXXXXXXX")
printf '%s\n' "$run"
nvidia-smi -i 0 --query-gpu=name,driver_version,compute_cap --format=csv >"$run/gpu.csv"
nvidia-smi -i 0 --query-compute-apps=process_name,used_gpu_memory --format=csv >"$run/compute-apps-before.csv"
findmnt -T "$run" -n -o SOURCE,FSTYPE >"$run/filesystem.txt"
printf '%s\n' "$image" >"$run/image.txt"
sha256sum "$repo"/experiments/H100-E0/{measure.py,config.json,crossover-config.json} >"$run/source-sha256.txt"
if [[ ${KVSEC_REQUIRE_IDLE:-0} == 1 ]] && [[ $(wc -l <"$run/compute-apps-before.csv") -gt 1 ]]; then
    printf 'GPU already has compute clients\n' >&2
    printf '75\n' >"$run/exit-status.txt"
    exit 75
fi
rc=0
docker run --rm --pull never --network none --gpus device=0 --shm-size 10g \
    --user "$(id -u):$(id -g)" --ulimit core=0 \
    -e HOME=/work -e USER=kvsec -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONHASHSEED=0 \
    -e VLLM_HOST_IP=127.0.0.1 -e VLLM_USE_FLASHINFER_SAMPLER=0 \
    -v "$repo:/repo:ro" -v "$hub:/hub:ro" -v "$run:/work" \
    --entrypoint python3 "$image" /repo/experiments/H100-E0/measure.py "$mode" "$model" /work \
    >"$run/measure.log" 2>&1 || rc=$?
nvidia-smi -i 0 --query-compute-apps=process_name,used_gpu_memory --format=csv >"$run/compute-apps-after.csv"
printf '%s\n' "$rc" >"$run/exit-status.txt"
tail -12 "$run/measure.log"
exit "$rc"
