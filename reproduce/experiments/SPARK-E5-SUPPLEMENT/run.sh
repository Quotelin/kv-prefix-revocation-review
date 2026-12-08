#!/usr/bin/env bash
# Run the paired E5 publication and revocation protocol on the pinned Spark engine.
set -euo pipefail

experiment=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$experiment/../.." && pwd)
hub=$(realpath "${KVSEC_HF_HUB:-"$HOME/.cache/huggingface/hub"}")
image=vllm/vllm-openai@sha256:e51157695347d2cee1b13f1ac05369df6216af5d2991b6ad5a2e700861cba4b1
revision=b968826d9c46dd6066d109eabc6255188de91218
snapshot="models--Qwen--Qwen3-8B/snapshots/$revision"
test -s "$hub/$snapshot/model.safetensors.index.json"
[[ $(docker image inspect --format '{{.Architecture}}' "$image") == arm64 ]]
gpu=$(nvidia-smi --id=0 --query-gpu=name,driver_version,compute_cap --format=csv,noheader)
[[ $gpu == *GB10* ]]

mkdir -p "$experiment/results/raw"
run=$(mktemp -d "$experiment/results/raw/qwen-lifecycle-XXXXXXXX")
printf '%s\n' "$run"
basename "$run" >"$run/run-id.txt"
printf '%s\n' "$gpu" >"$run/gpu.csv"
printf '%s\n' "$image" >"$run/image.txt"
nvidia-smi --query-compute-apps=process_name,used_gpu_memory --format=csv >"$run/compute-apps-before.csv"
findmnt -T "$run" -n -o SOURCE,FSTYPE >"$run/filesystem.txt"
cat "$repo/SOURCE_COMMIT" >"$run/base-commit.txt"
cp "$repo/experiments/H100-E5/config.json" "$run/config.json"

if docker run --rm --pull never --network none --gpus device=0 --shm-size 10g \
    --ulimit core=0 --user "$(id -u):$(id -g)" \
    -e HOME=/work -e USER=kvsec -e PYTHONDONTWRITEBYTECODE=1 \
    -e PYTHONPATH=/repo/src:/repo/experiments/H100-E5:/repo/experiments/H100-DEFENSE:/repo/experiments/H100-E5-LIFECYCLE \
    -e PYTHONHASHSEED=0 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    -e VLLM_HOST_IP=127.0.0.1 -e VLLM_USE_FLASHINFER_SAMPLER=0 \
    --mount "type=bind,source=$repo,target=/repo,readonly" \
    --mount "type=bind,source=$run,target=/work" \
    --mount "type=bind,source=$hub,target=/hub,readonly" \
    --entrypoint bash "$image" /repo/experiments/SPARK-E5-SUPPLEMENT/in_container.sh "/hub/$snapshot" \
    >"$run/runner.log" 2>&1; then
    status=0
else
    status=$?
fi
printf '%s\n' "$status" >"$run/exit-status.txt"
nvidia-smi --query-compute-apps=process_name,used_gpu_memory --format=csv >"$run/compute-apps-after.csv"
tail -40 "$run/runner.log"
exit "$status"
