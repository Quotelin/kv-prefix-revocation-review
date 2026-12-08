#!/usr/bin/env bash
# Run the matched E5b publication experiment on GB10.
set -euo pipefail
umask 077
experiment=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$experiment/../.." && pwd)
hub=$(realpath "${KVSEC_HF_HUB:-"$HOME/.cache/huggingface/hub"}")
image=vllm/vllm-openai@sha256:e51157695347d2cee1b13f1ac05369df6216af5d2991b6ad5a2e700861cba4b1
revision=b968826d9c46dd6066d109eabc6255188de91218
snapshot="models--Qwen--Qwen3-8B/snapshots/$revision"
export KVSEC_REQUIRE_IDLE=1
source "$repo/scripts/spark_idle_guard.sh"
spark_idle_lock "$repo"
test ! -e "$repo/STOP"
test -s "$hub/$snapshot/model.safetensors.index.json"
[[ $(docker image inspect --format '{{.Architecture}}' "$image") == arm64 ]]
mkdir -p "$experiment/results/raw"
run=$(mktemp -d "$experiment/results/raw/publication-XXXXXXXX")
printf '%s\n' "$run"
cp "$experiment/config.json" "$run/config.json"
python3 "$experiment/record_environment.py" "$run/env.json"
nvidia-smi --id=0 --query-gpu=name,driver_version,compute_cap --format=csv >"$run/gpu.csv"
nvidia-smi --query-compute-apps=process_name,used_gpu_memory --format=csv >"$run/compute-apps-before.csv"
spark_idle_start "$run"
printf '%s\n' "$image" >"$run/image.txt"
cat "$repo/SOURCE_COMMIT" >"$run/base-commit.txt"
(cd "$repo" && sha256sum experiments/E5b_publication_breakdown/{config.json,run.sh,in_container.sh,measure.py,publication_tiers.py,record_environment.py} \
   experiments/H100-E5/{config.json,measure.py} experiments/H100-E5-LIFECYCLE/lifecycle_tiers.py \
   src/kvsec/{session_storage.py,session_crypto.py,slot_transfer.py,vllm_managed.py} scripts/spark_idle_guard.sh) >"$run/source-sha256.txt"
status=0
docker run --rm --pull never --network none --gpus device=0 \
    --shm-size 10g --ulimit core=0 --user "$(id -u):$(id -g)" \
    -e HOME=/work -e USER=kvsec -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONHASHSEED=0 \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_HOST_IP=127.0.0.1 -e VLLM_USE_FLASHINFER_SAMPLER=0 \
    -e PYTHONPATH=/repo/src:/repo/experiments/E5b_publication_breakdown:/repo/experiments/H100-E5-LIFECYCLE \
    --mount "type=bind,source=$repo,target=/repo,readonly" \
    --mount "type=bind,source=$run,target=/work" \
    --mount "type=bind,source=$hub,target=/hub,readonly" \
    --entrypoint bash "$image" /repo/experiments/E5b_publication_breakdown/in_container.sh "/hub/$snapshot" \
    >"$run/runner.log" 2>&1 || status=$?
nvidia-smi --query-compute-apps=process_name,used_gpu_memory --format=csv >"$run/compute-apps-after.csv"
spark_idle_finish "$run" || status=$?
printf '%s\n' "$status" >"$run/exit-status.txt"
tail -45 "$run/runner.log"
exit "$status"
