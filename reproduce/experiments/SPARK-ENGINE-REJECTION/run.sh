#!/usr/bin/env bash
# Run one serialized defensive connector check in the pinned Spark image.
set -euo pipefail
umask 077
ulimit -c 0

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
run=$(mktemp -d "$experiment/results/raw/rejection-XXXXXXXX")
printf '%s\n' "$run"
nvidia-smi --id=0 --query-gpu=name,driver_version,compute_cap --format=csv >"$run/gpu.csv"
nvidia-smi --query-compute-apps=process_name,used_gpu_memory \
    --format=csv >"$run/compute-apps-before.csv"
spark_idle_start "$run"
printf '%s\n' "$image" >"$run/image.txt"
cat "$repo/SOURCE_COMMIT" >"$run/base-commit.txt"
(
    cd "$repo"
    sha256sum experiments/SPARK-ENGINE-REJECTION/{run.sh,in_container.sh,measure.py,rejection_tier.py} \
        experiments/H100-E7-SCALE/{config.json,measure.py,scale_tier.py} \
        experiments/SPARK-E7-DIAGNOSTICS/kv_probe_worker.py scripts/spark_idle_guard.sh \
        src/kvsec/{vllm_scoped_store.py,vllm_e7_campaign.py,scoped_store.py,e7_campaign_authority.py}
) >"$run/source-sha256.txt"

status=0
docker run --rm --pull never --network none --gpus device=0 \
    --shm-size 10g --ulimit core=0 --user "$(id -u):$(id -g)" \
    -e HOME=/work -e USER=kvsec -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONHASHSEED=0 \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_HOST_IP=127.0.0.1 \
    -e VLLM_USE_FLASHINFER_SAMPLER=0 \
    -e VLLM_BATCH_INVARIANT=1 -e KVSEC_ROW_RESIDUAL_NORM=1 \
    -e PYTHONPATH=/repo/src:/repo/experiments/SPARK-ENGINE-REJECTION:/repo/experiments/H100-E7-SCALE:/repo/experiments/SPARK-E7-DIAGNOSTICS \
    --mount "type=bind,source=$repo,target=/repo,readonly" \
    --mount "type=bind,source=$run,target=/work" \
    --mount "type=bind,source=$hub,target=/hub,readonly" \
    --entrypoint bash "$image" /repo/experiments/SPARK-ENGINE-REJECTION/in_container.sh "/hub/$snapshot" \
    >"$run/runner.log" 2>&1 || status=$?
nvidia-smi --query-compute-apps=process_name,used_gpu_memory \
    --format=csv >"$run/compute-apps-after.csv"
spark_idle_finish "$run" || status=$?
printf '%s\n' "$status" >"$run/exit-status.txt"
tail -45 "$run/runner.log"
exit "$status"
