#!/usr/bin/env bash
# Run one serialized Spark E7 scale campaign in the pinned ARM64 image.
set -euo pipefail
umask 077
ulimit -c 0

experiment=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$experiment/../.." && pwd)
hub=${KVSEC_HF_HUB:-"$HOME/.cache/huggingface/hub"}
image=vllm/vllm-openai@sha256:e51157695347d2cee1b13f1ac05369df6216af5d2991b6ad5a2e700861cba4b1
test ! -e "$repo/STOP"
test -d "$hub/models--Qwen--Qwen3-8B"
docker image inspect "$image" >/dev/null
source "$repo/scripts/spark_idle_guard.sh"
spark_idle_lock "$repo"
mkdir -p "$experiment/results/raw"
exec {matrix_lock}>"$experiment/results/raw/.matrix.lock"
flock "$matrix_lock"
test ! -e "$repo/STOP"
run=$(mktemp -d "$experiment/results/raw/matrix-XXXXXXXX")
printf '%s\n' "$run"
nvidia-smi --id=0 --query-gpu=index,name,uuid,driver_version,compute_cap,memory.total \
    --format=csv >"$run/gpu.csv"
nvidia-smi --query-compute-apps=process_name,used_gpu_memory \
    --format=csv >"$run/compute-apps-before.csv"
spark_idle_start "$run"
findmnt -T "$run" -n -o SOURCE,FSTYPE >"$run/filesystem.txt"
free -b >"$run/memory-before.txt"
cat "$repo/SOURCE_COMMIT" >"$run/base-commit.txt"
printf '%s\n' "$image" >"$run/image.txt"
printf '%s\n' "${VLLM_BATCH_INVARIANT:-0}" >"$run/batch-invariant.txt"
printf '%s\n' "${KVSEC_ROW_RESIDUAL_NORM:-0}" >"$run/rowwise-residual-norm.txt"
(
    cd "$repo"
    sha256sum experiments/SPARK-E7-SCALE/{run.sh,campaign.py} \
        experiments/SPARK-E7-DIAGNOSTICS/kv_probe_worker.py \
        experiments/H100-E7-SCALE/{config.json,measure.py,scale_tier.py,summarize.py} \
        src/kvsec/{e7_campaign_authority.py,scoped_store.py,vllm_e7_campaign.py,vllm_scoped_store.py}
) >"$run/source-sha256.txt"

status=0
docker run --rm --pull never --network none --gpus device=0 \
    --shm-size 10g --ulimit core=0 --user "$(id -u):$(id -g)" \
    -e HOME=/work -e USER=kvsec -e PYTHONDONTWRITEBYTECODE=1 \
    -e PYTHONPATH=/repo/src:/repo/experiments/H100-E7-SCALE:/repo/experiments/SPARK-E7-DIAGNOSTICS \
    -e PYTHONHASHSEED=0 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    -e VLLM_HOST_IP=127.0.0.1 -e VLLM_USE_FLASHINFER_SAMPLER=0 \
    -e VLLM_BATCH_INVARIANT -e KVSEC_ROW_RESIDUAL_NORM \
    --mount "type=bind,source=$repo,target=/repo,readonly" \
    --mount "type=bind,source=$run,target=/work" \
    --mount "type=bind,source=$hub,target=/hub,readonly" \
    --entrypoint python3 "$image" /repo/experiments/SPARK-E7-SCALE/campaign.py "$@" || status=$?
nvidia-smi --query-compute-apps=process_name,used_gpu_memory --format=csv >"$run/compute-apps-after.csv"
spark_idle_finish "$run" || status=$?
printf '%s\n' "$status" >"$run/exit-status.txt"
exit "$status"
