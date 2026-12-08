#!/usr/bin/env bash
# Run the authorized D3 support fixture or one E7 scale cell on GB10.
set -euo pipefail
experiment=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$experiment/../.." && pwd)
hub=$(realpath "${KVSEC_HF_HUB:-"$HOME/.cache/huggingface/hub"}")
image=vllm/vllm-openai@sha256:e51157695347d2cee1b13f1ac05369df6216af5d2991b6ad5a2e700861cba4b1
mode=${1:?Use support FIXTURE or scale SESSIONS PREFIX SEED}
shift
mounts=()
case "$mode" in
    support)
        [[ $# == 1 ]]
        fixture=$(realpath "$1")
        mounts=(--mount "type=bind,source=$fixture,target=/fixture.json,readonly")
        shift
        label=support
        ;;
    scale)
        [[ $# == 3 && $1 =~ ^(4|16|64)$ && $2 =~ ^(2048|8192|32768)$ && $3 =~ ^[123]$ ]]
        label="scale-$1-$2-$3"
        ;;
    *) printf 'Use support FIXTURE or scale SESSIONS PREFIX SEED\n' >&2; exit 2 ;;
esac
source "$repo/scripts/spark_idle_guard.sh"
spark_idle_lock "$repo"
test ! -e "$repo/STOP"
mkdir -p "$experiment/results/raw"
run=$(mktemp -d "$experiment/results/raw/$label-XXXXXXXX")
printf '%s\n' "$run"
nvidia-smi --id=0 --query-gpu=name,driver_version,compute_cap --format=csv >"$run/gpu.csv"
nvidia-smi --query-compute-apps=process_name,used_gpu_memory --format=csv >"$run/compute-apps-before.csv"
spark_idle_start "$run"
findmnt -T "$run" -n -o SOURCE,FSTYPE >"$run/filesystem.txt"
cat "$repo/SOURCE_COMMIT" >"$run/base-commit.txt"
printf '%s\n' "$image" >"$run/image.txt"
printf '%s\n' "${VLLM_BATCH_INVARIANT:-0}" >"$run/batch-invariant.txt"
printf '%s\n' "${KVSEC_ROW_RESIDUAL_NORM:-0}" >"$run/rowwise-residual-norm.txt"
(cd "$experiment" && sha256sum run.sh in_container.sh) >"$run/launcher-sha256.txt"

if docker run --rm --pull never --network none --gpus device=0 --shm-size 10g \
    --ulimit core=0 --user "$(id -u):$(id -g)" \
    -e HOME=/work -e USER=kvsec -e PYTHONDONTWRITEBYTECODE=1 \
    -e PYTHONPATH=/repo/src:/repo/experiments/H100-E7-D3-SCALE:/repo/experiments/SPARK-E7-DIAGNOSTICS \
    -e PYTHONHASHSEED=0 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    -e KVSEC_D3_PHASE_TIMEOUT_S -e VLLM_BATCH_INVARIANT -e KVSEC_ROW_RESIDUAL_NORM \
    -e VLLM_HOST_IP=127.0.0.1 -e VLLM_USE_FLASHINFER_SAMPLER=0 \
    --mount "type=bind,source=$repo,target=/repo,readonly" \
    --mount "type=bind,source=$run,target=/work" \
    --mount "type=bind,source=$hub,target=/hub,readonly" "${mounts[@]}" \
    --entrypoint bash "$image" /repo/experiments/SPARK-D3/in_container.sh "$mode" "$@" \
    >"$run/runner.log" 2>&1; then
    status=0
else
    status=$?
fi
nvidia-smi --query-compute-apps=process_name,used_gpu_memory --format=csv >"$run/compute-apps-after.csv"
spark_idle_finish "$run" || status=$?
printf '%s\n' "$status" >"$run/exit-status.txt"
tail -35 "$run/runner.log"
exit "$status"
