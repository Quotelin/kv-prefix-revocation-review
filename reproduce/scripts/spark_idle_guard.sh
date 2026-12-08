# Opt-in GPU exclusivity checks shared by Spark timing launchers.
spark_idle_lock() {
    [[ "${KVSEC_REQUIRE_IDLE:-0}" == 1 ]] || return 0
    local lock_directory="$1/experiments/SPARK-E7-DIAGNOSTICS/results/raw"
    mkdir -p "$lock_directory"
    exec {spark_gpu_lock_fd}>"$lock_directory/.diagnostics.lock"
    flock "$spark_gpu_lock_fd"
}

spark_idle_start() {
    [[ "${KVSEC_REQUIRE_IDLE:-0}" == 1 ]] || return 0
    local run=$1
    if [[ $(wc -l <"$run/compute-apps-before.csv") -gt 1 ]]; then
        printf '75\n' >"$run/exit-status.txt"
        printf 'GPU already has compute clients\n' >&2
        return 75
    fi
    nvidia-smi -i 0 --query-compute-apps=timestamp,pid,process_name \
        --format=csv,noheader --loop-ms=500 >"$run/compute-apps-during.csv" &
    spark_client_monitor=$!
    trap 'kill "$spark_client_monitor" 2>/dev/null || true' EXIT
}

spark_unexpected_clients() {
    # NVML can return a PID with no name during teardown. Accept a single
    # such row only directly after a named EngineCore sample for that PID.
    awk -F ', ' '
        /^[[:space:]]*$/ { previous_engine = ""; next }
        NF == 3 && $2 ~ /^[0-9]+$/ && $3 == "VLLM::EngineCore" {
            previous_engine = $2; next
        }
        NF == 3 && $2 ~ /^[0-9]+$/ && $3 == "[No data]" && $2 == previous_engine {
            previous_engine = ""; next
        }
        { print; previous_engine = "" }
    ' "$1"
}

spark_idle_finish() {
    [[ "${KVSEC_REQUIRE_IDLE:-0}" == 1 ]] || return 0
    local run=$1
    if ! kill "$spark_client_monitor" 2>/dev/null; then
        printf 'Compute-client monitor stopped early\n' >&2
        return 75
    fi
    wait "$spark_client_monitor" 2>/dev/null || true
    trap - EXIT
    spark_unexpected_clients "$run/compute-apps-during.csv" >"$run/unexpected-compute-apps.csv" || return 75
    if [[ -s "$run/unexpected-compute-apps.csv" || $(wc -l <"$run/compute-apps-after.csv") -gt 1 ]]; then
        return 75
    fi
}
