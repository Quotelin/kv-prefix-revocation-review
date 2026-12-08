#!/usr/bin/env bash
# Execute counterbalanced E5 publication and retain each fresh process record.
set -euo pipefail

model=${1:?Provide the pinned model snapshot path}
original=/repo/experiments/H100-E5-LIFECYCLE
run=/work
trust=$(mktemp -d /dev/shm/kvsec-spark-e5-life-XXXXXXXX)
# The container removes its private tmpfs at exit.
printf 'round,phase,exit_code\n' >"$run/status.csv"

python3 - "$model" <<'PY'
import hashlib
import json
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

model = Path(sys.argv[1])
root = Path("/work")
config = json.loads((root / "config.json").read_text())
if model.name != config["model_revision"]:
    raise RuntimeError(f"unexpected snapshot revision: {model.name}")
archive = json.loads(
    Path("/repo/experiments/H100-SUPPORT-AUTHENTICATED/results/env.json").read_text()
)
expected = archive["provenance"]["model_files_sha256"]
actual = {}
for name, digest in sorted(expected.items()):
    path = model / name
    with path.open("rb") as source:
        actual[name] = hashlib.file_digest(source, "sha256").hexdigest()
    if actual[name] != digest:
        raise RuntimeError(f"model fingerprint differs for {name}")
(root / "model-files-sha256.json").write_text(json.dumps(actual, indent=2) + "\n")

packages = {}
for name in (
    "vllm", "torch", "transformers", "cryptography", "flashinfer-python",
    "flashinfer-cubin", "quack-kernels", "nvidia-cutlass-dsl",
):
    try:
        packages[name] = version(name)
    except PackageNotFoundError:
        packages[name] = None
(root / "packages.json").write_text(json.dumps(packages, indent=2) + "\n")
PY

monitor=
stop_monitor() {
    if [[ -n "$monitor" ]]; then
        kill "$monitor" 2>/dev/null || true
        wait "$monitor" 2>/dev/null || true
        monitor=
    fi
}
trap stop_monitor EXIT

measure() {
    local phase=$1 directory=$2 round=$3 status=0
    printf '%s,%s\n' "$phase" "$(date -u +%FT%TZ)" >>"$directory/phase-order.csv"
    if [[ $phase == stock || $phase == protected ]]; then
        nvidia-smi --id=0 --query-gpu=timestamp,power.draw,utilization.gpu,memory.used \
            --format=csv,noheader,nounits --loop-ms=100 >"$directory/$phase-board.csv" \
            2>"$directory/$phase-board.log" &
        monitor=$!
    fi
    timeout --kill-after=10s 600s python3 "$original/measure.py" \
        "$phase" "$model" "$directory" "$trust/round-$round" >"$directory/$phase.log" 2>&1 || status=$?
    stop_monitor
    printf '%s,%s,%s\n' "$round" "$phase" "$status" >>"$run/status.csv"
    if (( status != 0 )); then
        tail -40 "$directory/$phase.log" >&2
    fi
    return "$status"
}

for round in 1 2; do
    directory="$run/round-$round"
    mkdir "$directory"
    mkdir -m 700 "$trust/round-$round"
    measure initialize "$directory" "$round"
    if [[ $round == 1 ]]; then
        measure stock "$directory" "$round"
        measure protected "$directory" "$round"
    else
        measure protected "$directory" "$round"
        measure stock "$directory" "$round"
    fi
    measure revoke "$directory" "$round"
    printf 'Completed lifecycle round %s\n' "$round"
done

status=0
python3 /repo/experiments/SPARK-E5-SUPPLEMENT/summarize.py "$run" || status=$?
printf '0,verification,%s\n' "$status" >>"$run/status.csv"
exit "$status"
