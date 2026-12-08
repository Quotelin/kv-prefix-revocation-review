#!/usr/bin/env bash
# Execute validated E5 phase order and retain each fresh process record.
set -euo pipefail

model=${1:?Provide the pinned model snapshot path}
original=/repo/experiments/H100-E5
repeat=/repo/experiments/H100-E5-REPEAT
run=/work
trust=$(mktemp -d /dev/shm/kvsec-spark-e5-XXXXXXXX)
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

measure() {
    local phase=$1 directory=$2 round=$3 status
    if [[ -e /repo/STOP ]]; then
        return 130
    fi
    printf '%s,%s\n' "$phase" "$(date -u +%FT%TZ)" >>"$directory/phase-order.csv"
    if timeout --kill-after=10s 600s python3 "$original/measure.py" \
        "$phase" qwen "$model" "$directory" "$trust" >"$directory/$phase.log" 2>&1; then
        printf '%s,%s,0\n' "$round" "$phase" >>"$run/status.csv"
    else
        status=$?
        printf '%s,%s,%s\n' "$round" "$phase" "$status" >>"$run/status.csv"
        tail -40 "$directory/$phase.log" >&2
        return "$status"
    fi
}

measure initialize "$run" 0
measure managed-populate "$run" 0
measure stock-populate "$run" 0
order=$(python3 - "$run/repeat-config.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as source:
    order = json.load(source)["first_restore_by_round"]
base = ["stock", "managed", "managed", "stock"]
if order not in (base, base + ["managed", "stock", "stock", "managed"]):
    raise RuntimeError(f"unexpected paired order: {order}")
print(*order, sep="\n")
PY
)
mapfile -t order <<<"$order"

for index in "${!order[@]}"; do
    round=$((index + 1))
    destination="$run/round-$round"
    mkdir "$destination"
    for artifact in stock managed stock-populate.json managed-populate.json config.json packages.json gpu.csv filesystem.txt; do
        ln -s "../$artifact" "$destination/$artifact"
    done
    first=${order[index]}
    if [[ $first == stock ]]; then
        last=managed
    else
        last=stock
    fi
    measure "$first-restore" "$destination" "$round"
    measure recompute "$destination" "$round"
    measure "$last-restore" "$destination" "$round"
    if python3 "$original/summarize.py" "$destination" >"$destination/verification.log" 2>&1; then
        printf '%s,verification,0\n' "$round" >>"$run/status.csv"
    else
        status=$?
        printf '%s,verification,%s\n' "$round" "$status" >>"$run/status.csv"
        cat "$destination/verification.log" >&2
        exit "$status"
    fi
    printf 'Completed round %d\n' "$round"
done

python3 "$repeat/summarize.py" "$run"
# The I/O probe is secondary evidence; its failure must remain distinct.
if python3 "$repeat/io_probe.py" "$run" "$trust" >"$run/io-probe.log" 2>&1; then
    printf '0,io-probe,0\n' >>"$run/status.csv"
else
    status=$?
    printf '0,io-probe,%s\n' "$status" >>"$run/status.csv"
    tail -40 "$run/io-probe.log" >&2
fi
