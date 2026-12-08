#!/usr/bin/env bash
set -euo pipefail
umask 077

model=$1
experiment=/repo/experiments/SPARK-ENGINE-REJECTION
cell=/work/cell
mkdir "$cell"
trust=$(mktemp -d /dev/shm/kvsec-engine-rejection-XXXXXXXX)
printf 'phase,exit_code,started_utc,finished_utc\n' >/work/status.csv

python3 - "$model" <<'PY'
import hashlib
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

model = Path(sys.argv[1])
record = json.loads(Path("/repo/experiments/H100-SUPPORT-AUTHENTICATED/results/env.json").read_text())
digests = {}
for name, expected in sorted(record["provenance"]["model_files_sha256"].items()):
    with (model / name).open("rb") as stream:
        observed = hashlib.file_digest(stream, "sha256").hexdigest()
    if observed != expected:
        raise ValueError(f"pinned model digest differs: {name}")
    digests[name] = observed
env = {
    "model_revision": model.name,
    "model_files_sha256": digests,
    "versions": {name: version(name) for name in ("vllm", "torch", "transformers", "cryptography")},
    "batch_invariant": os.environ["VLLM_BATCH_INVARIANT"],
    "row_wise_residual_normalization": os.environ["KVSEC_ROW_RESIDUAL_NORM"],
}
Path("/work/env.json").write_text(json.dumps(env, indent=2) + "\n")
PY

phase_run() {
    local phase=$1 started status=0
    if [[ -e /repo/STOP ]]; then
        exit 130
    fi
    started=$(date -u +%FT%TZ)
    timeout --kill-after=10s 600s python3 "$experiment/measure.py" "$phase" "$cell" "$model" "$trust" \
        >"/work/$phase.log" 2>&1 || status=$?
    printf '%s,%s,%s,%s\n' "$phase" "$status" "$started" "$(date -u +%FT%TZ)" >>/work/status.csv
    if (( status )); then
        tail -35 "/work/$phase.log" >&2
    fi
    return "$status"
}

snapshot_fingerprint() {
    python3 - "$cell/cache" <<'PY'
import hashlib
import sys
from pathlib import Path

cache = Path(sys.argv[1])
objects = sorted(cache.glob("*.slot"))
if not objects:
    raise ValueError("the authorized writer produced no checkpoint objects")
checksum = hashlib.sha256()
for path in objects:
    with path.open("rb") as stream:
        checksum.update(path.name.encode())
        checksum.update(hashlib.file_digest(stream, "sha256").digest())
print(checksum.hexdigest())
PY
}

phase_run prepare
phase_run writer
snapshot_fingerprint >/work/checkpoint-before.sha256
failed=0
for phase in control deny-lookup deny-read; do
    phase_run "$phase" || failed=1
done
phase_run revoke
phase_run revoked || failed=1
snapshot_fingerprint >/work/checkpoint-after.sha256
cmp /work/checkpoint-before.sha256 /work/checkpoint-after.sha256 || failed=1
exit "$failed"
