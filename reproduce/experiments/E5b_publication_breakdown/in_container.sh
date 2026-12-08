#!/usr/bin/env bash
set -euo pipefail
umask 077
model=$1
experiment=/repo/experiments/E5b_publication_breakdown
trust=$(mktemp -d /dev/shm/kvsec-e5b-XXXXXXXX)
printf 'round,route,exit_code,started_utc,finished_utc\n' >/work/status.csv
python3 - "$model" <<'PY'
import hashlib
import json
import resource
import sys
from importlib.metadata import version
from pathlib import Path

model = Path(sys.argv[1])
root = Path("/work")
design = json.loads((root / "config.json").read_text())
e5 = json.loads(Path("/repo/experiments/H100-E5/config.json").read_text())
old = json.loads(Path("/repo/experiments/H100-SUPPORT-AUTHENTICATED/results/env.json").read_text())
if (model.name != design["model_revision"] or e5["model_revision"] != model.name
        or e5["models"]["qwen"]["prompt_tokens"] != design["prompt_tokens"]
        or e5["prompt_seeds"] != design["measured_seeds"] or e5["warmup_seed"] != design["warmup_seed"]):
    raise RuntimeError("the E5 fixture differs from the preregistered E5b design")
digests = {}
for name, expected in sorted(old["provenance"]["model_files_sha256"].items()):
    with (model / name).open("rb") as stream:
        digests[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    if digests[name] != expected:
        raise RuntimeError(f"pinned model digest differs: {name}")
limits = resource.getrlimit(resource.RLIMIT_CORE)
packages = {name: version(name) for name in ("vllm", "torch", "transformers", "cryptography")}
if limits != (0, 0) or packages["vllm"] != design["vllm"]:
    raise RuntimeError("unexpected container limit or vLLM version")
env_path = root / "env.json"
env = json.loads(env_path.read_text())
env["model_files_sha256"] = digests
env["model_revision"] = model.name
env["package_versions"] = packages
env["core_dump"]["container_observed_rlimit_core"] = limits
env["core_dump"]["container_core_pattern"] = Path("/proc/sys/kernel/core_pattern").read_text().strip()
env_path.write_text(json.dumps(env, indent=2) + "\n")
PY

phase() {
    local round=$1 route=$2 directory=$3 authority=$4 start status=0
    test ! -e /repo/STOP
    start=$(date -u +%FT%TZ)
    timeout --kill-after=10s 600s python3 "$experiment/measure.py" "$route" "$model" "$directory" "$authority" \
        >"$directory/$route.log" 2>&1 || status=$?
    printf '%s,%s,%s,%s,%s\n' "$round" "$route" "$status" "$start" "$(date -u +%FT%TZ)" >>/work/status.csv
    if (( status )); then
        tail -35 "$directory/$route.log" >&2
    fi
    return "$status"
}

mapfile -t plan < <(python3 -c 'import json; print(*(" ".join(r) for r in json.load(open("/work/config.json"))["route_orders"]), sep="\n")')
[[ ${#plan[@]} == 6 ]]
for index in "${!plan[@]}"; do
    round=$((index + 1))
    directory="/work/round-$round"
    authority="$trust/round-$round"
    mkdir -m 700 "$directory" "$authority"
    phase "$round" initialize "$directory" "$authority"
    read -r -a routes <<<"${plan[index]}"
    for route in "${routes[@]}"; do
        phase "$round" "$route" "$directory" "$authority"
    done
    printf 'Completed publication round %s\n' "$round"
done
