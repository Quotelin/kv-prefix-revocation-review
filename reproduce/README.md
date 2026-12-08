# DGX Spark reproduction kit

For the 16-page paper *Revocation and Authorized KV Prefix Sharing on
Unified-Memory Desktops*. This kit contains the Spark experiment programs,
synthetic work orders, pinned configuration and model fingerprints.

## Prepare Spark

Use an ARM64 DGX Spark with Docker and the NVIDIA container runtime. The
recorded Spark engine used driver 580.178.04 and the image below. Install
Python 3.11 or newer. Unpack this kit on a writable local SSD; the original
filesystem runs used ext4. Large scale cells check available memory and
scratch space before loading the model. The largest cells can require
more than 300 GiB of free space.

```sh
docker pull --platform linux/arm64 \
  vllm/vllm-openai@sha256:e51157695347d2cee1b13f1ac05369df6216af5d2991b6ad5a2e700861cba4b1
python3 -m venv .venv
. .venv/bin/activate
python -m pip install huggingface_hub cryptography pytest
export KVSEC_HF_HUB="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"
export HF_HUB_CACHE="$KVSEC_HF_HUB"
hf download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218
python reproduce.py check
```

The preflight reads the GPU state and checks the local image and model
hashes without starting inference. The engine launchers run offline.
Use an idle Spark and run one campaign at a time.

## Reproduce

```sh
python reproduce.py engine
python reproduce.py revocation
python reproduce.py sharing
python reproduce.py restore
python reproduce.py publication
python reproduce.py host-tier
python reproduce.py memory
python reproduce.py lifecycle
python reproduce.py ablation
python reproduce.py scale --cell 4:2048:1
```

| Command | Evidence produced |
| --- | --- |
| `engine` | Authorized checkpoint control, controlled engine denials and authority retirement. |
| `revocation` | Three-tenant isolation and continued authorized reuse after private revocation. |
| `sharing` | Paired storage, prefix hits and TTFT at fixed ticket count. |
| `restore` | Matched native, protected and recomputation TTFT, per-request agreement and a process-pair bootstrap interval. |
| `publication` | Native, synchronized native and protected publication, stage timings and paired intervals. |
| `host-tier` | Fixed total prompt with varied logical host-tier reuse, including the 16- and 128-token points. |
| `memory` | Logical host and GPU memory controls with separate cold conditions. |
| `lifecycle` | Separate retirement and snapshot cleanup measurements. |
| `ablation` | CPU benchmark of the fixed-layout AES-GCM increment on publication and warm restore. |
| `scale` | D0–D3 validation and paired reader TTFT in qualified cells. |

Run `python reproduce.py scale` for all 27 combined-profile cells. Use
`python reproduce.py scale --original` to rerun the grid with the two
numerical flags disabled. The kit starts those jobs on an idle GPU, whereas
background conditions also differed in the paper's original campaign.
Run `python reproduce.py all` to execute the commands serially with the
combined-profile grid. Heavy campaigns start only after an explicit command.

The application-verifier tests can run without an engine:

```sh
PYTHONPATH=src python -m pytest -q tests
```

Each invocation creates a fresh directory under `runs/`. Host launchers
also write records under their `experiments/*/results/raw/` directory.
Keep both directories for traceability. The exact-token and source checks
run anew. Latency and bootstrap estimates are measurements of the rerun.
For scale, `coverage.csv` includes unqualified cells and the cost tables
use only qualified cells.

The kit provides fresh reruns of the main comparisons. The support-ticket and targeted KV/logit checks are included as archived results in the reviewer bundle. Its root README describes offline figure regeneration. Some shared
source modules have historical directory names because the Spark launchers
resolve them by path. The restore reducer checks the new cohort internally
and the tenant reducer writes fresh CSV tables to the invocation directory.
The package contains no archived observations, model weights, KV snapshots,
LaTeX, or Git history. Project code is licensed under Apache-2.0.
