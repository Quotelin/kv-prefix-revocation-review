"""Collect matched filesystem restore and first streamed token measurements."""

import argparse
import asyncio
import json
import os
from hashlib import sha256
from pathlib import Path
from random import Random
from time import perf_counter_ns

from kvsec.session_crypto import write_private_file

CONFIG = json.loads((Path(__file__).resolve().parent / "config.json").read_text())
PHASES = ("stock-populate", "managed-populate", "recompute", "managed-restore", "stock-restore")


def seeds():
    return [CONFIG["warmup_seed"], *CONFIG["prompt_seeds"]]


def scope(seed):
    return f"e5-{seed}"


def setup(model_type, run, trust):
    for seed in seeds():
        state = trust / scope(seed)
        state.mkdir(mode=0o700)
        if model_type == "toy" and seed == CONFIG["warmup_seed"]:
            from managed_engine import initialize

            initialize(run, state)
        else:
            write_private_file(state / "authority", os.urandom(32))
            write_private_file(state / "master", os.urandom(32))


def model_layout(model_type, model):
    source = (model / "config.json").read_bytes()
    config = json.loads(source)
    if config.get("sliding_window") or config.get("use_sliding_window"):
        raise RuntimeError("this fixture requires homogeneous full-attention blocks")
    head_dim = config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]
    block_bytes = (
        2 * config["num_hidden_layers"] * config["num_key_value_heads"]
        * head_dim * 2 * CONFIG["block_tokens"]
    )
    revision = CONFIG["model_revision"] if model_type == "qwen" else "local-seed-17"
    return {
        "declared_revision": revision, "config_sha256": sha256(source).hexdigest(),
        "block_bytes": block_bytes, "vocab_size": config["vocab_size"],
    }


async def measure(phase, model_type, model, run, trust):
    import vllm
    from vllm import SamplingParams
    from vllm.config import KVTransferConfig
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.kv_offload.base import get_offload_group_idx

    from kvsec.vllm_managed import admission_fields, read_checkpoint

    if vllm.__version__ != CONFIG["vllm"]:
        raise RuntimeError(f"unexpected vLLM version {vllm.__version__}")
    settings = CONFIG["models"][model_type]
    length = settings["prompt_tokens"]
    expected, remainder = divmod(length, CONFIG["block_tokens"])
    if remainder or settings["generation_tokens"] >= CONFIG["block_tokens"]:
        raise RuntimeError("checkpoint fixture requires exact prompt blocks and sub-block decode")
    layout = model_layout(model_type, model)
    managed = phase.startswith("managed")
    populating = phase.endswith("populate")
    cache_name = "empty" if phase == "recompute" else ("managed" if managed else "stock")
    cache = run / cache_name
    if (populating or phase == "recompute") and cache.exists():
        raise RuntimeError(f"{phase} needs a fresh cache path")
    if phase.endswith("restore") and not cache.is_dir():
        raise RuntimeError(f"{phase} needs populated filesystem data")

    extra = {"cpu_bytes_to_use": settings["cpu_tier_bytes"]}
    observed_path = run / f"{phase}-promotions.json"
    if managed:
        identity = ":".join((
            model_type, layout["declared_revision"], layout["config_sha256"], "BF16", "TP1",
        ))
        for seed in seeds():
            (trust / scope(seed) / "promoted-blocks").unlink(missing_ok=True)
        extra.update(
            spec_name="ManagedCheckpointSpec", spec_module_path="kvsec.vllm_managed",
            secondary_tiers=[
                {
                    "type": "kvsec-managed-fixture", "cache_root": str(cache),
                    "trust_root": str(trust / scope(seed)), "model_identity": identity,
                    "session_id": scope(seed), "phase": "checkpoint" if populating else "resume",
                    "expected_blocks": expected,
                }
                for seed in seeds()
            ],
        )
    else:
        extra.update(
            spec_name="ObservedStockSpec", spec_module_path="observed_stock",
            secondary_tiers=[{
                "type": "kvsec-observed-fs", "root_dir": str(cache),
                "n_read_threads": 4, "n_write_threads": 4,
                "observation_path": str(observed_path),
            }],
        )
    kwargs = AsyncEngineArgs(
        model=str(model), dtype=CONFIG["dtype"], skip_tokenizer_init=True,
        attention_backend="FLASH_ATTN", enable_flashinfer_autotune=False, enforce_eager=True,
        max_model_len=settings["max_model_len"], max_num_batched_tokens=settings["max_model_len"],
        max_num_seqs=1, gpu_memory_utilization=settings["gpu_memory_utilization"],
        num_gpu_blocks_override=settings["gpu_blocks"], block_size=CONFIG["block_tokens"],
        enable_prefix_caching=True, disable_log_stats=False,
        kv_transfer_config=KVTransferConfig(
            kv_connector="OffloadingConnector", kv_role="kv_both", kv_connector_extra_config=extra,
        ),
    )
    engine = AsyncLLM.from_engine_args(kwargs)

    async def request(seed, *, drain=False):
        label = scope(seed)
        rng = Random(f"{length}/{seed}")
        prompt = [rng.randrange(100, min(10000, layout["vocab_size"])) for _ in range(8 if drain else length)]
        fields = {"kvsec_observation": label}
        if drain:
            namespace = f"drain-{seed}"
        else:
            admission, namespace = admission_fields(trust / label, label)
            if managed:
                fields["kvsec_admission"] = admission
        sampling = SamplingParams(
            temperature=0, max_tokens=1 if drain else settings["generation_tokens"],
            ignore_eos=True, detokenize=False, output_kind=RequestOutputKind.DELTA,
            extra_args={"kv_transfer_params": fields},
        )
        start = perf_counter_ns()
        first = None
        cached = None
        generated = []
        async for response in engine.generate(
            {"prompt_token_ids": prompt, "cache_salt": namespace}, sampling, request_id=f"{phase}-{label}",
        ):
            if response.num_cached_tokens is not None:
                cached = response.num_cached_tokens
            for output in response.outputs:
                if output.token_ids and first is None:
                    first = perf_counter_ns()
                generated.extend(output.token_ids)
        if first is None or cached is None:
            raise RuntimeError("request ended before producing complete timing and cache evidence")
        return {
            "seed": seed, "warmup": seed == CONFIG["warmup_seed"], "ttft_ms": (first - start) / 1e6,
            "cached_tokens": cached, "generated_token_ids": generated,
        }

    inventory = {}
    observations = []
    try:
        for seed in seeds():
            observations.append(await request(seed))
        if populating:
            for attempt in range(20):
                if managed:
                    complete = all((trust / scope(seed) / "checkpoint.json").exists() for seed in seeds())
                else:
                    complete = len(list(cache.rglob("*.bin"))) == len(seeds()) * expected
                if complete:
                    break
                await request(10001 + attempt, drain=True)
                await asyncio.sleep(0.15)
            else:
                raise RuntimeError("filesystem checkpoint inventory did not complete")
        if managed:
            for item in observations:
                state = trust / scope(item["seed"])
                reference, keys = read_checkpoint(state)
                if len(keys) != expected or {get_offload_group_idx(key) for key in keys} != {0}:
                    raise RuntimeError("managed fixture does not match the expected single-group layout")
                marker = state / "promoted-blocks"
                item["promoted_blocks"] = int(marker.read_text()) if marker.exists() else 0
                item["failed_blocks"] = 0
                (sealed,) = cache.glob(f"*-{reference.snapshot_id.hex}.kvs")
                inventory[scope(item["seed"])] = sealed.stat().st_size
    finally:
        engine.shutdown(30)

    if not managed:
        completed = json.loads(observed_path.read_text())
        for item in observations:
            counts = completed.get(scope(item["seed"]), {})
            item["promoted_blocks"] = counts.get("promoted_blocks", 0)
            item["failed_blocks"] = counts.get("failed_blocks", 0)
            if item["promoted_blocks"] and counts["groups"] != [0]:
                raise RuntimeError("stock fixture does not match the expected single-group layout")
        size_set = {file.stat().st_size for file in cache.rglob("*.bin")}
        if size_set and size_set != {layout["block_bytes"]}:
            raise RuntimeError("published stock file shape differs from the calculated BF16 KV layout")
    files = list(cache.glob("*.kvs")) if managed else list(cache.rglob("*.bin"))
    record = {
        "phase": phase, "driver_process": os.getpid(), "model": model_type,
        "model_layout": layout, "prompt_tokens": length, "expected_blocks": expected,
        "storage_files": len(files), "storage_logical_bytes": sum(file.stat().st_size for file in files),
        "snapshot_logical_bytes": inventory, "requests": observations,
    }
    (run / f"{phase}.json").write_text(json.dumps(record, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("initialize", *PHASES))
    parser.add_argument("model_type", choices=("toy", "qwen"))
    parser.add_argument("model", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("trust", type=Path)
    args = parser.parse_args()
    if args.phase == "initialize":
        setup(args.model_type, args.run, args.trust)
    else:
        asyncio.run(measure(args.phase, args.model_type, args.model, args.run, args.trust))


if __name__ == "__main__":
    main()
