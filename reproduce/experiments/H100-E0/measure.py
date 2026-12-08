"""Measure first streamed token from vLLM for synthetic prefix-cache controls."""
import argparse
import asyncio
import json
import os
from pathlib import Path
from random import Random
from time import perf_counter_ns, time_ns

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text())


def write_observation(path, observation):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(observation) + "\n")


async def run(phase, run_dir, model):
    from vllm import SamplingParams
    from vllm.config import KVTransferConfig
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.metrics.loggers import StatLoggerBase

    prompt_sources = {"computed": 0, "gpu_hit": 0, "connector_hit": 0}

    class PromptSourceLogger(StatLoggerBase):
        def __init__(self, vllm_config, engine_index=0):
            pass

        def record(self, scheduler_stats, iteration_stats, mm_cache_stats=None, engine_idx=0):
            if iteration_stats:
                stats = iteration_stats.prompt_token_stats
                prompt_sources["computed"] += stats.computed
                prompt_sources["gpu_hit"] += stats.local_cache_hit
                prompt_sources["connector_hit"] += stats.external_kv_transfer

        def log_engine_initialized(self):
            pass

    cache = run_dir / ("empty-cache" if phase == "empty" else "shared-cache")
    if phase in {"populate", "empty"} and cache.exists():
        raise RuntimeError(f"{phase} requires an unused filesystem root")
    if phase == "restore" and not any(cache.rglob("*.bin")):
        raise RuntimeError("restore requires published filesystem blocks")

    measure_prompt_sources = phase in {"cpu", "gpu", "crossover"}
    extra_config = {"cpu_bytes_to_use": CONFIG["cpu_tier_bytes"]}
    if phase in {"cpu", "crossover"}:
        extra_config["spec_name"] = "CPUOffloadingSpec"
    else:
        extra_config.update(
            spec_name="TieringOffloadingSpec",
            secondary_tiers=[{"type": "fs", "root_dir": str(cache),
                              "n_read_threads": 4, "n_write_threads": 4}],
        )
    crossover = (json.loads((HERE / "crossover-config.json").read_text())
                 if phase == "crossover" else None)
    max_prompt_tokens = (max(case["prompt_tokens"] for case in crossover["cases"])
                         if crossover else max(CONFIG["prompt_lengths"]))
    args = AsyncEngineArgs(
        model=str(model), dtype=CONFIG["dtype"], skip_tokenizer_init=True,
        attention_backend="FLASH_ATTN", enable_flashinfer_autotune=False,
        enforce_eager=True, max_model_len=max_prompt_tokens + 16,
        max_num_batched_tokens=max_prompt_tokens + 16,
        max_num_seqs=1, gpu_memory_utilization=CONFIG["gpu_memory_utilization"],
        num_gpu_blocks_override=CONFIG["num_gpu_blocks"], block_size=CONFIG["block_size"],
        enable_prefix_caching=True, disable_log_stats=False,
        kv_transfer_config=None if phase == "gpu" else KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config=extra_config,
        ),
    )
    engine = AsyncLLM.from_engine_args(
        args, stat_loggers=[PromptSourceLogger] if measure_prompt_sources else None
    )
    sampling = SamplingParams(temperature=0, max_tokens=CONFIG["generation_tokens"],
                              detokenize=False, ignore_eos=True,
                              output_kind=RequestOutputKind.DELTA)
    observation_file = run_dir / f"{phase}.jsonl"
    request_number = 0
    vocab_limit = min(10000, json.loads((model / "config.json").read_text())["vocab_size"])

    def prompt(length, seed):
        rng = Random(f"{length}/{seed}")
        return [rng.randrange(100, vocab_limit) for _ in range(length)]

    async def request(length, seed, condition, *, tokens=None, reuse_tokens=None):
        nonlocal request_number
        if tokens is None:
            tokens = prompt(length, seed)
        request_number += 1
        request_time = time_ns()
        before_sources = prompt_sources.copy()
        start = perf_counter_ns()
        first_ns = None
        cached_tokens = None
        generated = []
        async for response in engine.generate(
            {"prompt_token_ids": tokens}, sampling, request_id=f"{phase}-{request_number}"
        ):
            if response.num_cached_tokens is not None:
                cached_tokens = response.num_cached_tokens
            for output in response.outputs:
                if output.token_ids and first_ns is None:
                    first_ns = perf_counter_ns() - start
                generated.extend(output.token_ids)
        if first_ns is None:
            raise RuntimeError("vLLM finished without a generated token")
        observation = {
            "phase": phase,
            "condition": condition,
            "prompt_tokens": length,
            "seed": seed,
            "request_started_at_ns": request_time,
            "ttft_ms": first_ns / 1e6,
            "cached_tokens": cached_tokens,
            "generated_tokens": generated,
        }
        if measure_prompt_sources:
            observation["prompt_sources"] = {
                name: count - before_sources[name] for name, count in prompt_sources.items()
            }
        if reuse_tokens is not None:
            observation["planned_reuse_tokens"] = reuse_tokens
        write_observation(observation_file, observation)

    async def reset_prefix(reset_connector):
        for _ in range(40):
            await asyncio.sleep(0.05)
            if await engine.reset_prefix_cache(
                reset_running_requests=False, reset_connector=reset_connector
            ):
                return
        raise RuntimeError(f"prefix reset failed with reset_connector={reset_connector}")

    async def drain():
        await request(64, request_number + 10000, "drain")

    async def cpu_controls(length, seed, measured):
        await request(length, seed, "cold" if measured else "warmup")
        await request(length, seed, "memory" if measured else "warmup")
        # Advance transfer completion before resetting the scheduler GPU cache.
        await drain()
        await reset_prefix(reset_connector=False)
        await request(length, seed, "dram" if measured else "warmup")

    async def measure_pair(length, reusable, seed, measured):
        tokens = prompt(length, seed)
        await drain()
        await reset_prefix(reset_connector=True)
        await request(length, seed, "recompute" if measured else "warmup",
                      tokens=tokens, reuse_tokens=reusable)
        await drain()
        await reset_prefix(reset_connector=True)
        if reusable:
            await request(reusable, seed, "prime", tokens=tokens[:reusable], reuse_tokens=reusable)
            await drain()
            await reset_prefix(reset_connector=False)
        await request(length, seed, "dram" if measured else "warmup",
                      tokens=tokens, reuse_tokens=reusable)

    try:
        if crossover:
            for case in crossover["cases"]:
                length = case["prompt_tokens"]
                await measure_pair(length, max(case["reuse_tokens"]),
                                   CONFIG["warmup_seed"], measured=False)
            pairs = [(case["prompt_tokens"], reusable, seed)
                     for case in crossover["cases"] for reusable in case["reuse_tokens"]
                     for seed in CONFIG["prompt_seeds"]]
            Random(crossover["pair_order_seed"]).shuffle(pairs)
            for length, reusable, seed in pairs:
                await measure_pair(length, reusable, seed, measured=True)
            return
        if phase == "gpu":
            for length in CONFIG["prompt_lengths"]:
                for _ in range(2):
                    await request(length, CONFIG["warmup_seed"], "warmup")
            for seed in CONFIG["prompt_seeds"]:
                for length in CONFIG["prompt_lengths"]:
                    await request(length, seed, "cold")
                    await request(length, seed, "gpu")
            return
        if phase == "cpu":
            for length in CONFIG["prompt_lengths"]:
                await cpu_controls(length, CONFIG["warmup_seed"], measured=False)
            for seed in CONFIG["prompt_seeds"]:
                for length in CONFIG["prompt_lengths"]:
                    await cpu_controls(length, seed, measured=True)
            return
        for length in CONFIG["prompt_lengths"]:
            for _ in range(2):
                await request(length, CONFIG["warmup_seed"], "warmup")
        for seed in CONFIG["prompt_seeds"]:
            for length in CONFIG["prompt_lengths"]:
                if phase == "populate":
                    await request(length, seed, "populate")
                    await request(length, seed, "memory")
                else:
                    await request(length, seed, phase)
        if phase in {"populate", "empty"}:
            # Drain pending GPU-to-host and host-to-filesystem scheduling.
            for seed in range(9901, 9905):
                await request(64, seed, "drain")
                await asyncio.sleep(0.25)
            await asyncio.sleep(2)
    finally:
        engine.shutdown(30)
        published = [file for file in cache.rglob("*.bin") if file.is_file()]
        (run_dir / f"{phase}-storage.json").write_text(json.dumps({
            "process": os.getpid(),
            "block_files": len(published),
            "block_file_bytes": sum(file.stat().st_size for file in published),
        }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["populate", "restore", "empty", "cpu", "gpu", "crossover"])
    parser.add_argument("model", type=Path)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    asyncio.run(run(args.phase, args.run_dir.resolve(), args.model.resolve()))


if __name__ == "__main__":
    main()
