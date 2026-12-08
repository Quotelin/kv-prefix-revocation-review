"""Measure checkpoint publication and protected revocation for one Qwen fixture."""

import argparse
import asyncio
import json
import os
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from random import Random
from time import perf_counter_ns, thread_time_ns

_E5 = Path(__file__).resolve().parent.parent / "H100-E5" / "measure.py"
_E5_SPEC = spec_from_file_location("kvsec_e5_workload", _E5)
e5 = module_from_spec(_E5_SPEC)
_E5_SPEC.loader.exec_module(e5)
CONFIG = e5.CONFIG


def read_events(path, session):
    if not path.exists():
        return []
    lines = path.read_text().splitlines(keepends=True)
    return [row for line in lines if line.endswith("\n") and (row := json.loads(line))["scope"] == session]


async def checkpoint(mode, model, run, trust):
    import vllm
    from vllm import SamplingParams
    from vllm.config import KVTransferConfig
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM

    from kvsec.vllm_managed import admission_fields, read_checkpoint

    if vllm.__version__ != CONFIG["vllm"]:
        raise RuntimeError(f"unexpected vLLM {vllm.__version__}")
    options = CONFIG["models"]["qwen"]
    layout = e5.model_layout("qwen", model)
    cache = run / mode
    if cache.exists():
        raise RuntimeError("publication requires an unused cache directory")
    trace = run / f"{mode}-events.jsonl"
    length = options["prompt_tokens"]
    expected, remainder = divmod(length, CONFIG["block_tokens"])
    if remainder or options["generation_tokens"] >= CONFIG["block_tokens"]:
        raise RuntimeError("fixture requires full prompt blocks and sub-block decode")
    if mode == "stock":
        tiers = [{
            "type": "kvsec-stock-lifecycle", "root_dir": str(cache),
            "n_read_threads": 4, "n_write_threads": 4, "trace_path": str(trace),
        }]
    else:
        identity = ":".join(("qwen", layout["declared_revision"], layout["config_sha256"], "BF16", "TP1"))
        tiers = [{
            "type": "kvsec-managed-lifecycle", "cache_root": str(cache),
            "trace_path": str(trace), "trust_root": str(trust / e5.scope(seed)), "model_identity": identity,
            "session_id": e5.scope(seed), "phase": "checkpoint", "expected_blocks": expected,
        } for seed in e5.seeds()]

    kwargs = AsyncEngineArgs(
        model=str(model), dtype=CONFIG["dtype"], skip_tokenizer_init=True,
        attention_backend="FLASH_ATTN", enable_flashinfer_autotune=False, enforce_eager=True,
        max_model_len=options["max_model_len"], max_num_batched_tokens=options["max_model_len"],
        max_num_seqs=1, gpu_memory_utilization=options["gpu_memory_utilization"],
        num_gpu_blocks_override=options["gpu_blocks"], block_size=CONFIG["block_tokens"],
        enable_prefix_caching=True, disable_log_stats=False,
        kv_transfer_config=KVTransferConfig(
            kv_connector="OffloadingConnector", kv_role="kv_both",
            kv_connector_extra_config={
                "spec_name": "LifecycleSpec", "spec_module_path": "lifecycle_tiers",
                "cpu_bytes_to_use": options["cpu_tier_bytes"], "secondary_tiers": tiers,
            },
        ),
    )
    engine = AsyncLLM.from_engine_args(kwargs)
    observations = []
    try:
        for seed in e5.seeds():
            session = e5.scope(seed)
            random = Random(f"{length}/{seed}")
            tokens = [random.randrange(100, min(10_000, layout["vocab_size"])) for _ in range(length)]
            admission, namespace = admission_fields(trust / session, session)
            fields = {"lifecycle_scope": session}
            if mode == "protected":
                fields["kvsec_admission"] = admission
            sampling = SamplingParams(
                temperature=0, max_tokens=options["generation_tokens"], ignore_eos=True,
                detokenize=False, output_kind=RequestOutputKind.DELTA,
                extra_args={"kv_transfer_params": fields},
            )
            cached = None
            generated = []
            started = perf_counter_ns()
            async for response in engine.generate(
                {"prompt_token_ids": tokens, "cache_salt": namespace}, sampling,
                request_id=f"{mode}-{session}",
            ):
                if response.num_cached_tokens is not None:
                    cached = response.num_cached_tokens
                for output in response.outputs:
                    generated.extend(output.token_ids)
            finished = perf_counter_ns()
            if cached != 0 or len(generated) != options["generation_tokens"]:
                raise RuntimeError("unexpected warm cache or generated sequence length while checkpointing")
            for _ in range(200):
                events = read_events(trace, session)
                if mode == "stock":
                    batches = [row for row in events if row["event"] == "stock_blocks_available"]
                    if any(not row["success"] for row in batches):
                        raise RuntimeError("stock checkpoint reported a failed store")
                    keys = {key for row in batches for key in row["keys"]}
                    complete = len(keys) == expected
                else:
                    complete = any(row["event"] == "managed_reference_available" for row in events)
                if complete:
                    break
                await asyncio.sleep(0.05)
            else:
                raise RuntimeError(f"checkpoint did not publish all expected blocks for {session}")
            observations.append({
                "scope": session, "seed": seed, "output_token_ids": generated,
                "request_start_ns": started, "request_finished_ns": finished,
                "cached_tokens": cached, "warmup": seed == CONFIG["warmup_seed"],
            })
    finally:
        engine.shutdown(30)

    if mode == "protected":
        files = list(cache.glob("*.kvs"))
        for observation in observations:
            reference, keys = read_checkpoint(trust / observation["scope"])
            (snapshot,) = cache.glob(f"*-{reference.snapshot_id.hex}.kvs")
            if len(keys) != expected or reference.file_bytes != snapshot.stat().st_size:
                raise RuntimeError("managed logical size or block inventory mismatch")
            observation["snapshot_logical_bytes"] = reference.file_bytes
    else:
        files = list(cache.rglob("*.bin"))
        if any(path.stat().st_size != layout["block_bytes"] for path in files) or len(files) != expected * len(e5.seeds()):
            raise RuntimeError("stock files did not match the expected BF16 layout")
    record = {
        "phase": mode, "driver_pid": os.getpid(), "layout": layout,
        "prompt_tokens": length, "blocks_per_scope": expected, "requests": observations,
        "cache_logical_bytes": sum(path.stat().st_size for path in files), "cache_files": len(files),
    }
    (run / f"{mode}.json").write_text(json.dumps(record, indent=2) + "\n")


def timed(operation, *args):
    wall = perf_counter_ns()
    cpu = thread_time_ns()
    operation(*args)
    return {"wall_ns": perf_counter_ns() - wall, "thread_cpu_ns": thread_time_ns() - cpu}


def sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def revoke(run, trust):
    from kvsec import KeyStore
    from kvsec.vllm_managed import read_checkpoint

    cache = run / "protected"
    published = json.loads((run / "protected.json").read_text())
    results = []
    for request in published["requests"]:
        session = request["scope"]
        state = trust / session
        reference, _ = read_checkpoint(state)
        (snapshot,) = cache.glob(f"*-{reference.snapshot_id.hex}.kvs")
        mirror = state / "mirrors" / f"{session}.key"
        if not mirror.is_file():
            raise RuntimeError("wrapped key mirror must exist before revocation")
        keys = KeyStore(state / "mirrors", master_key=(state / "master").read_bytes())
        admission = timed((state / "authority").unlink)
        anchor = timed((state / "checkpoint.json").unlink)
        key = timed(keys.shred, session)
        if mirror.exists() or keys.has(session):
            raise RuntimeError("key revocation did not invalidate its volatile mirror")
        unlink = timed(snapshot.unlink)
        sync = timed(sync_directory, cache)
        results.append({
            "scope": session, "seed": request["seed"], "warmup": request["warmup"],
            "authority_remove": admission, "reference_remove": anchor, "wrapped_key_remove": key,
            "snapshot_unlink": unlink, "snapshot_parent_fsync": sync,
            "snapshot_logical_bytes_removed": reference.file_bytes,
        })
    if list(cache.glob("*.kvs")):
        raise RuntimeError("a protected snapshot remains after cleanup")
    (run / "revocation.json").write_text(json.dumps(results, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("initialize", "stock", "protected", "revoke"))
    parser.add_argument("model", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("trust", type=Path)
    args = parser.parse_args()
    if args.phase == "initialize":
        e5.setup("qwen", args.run, args.trust)
    elif args.phase == "revoke":
        revoke(args.run, args.trust)
    else:
        asyncio.run(checkpoint(args.phase, args.model, args.run, args.trust))


if __name__ == "__main__":
    main()
