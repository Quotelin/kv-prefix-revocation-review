"""Run one publication arm with the frozen E5 request geometry."""
import argparse
import asyncio
import json
import os
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from random import Random
from time import perf_counter_ns

E5_PATH = Path(__file__).resolve().parents[1] / "H100-E5/measure.py"
spec = spec_from_file_location("e5_workload", E5_PATH)
e5 = module_from_spec(spec)
spec.loader.exec_module(e5)
CONFIG = e5.CONFIG
ROUTES = ("native", "native-sync", "protected")


def read_events(path):
    if not path.exists():
        return {}
    result = {}
    for line in path.read_text().splitlines(keepends=True):
        if not line.endswith("\n"):
            continue
        record = json.loads(line)
        scope = record["scope"]
        if scope in result:
            raise RuntimeError(f"duplicate publication for {scope}")
        result[scope] = record
    return result


async def measure(route, model, root, trust):
    import vllm
    from vllm import SamplingParams
    from vllm.config import KVTransferConfig
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.kv_offload.base import get_offload_group_idx

    from kvsec.vllm_managed import admission_fields, read_checkpoint
    from publication_tiers import sync_path

    if vllm.__version__ != CONFIG["vllm"]:
        raise RuntimeError(f"unexpected vLLM version {vllm.__version__}")
    options = CONFIG["models"]["qwen"]
    layout = e5.model_layout("qwen", model)
    length = options["prompt_tokens"]
    expected, remainder = divmod(length, CONFIG["block_tokens"])
    if length != 2048 or remainder or options["generation_tokens"] >= CONFIG["block_tokens"]:
        raise RuntimeError("invalid publication geometry")
    cache = root / route
    cache.mkdir(mode=0o700)
    sync_path(root, directory=True)
    trace = root / f"{route}-events.jsonl"
    if route == "protected":
        identity = ":".join(("qwen", layout["declared_revision"], layout["config_sha256"], "BF16", "TP1"))
        tiers = [{"type": "kvsec-e5b-protected", "cache_root": str(cache), "trace_path": str(trace),
                  "trust_root": str(trust / e5.scope(seed)), "model_identity": identity,
                  "session_id": e5.scope(seed), "phase": "checkpoint", "expected_blocks": expected}
                 for seed in e5.seeds()]
    else:
        tiers = [{"type": "kvsec-e5b-native", "root_dir": str(cache), "trace_path": str(trace),
                  "n_read_threads": 4, "n_write_threads": 4, "expected_blocks": expected,
                  "durable": route == "native-sync"}]

    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
        model=str(model), dtype=CONFIG["dtype"], skip_tokenizer_init=True, attention_backend="FLASH_ATTN",
        enable_flashinfer_autotune=False, enforce_eager=True, max_model_len=options["max_model_len"],
        max_num_batched_tokens=options["max_model_len"], max_num_seqs=1,
        gpu_memory_utilization=options["gpu_memory_utilization"],
        num_gpu_blocks_override=options["gpu_blocks"], block_size=CONFIG["block_tokens"],
        enable_prefix_caching=True, disable_log_stats=False,
        kv_transfer_config=KVTransferConfig(
            kv_connector="OffloadingConnector", kv_role="kv_both",
            kv_connector_extra_config={"spec_name": "PublicationSpec", "spec_module_path": "publication_tiers",
                                       "cpu_bytes_to_use": options["cpu_tier_bytes"], "secondary_tiers": tiers},
        ),
    ))
    requests = []
    try:
        # Make native mapper configuration available before timed seed requests.
        for path in cache.rglob("config.json"):
            if route != "protected":
                sync_path(path)
        for seed in e5.seeds():
            scope = e5.scope(seed)
            rng = Random(f"{length}/{seed}")
            tokens = [rng.randrange(100, min(10_000, layout["vocab_size"])) for _ in range(length)]
            admission, namespace = admission_fields(trust / scope, scope)
            fields = {"publication_scope": scope}
            if route == "protected":
                fields["kvsec_admission"] = admission
            params = SamplingParams(
                temperature=0, max_tokens=options["generation_tokens"], ignore_eos=True, detokenize=False,
                output_kind=RequestOutputKind.DELTA, extra_args={"kv_transfer_params": fields},
            )
            started = perf_counter_ns()
            cached = None
            outputs = []
            async for response in engine.generate(
                {"prompt_token_ids": tokens, "cache_salt": namespace}, params, request_id=f"{route}-{scope}",
            ):
                if response.num_cached_tokens is not None:
                    cached = response.num_cached_tokens
                for output in response.outputs:
                    outputs.extend(output.token_ids)
            finished = perf_counter_ns()
            if cached != 0 or len(outputs) != options["generation_tokens"]:
                raise RuntimeError("unexpected cache hit or generated sequence length")
            for _ in range(400):
                completion = read_events(trace).get(scope)
                if completion:
                    break
                await asyncio.sleep(.025)
            else:
                raise RuntimeError(f"checkpoint completion missing for {scope}")
            if completion["expected_blocks"] != expected:
                raise RuntimeError(f"wrong number of completed blocks for {scope}")
            if route == "protected":
                reference, keys = read_checkpoint(trust / scope)
                (path,) = cache.glob(f"*-{reference.snapshot_id.hex}.kvs")
                if (len(keys) != expected or {get_offload_group_idx(key) for key in keys} != {0}
                        or path.stat().st_size != reference.file_bytes
                        or reference.file_bytes != completion["logical_bytes"]):
                    raise RuntimeError("protected checkpoint size or inventory mismatch")
            else:
                names = completion["native_files"]
                if len(set(names)) != expected or any((cache / name).stat().st_size != layout["block_bytes"]
                                                     for name in names):
                    raise RuntimeError("native checkpoint size or inventory mismatch")
            requests.append({"scope": scope, "seed": seed, "warmup": seed == CONFIG["warmup_seed"],
                             "output_token_ids": outputs, "cached_tokens": cached,
                             "request_start_ns": started, "request_end_ns": finished})
    finally:
        engine.shutdown(30)
    result = {"route": route, "prompt_tokens": length, "blocks": expected, "driver_pid": os.getpid(),
              "layout": layout, "requests": requests}
    (root / f"{route}.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=("initialize", *ROUTES))
    parser.add_argument("model", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("trust", type=Path)
    args = parser.parse_args()
    if args.route == "initialize":
        e5.setup("qwen", args.root, args.trust)
    else:
        asyncio.run(measure(args.route, args.model, args.root, args.trust))


if __name__ == "__main__":
    main()
