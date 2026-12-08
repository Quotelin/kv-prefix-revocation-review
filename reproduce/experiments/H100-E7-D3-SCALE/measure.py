"""D3 scale qualification on the exact shared E7 fixture."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import runpy
from pathlib import Path
from time import monotonic_ns

from kvsec.session_crypto import write_private_file

HERE = Path(__file__).resolve().parent
SHARED_MEASUREMENT = HERE.parent / "H100-E7-SCALE/measure.py"
SHARED_CONFIG = SHARED_MEASUREMENT.with_name("config.json")
fixture_source = runpy.run_path(str(SHARED_MEASUREMENT))
CONFIG = fixture_source["CONFIG"]
BLOCK = CONFIG["block_tokens"]
load, save, labels, prompt = (fixture_source[name] for name in ("load", "save", "labels", "prompt"))
TraceCursor = fixture_source["TraceCursor"]
phase_resources = fixture_source["phase_resources"]


def prepare(arm, model, trust, n, prefix, seed):
    # Run the exact shared token generator and guarded geometry. D1 has the
    # same physical-object upper bound before possible D3 byte convergence.
    fixture_source["create_fixture"](arm, model, n, prefix, seed, "D1")
    manifest = load(arm / "manifest.json")
    objects = manifest.pop("estimated_final_inventory")["objects"]
    manifest.update(
        policy="D3",
        measurement_label="qualification_shared_sata",
        qualified_performance_comparison=False,
        estimated_final_inventory_upper={
            "objects": objects,
            "logical_bytes": objects * (manifest["block_payload_bytes"] + 28),
        },
        fixture_generator_sha256=hashlib.sha256(SHARED_MEASUREMENT.read_bytes()).hexdigest(),
        fixture_config_sha256=hashlib.sha256(SHARED_CONFIG.read_bytes()).hexdigest(),
    )
    save(arm / "manifest.json", manifest)

    from kvsec.vllm_convergent import ConvergentAuthority

    fixture = load(arm / "fixture.json")
    ConvergentAuthority.setup(
        trust, model=manifest["model_identity"], block_tokens=BLOCK,
        sessions=[*labels(fixture), "model-warmup"], authority_key=os.urandom(32),
    )
    write_private_file(trust / "store-master", os.urandom(32))


def inventory(cache, trust):
    sizes = [file.stat() for file in cache.glob("*.slot")]
    catalog = trust / "d3-catalog"
    batches = sorted(catalog.glob("batch-*.json"))
    return {
        "objects": len(sizes), "logical_bytes": sum(row.st_size for row in sizes),
        "allocated_bytes": sum(row.st_blocks * 512 for row in sizes),
        "trusted_catalog_bytes": sum(path.stat().st_size for path in catalog.glob("*.json")),
        "trusted_catalog_batches": len(batches),
        "trusted_token_records": sum(len(load(path)["token_records"]) for path in batches),
        "wrapped_key_bytes": sum(path.stat().st_size for path in (trust / "mirrors").glob("*.key")),
    }


async def run_engine(phase, arm, cache, trust, model):
    manifest = load(arm / "manifest.json")
    fixture = load(arm / "fixture.json")
    trace_path = arm / f"{phase}-events.jsonl"
    os.environ.update(KVSEC_SCOPE_AUTHORITY=str(trust), KVSEC_SCOPE_TRACE=str(trace_path))
    import vllm
    from kvsec.vllm_convergent import ConvergentAuthority
    from vllm import SamplingParams
    from vllm.config import KVTransferConfig
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.metrics.loggers import StatLoggerBase

    if vllm.__version__ != CONFIG["vllm"]:
        raise RuntimeError(f"unsupported vLLM version {vllm.__version__}")
    totals = {"computed": 0, "gpu": 0, "connector": 0}

    class TokenSources(StatLoggerBase):
        def __init__(self, vllm_config, engine_index=0):
            pass

        def record(self, scheduler_stats, iteration_stats, mm_cache_stats=None, engine_idx=0):
            if iteration_stats:
                stats = iteration_stats.prompt_token_stats
                totals["computed"] += stats.computed
                totals["gpu"] += stats.local_cache_hit
                totals["connector"] += stats.external_kv_transfer

        def log_engine_initialized(self):
            pass

    options = {}
    if os.getenv("KVSEC_ROW_RESIDUAL_NORM") == "1":
        options["worker_cls"] = "kv_probe_worker.ProbeWorker"
    phase_resources(arm, phase, "before-engine")
    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model=str(model), dtype="bfloat16", skip_tokenizer_init=True, attention_backend="FLASH_ATTN",
            enable_flashinfer_autotune=False, enforce_eager=True, max_model_len=manifest["max_model_len"],
            max_num_batched_tokens=manifest["max_model_len"], max_num_seqs=1,
            gpu_memory_utilization=CONFIG["gpu_memory_utilization"],
            num_gpu_blocks_override=manifest["gpu_slots"], block_size=BLOCK, enable_prefix_caching=True,
            disable_log_stats=False, async_scheduling=False,
            scheduler_cls="kvsec.vllm_convergent.ConvergentScheduler", **options,
            kv_transfer_config=KVTransferConfig(
                kv_connector="OffloadingConnector", kv_role="kv_both", kv_connector_extra_config={
                    "spec_name": "D3ScaleTierSpec", "spec_module_path": "d3_scale_tier",
                    "cpu_bytes_to_use": manifest["cpu_tier_bytes"], "secondary_tiers": [{
                        "type": "kvsec-d3-scale", "cache_root": str(cache), "trust_root": str(trust),
                        "model_fingerprint": manifest["model_identity"],
                    }],
                },
            ),
        ), stat_loggers=[TokenSources],
    )
    phase_resources(arm, phase, "after-init")
    authority = ConvergentAuthority(trust)
    observed = TraceCursor(trace_path)
    known = load(arm / "writer-objects.json") if phase == "reader" else {}
    sequence = 0

    async def request(session, tokens):
        nonlocal sequence
        sequence += 1
        identity = f"{phase}-{sequence}"
        params = SamplingParams(
            temperature=0, max_tokens=1 if session == "model-warmup" else CONFIG["generation_tokens"],
            ignore_eos=True,
            detokenize=False, output_kind=RequestOutputKind.DELTA,
            extra_args={"kv_transfer_params": authority.issue(session, tokens)},
        )
        prior = totals.copy()
        start, first, output, cached = monotonic_ns(), None, [], None
        async for response in engine.generate({"prompt_token_ids": tokens}, params, request_id=identity):
            if response.num_cached_tokens is not None:
                cached = response.num_cached_tokens
            for completion in response.outputs:
                if completion.token_ids and first is None:
                    first = monotonic_ns()
                output.extend(completion.token_ids)
        end = monotonic_ns()
        if first is None:
            raise RuntimeError("fixture generation returned no token")
        return identity + "-", {
            "session": session, "prompt_tokens": len(tokens), "cached_tokens": cached,
            "sent_ns": start, "first_token_ns": first, "completed_ns": end,
            "ttft_ms": (first - start) / 1e6, "output_tokens": output,
            "prompt_sources": {name: value - prior[name] for name, value in totals.items()},
        }

    async def reset():
        for _ in range(40):
            if await engine.reset_prefix_cache(reset_running_requests=False, reset_connector=True):
                return
            await asyncio.sleep(0.05)
        raise RuntimeError("GPU/CPU residency reset did not complete")

    async def observe(request_id, row):
        records = []
        for _ in range(5):
            # A later scheduler tick advances any work queued at request finish
            # before reset drains and invalidates the GPU/CPU residency entries.
            await request("model-warmup", fixture["warmup"])
            await reset()
            records.extend(item for item in observed.read() if item["request"].startswith(request_id))
            admitted = [item for item in records if item["event"] == "admission"]
            if len(admitted) != 1:
                raise RuntimeError("request has missing or duplicate admission")
            keys = admitted[0]["blocks"]
            old = {key for key in keys if key in known}
            if any(item.get("success") is False for item in records):
                raise RuntimeError("authenticated store or promotion failed")
            stores = [item for item in records if item["event"] == "scoped_store_completed"]
            emitted = {
                key for item in stores for key, created in zip(item["blocks"], item["new_token_records"], strict=True)
                if created
            }
            if set(keys) <= old | emitted:
                break
        else:
            raise RuntimeError("not all target blocks reached the authenticated catalog")
        reads = [item for item in records if item["event"] == "scoped_load_completed"]
        hits = {}
        for item in reads:
            if not item["integrity_verified"] or item["observed_ns"] > row["first_token_ns"]:
                raise RuntimeError("filesystem promotion did not authenticate before first generated token")
            for key, source in zip(item["blocks"], item["verified_sources"], strict=True):
                if key in hits or known.get(key) != source:
                    raise RuntimeError("a promotion source does not match the prior object")
                hits[key] = source
        if set(hits) != old or row["prompt_sources"]["gpu"] != 0:
            raise RuntimeError("expected filesystem reload differs from observed source attribution")
        if row["prompt_sources"]["connector"] != len(hits) * BLOCK:
            raise RuntimeError("connector token counts disagree with authenticated jobs")
        own = sum(value == row["session"] for value in hits.values())
        cross = len(hits) - own
        if cross * BLOCK > admitted[0]["shared_tokens"]:
            raise RuntimeError("observed cross-session promotion exceeds approved prefix")
        write_bytes = sum(sum(item["application_write_bytes"]) for item in stores)
        read_bytes = sum(sum(item["application_read_bytes"]) for item in reads)
        known.update({key: row["session"] for key in emitted})
        return {
            **row, "request": admitted[0]["request"],
            "authenticated_fs_tokens": len(hits) * BLOCK, "cross_session_tokens": cross * BLOCK,
            "authorized_other_session_tokens": admitted[0]["shared_tokens"],
            "logical_application_write_bytes": write_bytes, "logical_application_read_bytes": read_bytes,
            "new_token_records": len(emitted),
            "new_content_files": sum(sum(item["new_objects"]) for item in stores),
        }

    trace_output = arm / f"{phase}-requests.jsonl"
    try:
        await request("model-warmup", fixture["warmup"])
        await reset()
        observed.read()
        turns = (0,) if phase == "writer" else range(CONFIG["turns"])
        with trace_output.open("x") as output:
            for turn in turns:
                for session in labels(fixture):
                    request_id, row = await request(session, prompt(fixture, session, turn))
                    row = await observe(request_id, row)
                    output.write(json.dumps({"turn": turn, **row}) + "\n")
                    output.flush()
    finally:
        engine.shutdown(40)
        phase_resources(arm, phase, "after-engine")
    if phase == "writer":
        save(arm / "writer-objects.json", known)
    save(arm / f"{phase}-inventory.json", {"driver_pid": os.getpid(), **inventory(cache, trust)})



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "writer", "reader"))
    parser.add_argument("arm", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("trust", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("sessions", type=int)
    parser.add_argument("prefix", type=int)
    parser.add_argument("seed", type=int, choices=(1, 2, 3))
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.arm, args.model, args.trust, args.sessions, args.prefix, args.seed)
    else:
        asyncio.run(run_engine(args.phase, args.arm, args.cache, args.trust, args.model))


if __name__ == "__main__":
    main()
