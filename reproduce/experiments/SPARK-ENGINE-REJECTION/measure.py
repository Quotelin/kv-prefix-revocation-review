"""Run controlled cache rejection probes on the pinned local vLLM engine."""

import argparse
import asyncio
import importlib.util
import json
import os
from collections import Counter
from pathlib import Path
from random import Random
from time import monotonic_ns

from kvsec.e7_campaign_authority import CampaignAuthority
from kvsec.scoped_store import ScopedObjectStore, SlotScope
from kvsec.session_crypto import write_private_file

HERE = Path(__file__).resolve().parent
SCALE_PATH = HERE.parent / "H100-E7-SCALE" / "measure.py"
spec = importlib.util.spec_from_file_location("scale_measure", SCALE_PATH)
scale = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scale)
PHASES = ("prepare", "writer", "control", "deny-lookup", "deny-read", "revoke", "revoked")
TARGET = "target"
LOAD_BYTES = "vllm:kv_offload_load_bytes"


def prepare(root, model, trust):
    import torch

    gpu = torch.cuda.get_device_properties(0)
    if (gpu.major, gpu.minor) != (12, 1) or "GB10" not in gpu.name:
        raise RuntimeError(f"Expected Spark GB10, got {gpu.name}")
    (root / "gpu-total-mib.txt").write_text(f"{gpu.total_memory // (1 << 20)}\n")
    rng = Random("spark-engine-rejection-seed-2")
    prefix = 2048
    fixture = {
        "common": [rng.randrange(1000, 10_000) for _ in range(prefix)],
        "private": {TARGET: [100, *(rng.randrange(1000, 10_000)
                                    for _ in range(scale.CONFIG["suffix_tokens"] - 1))]},
        "warmup": [42, *(rng.randrange(1000, 10_000) for _ in range(scale.CONFIG["warmup_tokens"] - 1))],
        "assignments": {TARGET: {"tenant": "fixture-user", "agent": "fixture-agent"}},
        "reader_sessions": [TARGET],
    }
    scale.create_fixture(root, model, 1, prefix, 2, "D0", supplied=fixture)
    scale.provision(root, root / "cache", trust)
    authority = CampaignAuthority(trust)
    ticket = authority.issue(TARGET, scale.prompt(fixture, TARGET, 0))
    write_private_file(trust / "normal-ticket.json", scale.encoded(ticket))
    scale.save(root / "prepare.json", {"phase": "prepare", "qualified": True, "driver_pid": os.getpid()})


def revoke(root, trust):
    fixture = scale.load(root / "fixture.json")
    authority = CampaignAuthority(trust)
    tokens = scale.prompt(fixture, TARGET, 0)
    ticket = scale.load(trust / "normal-ticket.json")
    plan = authority.verify(ticket, tokens, scale.BLOCK)
    cache = root / "cache"
    before = scale.inventory(cache, trust)
    authority.revoke(TARGET)
    fingerprint = scale.load(root / "manifest.json")["model_identity"]
    ScopedObjectStore(cache, trust, fingerprint).revoke_private(SlotScope("private", plan.private_namespace))
    after = scale.inventory(cache, trust)
    retained = ("objects", "logical_bytes", "allocated_bytes")
    if before["objects"] <= 0 or any(before[key] != after[key] for key in retained):
        raise RuntimeError("normal retained snapshot inventory changed during revocation")
    scale.save(root / "revoke.json", {"phase": "revoke", "qualified": True, "driver_pid": os.getpid(),
                                     "retained_files": after["objects"]})


def reference(root):
    with (root / "writer-requests.jsonl").open() as source:
        row, = (json.loads(line) for line in source)
    expected = {"computed": row["prompt_tokens"], "gpu": 0, "connector": 0}
    if row["session"] != TARGET or row["prompt_sources"] != expected or row["authenticated_fs_tokens"] != 0:
        raise RuntimeError("writer failed clean-computation control")
    return row


def verdict(phase, report, events, expected, prompt_length):
    by_type = {}
    for event in events:
        by_type.setdefault(event["event"], []).append(event)
    completions = by_type.get("scoped_load_completed", [])
    successes = [event for event in completions if event["success"]]
    blocks = [block for event in successes for block in event["blocks"]]
    lookup_refusals = by_type.get("lookup_refused", [])
    verifier_refusals = by_type.get("authenticated_read_refused", [])
    admissions = by_type.get("admission", [])
    first_token = report["first_token_ns"]
    report.update(
        completed_authenticated_blocks=len(blocks),
        failed_load_jobs=sum(not event["success"] for event in completions),
        lookup_refusals=len(lookup_refusals),
        verifier_refusals=len(verifier_refusals),
        authority_refusals=len(by_type.get("authority_rejected", [])),
        target_admissions=len(admissions),
        exact_ids=report["output_tokens"] == expected,
        outcome=("engine_fail_stop" if report["engine_error"] == "EngineDeadError"
                 else "request_error" if report["engine_error"] is not None
                 else "generated" if first_token is not None else "no_output"),
    )
    sources = report["prompt_sources"]
    gpu_load_bytes = report["gpu_load_bytes"]
    if phase == "revoked":
        return (report["authority_refusals"] == 1 and report["target_admissions"] == 0
                and not completions and not report["output_tokens"] and first_token is None
                and report["outcome"] == "engine_fail_stop" and report["measurement_started"]
                and gpu_load_bytes == 0
                and sources == {"computed": 0, "gpu": 0, "connector": 0})
    if first_token is None or any(
        not event.get("integrity_verified") or event["observed_ns"] > first_token for event in successes
    ):
        return False
    common = (report["target_admissions"] == 1 and report["authority_refusals"] == 0
              and report["engine_error"] is None and report["exact_ids"] and sources["gpu"] == 0
              and sum(sources.values()) == prompt_length and report["measurement_started"]
              and report["scheduler_samples"] > 0)
    if phase == "control":
        return (common and gpu_load_bytes > 0 and report["gpu_load_samples"] > 0
                and sources["computed"] == 0 and sources["connector"] == prompt_length
                and prompt_length == len(blocks) * scale.BLOCK
                and len(set(blocks)) == len(blocks) and set(blocks) == set(admissions[0]["blocks"])
                and report["failed_load_jobs"] == report["lookup_refusals"] == report["verifier_refusals"] == 0)
    if not common or blocks or gpu_load_bytes or sources["connector"] or sources["computed"] != prompt_length:
        return False
    if phase == "deny-lookup":
        return (any(event["observed_ns"] <= first_token for event in lookup_refusals)
                and report["verifier_refusals"] == report["failed_load_jobs"] == 0)
    failed_loads = [event for event in completions if not event["success"]]
    rejected = Counter((event["job_id"], tuple(event["blocks"])) for event in verifier_refusals)
    failures = Counter((event["job_id"], tuple(event["blocks"])) for event in failed_loads)
    return (bool(rejected) and rejected == failures and all(count == 1 for count in failures.values())
            and all(event["observed_ns"] <= first_token for event in verifier_refusals + failed_loads))


async def probe(phase, root, model, trust):
    trace = root / f"{phase}-events.jsonl"
    os.environ.update(KVSEC_SCOPE_AUTHORITY=str(trust), KVSEC_SCOPE_TRACE=str(trace),
                      KVSEC_REJECTION_PHASE=phase)
    import vllm
    from vllm import SamplingParams
    from vllm.config import KVTransferConfig
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.exceptions import EngineDeadError
    from vllm.v1.metrics.loggers import StatLoggerBase

    if vllm.__version__ != scale.CONFIG["vllm"]:
        raise RuntimeError(f"unexpected vLLM version {vllm.__version__}")
    fixture = scale.load(root / "fixture.json")
    manifest = scale.load(root / "manifest.json")
    authority = CampaignAuthority(trust)
    expected = reference(root)["output_tokens"]
    totals = {"computed": 0, "gpu": 0, "connector": 0}
    transfer = {"gpu_load_bytes": 0, "gpu_load_samples": 0, "scheduler_samples": 0}

    class Sources(StatLoggerBase):
        def __init__(self, vllm_config, engine_index=0):
            pass

        def record(self, scheduler_stats, iteration_stats, mm_cache_stats=None, engine_idx=0):
            if scheduler_stats is not None:
                transfer["scheduler_samples"] += 1
                telemetry = scheduler_stats.kv_connector_stats or {}
                byte_counts = telemetry.get("data", {}).get(LOAD_BYTES, {})
                if byte_counts:
                    transfer["gpu_load_samples"] += 1
                    transfer["gpu_load_bytes"] += sum(byte_counts.values())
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
    scale.phase_resources(root, phase, "before-engine")
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
        model=str(model), dtype="bfloat16", skip_tokenizer_init=True, attention_backend="FLASH_ATTN",
        enable_flashinfer_autotune=False, enforce_eager=True, max_model_len=manifest["max_model_len"],
        max_num_batched_tokens=manifest["max_model_len"], max_num_seqs=1,
        gpu_memory_utilization=scale.CONFIG["gpu_memory_utilization"],
        num_gpu_blocks_override=manifest["gpu_slots"], block_size=scale.BLOCK, enable_prefix_caching=True,
        disable_log_stats=False, async_scheduling=False,
        scheduler_cls="rejection_tier.RejectionScheduler", **options,
        kv_transfer_config=KVTransferConfig(
            kv_connector="OffloadingConnector", kv_role="kv_both", kv_load_failure_policy="recompute",
            kv_connector_extra_config={
                "spec_name": "RejectionTierSpec", "spec_module_path": "rejection_tier",
                "cpu_bytes_to_use": manifest["cpu_tier_bytes"], "secondary_tiers": [{
                    "type": "kvsec-engine-rejection", "cache_root": str(root / "cache"),
                    "trust_root": str(trust), "model_fingerprint": manifest["model_identity"],
                }],
            },
        ),
    ), stat_loggers=[Sources])
    scale.phase_resources(root, phase, "after-init")

    async def request(request_id, tokens, ticket, max_tokens, report):
        async for response in engine.generate({"prompt_token_ids": tokens}, SamplingParams(
            temperature=0, max_tokens=max_tokens, ignore_eos=True, detokenize=False,
            output_kind=RequestOutputKind.DELTA, extra_args={"kv_transfer_params": ticket},
        ), request_id=request_id):
            for completion in response.outputs:
                if completion.token_ids and report["first_token_ns"] is None:
                    report["first_token_ns"] = monotonic_ns()
                report["output_tokens"].extend(completion.token_ids)

    tokens = scale.prompt(fixture, TARGET, 0)
    request_id = f"{phase}-target"
    report = {"phase": phase, "driver_pid": os.getpid(), "request_prefix": request_id,
              "engine_error": None, "output_tokens": [], "first_token_ns": None,
              "prompt_tokens": len(tokens), "expected_output_tokens": expected, "qualified": False,
              "measurement_started": False}
    prior = totals.copy()
    prior_transfer = transfer.copy()
    try:
        warmup = fixture["warmup"]
        await request(f"{phase}-warmup", warmup, authority.issue("model-warmup", warmup), 1,
                      {"first_token_ns": None, "output_tokens": []})
        for _ in range(40):
            if await engine.reset_prefix_cache(reset_running_requests=False, reset_connector=True):
                break
            await asyncio.sleep(0.05)
        else:
            raise RuntimeError("GPU/CPU residency reset did not complete")
        prior = totals.copy()
        prior_transfer = transfer.copy()
        ticket = scale.load(trust / "normal-ticket.json") if phase == "revoked" else authority.issue(TARGET, tokens)
        report["measurement_started"] = True
        try:
            await request(request_id, tokens, ticket, scale.CONFIG["generation_tokens"], report)
        except (EngineDeadError, PermissionError) as error:
            report["engine_error"] = type(error).__name__
            if phase != "revoked":
                raise
    finally:
        report["prompt_sources"] = {name: count - prior[name] for name, count in totals.items()}
        report.update({name: count - prior_transfer[name] for name, count in transfer.items()})
        try:
            engine.shutdown(40)
            scale.phase_resources(root, phase, "after-engine")
            events = [row for row in scale.TraceCursor(trace).read()
                      if row["request"].startswith(f"{request_id}-")]
            ids = {row["request"] for row in events}
            if len(ids) == 1:
                report["request"] = ids.pop()
                report["qualified"] = verdict(phase, report, events, expected, len(tokens))
        finally:
            scale.save(root / f"{phase}.json", report)
    if not report["qualified"]:
        raise RuntimeError(f"{phase} did not meet the rejection-probe contract")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PHASES)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("trust", type=Path)
    args = parser.parse_args()
    phase, root, model, trust = args.phase, args.root, args.model, args.trust
    if phase == "prepare":
        prepare(root, model, trust)
    elif phase == "writer":
        asyncio.run(scale.run_engine(phase, root, root / "cache", trust, model, first_turn_only=True))
        scale.save(root / "writer.json", {"phase": phase, "qualified": True, "driver_pid": os.getpid(),
                                          "request": reference(root)})
    elif phase == "revoke":
        revoke(root, trust)
    else:
        asyncio.run(probe(phase, root, model, trust))


if __name__ == "__main__":
    main()
