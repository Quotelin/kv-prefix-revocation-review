"""Run one sequential scope policy with physically staged writer and reader."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from random import Random
from time import monotonic_ns

from kvsec.e7_campaign_authority import CampaignAuthority, CampaignSession
from kvsec.scoped_store import ScopedObjectStore, SlotScope
from kvsec.session_crypto import write_private_file

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text())
BLOCK = CONFIG["block_tokens"]


def encoded(value):
    return json.dumps(value, separators=(",", ":")).encode()


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def load(path):
    return json.loads(path.read_text())


def prompt(fixture, session, turn):
    suffix = CONFIG["suffix_tokens"] + turn * CONFIG["turn_append_tokens"]
    return fixture["common"] + fixture["private"][session][:suffix]


def labels(fixture):
    return list(fixture["private"])


def create_fixture(arm, model, n, prefix, seed, policy, supplied=None):
    if (supplied is None and n not in CONFIG["sessions"]) or prefix not in CONFIG["approved_prefix_tokens"]:
        raise ValueError("requested cell not in the declared geometry")
    if supplied is not None:
        if (len(supplied["common"]) != prefix or len(supplied["private"]) != n
                or supplied["private"].keys() != supplied["assignments"].keys()
                or any(len(ids) != CONFIG["suffix_tokens"] for ids in supplied["private"].values())):
            raise ValueError("external fixture differs from its expected geometry")
    model_bytes = (model / "config.json").read_bytes()
    model_config = json.loads(model_bytes)
    if model_config.get("use_sliding_window") or model_config.get("sliding_window"):
        raise RuntimeError("scope fixture requires homogeneous full attention")
    maximum = prefix + CONFIG["suffix_tokens"] + (CONFIG["turns"] - 1) * CONFIG["turn_append_tokens"]
    context = ((maximum + CONFIG["generation_tokens"] + BLOCK - 1) // BLOCK) * BLOCK
    if context > model_config["max_position_embeddings"]:
        raise RuntimeError("prompt plus decode exceeds the pinned model context")
    slot_bytes = 2 * model_config["num_hidden_layers"] * model_config["num_key_value_heads"]
    slot_bytes *= model_config["head_dim"] * 2 * BLOCK
    gpu_slots = context // BLOCK + 32
    if CONFIG["cpu_tier_bytes"] // slot_bytes < context // BLOCK:
        raise RuntimeError("CPU offload region cannot hold one complete target chain")
    shared_groups = {"D0": 0, "D1": 1, "D2-user": 2}[policy]
    if supplied is not None and policy == "D2-user":
        shared_groups = len({assignment["tenant"] for assignment in supplied["assignments"].values()})
    shared_objects = shared_groups * (prefix // BLOCK)
    inventory_length = maximum if supplied is None else prefix + CONFIG["suffix_tokens"]
    private_objects = n * ((inventory_length - (prefix if shared_groups else 0)) // BLOCK)
    encrypted_objects = private_objects + (shared_objects if policy == "D2-user" else 0)
    objects = shared_objects + private_objects
    counts = {"objects": objects, "logical_bytes": objects * slot_bytes + 33 * encrypted_objects}
    disk = shutil.disk_usage(arm)
    inode = os.statvfs(arm)
    allocated_upper = counts["logical_bytes"] + objects * inode.f_frsize
    gib = 1 << 30
    reserve = 16 * gib
    if allocated_upper + reserve >= disk.free or objects + 1024 >= inode.f_favail:
        raise RuntimeError(f"insufficient disk/inodes for {allocated_upper} projected bytes and {objects} files")
    if shutil.disk_usage("/dev/shm").free < CONFIG["cpu_tier_bytes"] + gib:
        raise RuntimeError("insufficient free tmpfs for the primary mmap and trusted catalog")
    available_kib = next(int(row.split()[1]) for row in Path("/proc/meminfo").read_text().splitlines()
                         if row.startswith("MemAvailable:"))
    projected_cpu = CONFIG["cpu_tier_bytes"] + 2 * (context // BLOCK) * slot_bytes + 16 * gib
    if projected_cpu >= available_kib * 1024:
        raise RuntimeError("available DRAM is below staging and runtime headroom projection")
    weight_bytes = load(model / "model.safetensors.index.json")["metadata"]["total_size"]
    observed_gpu_total = int((arm / "gpu-total-mib.txt").read_text()) * (1 << 20)
    projected_gpu = weight_bytes + gpu_slots * slot_bytes + 8 * gib
    if projected_gpu >= CONFIG["gpu_memory_utilization"] * observed_gpu_total:
        raise RuntimeError("GPU weights, slot geometry, and activation headroom exceed configured budget")
    fixture = supplied
    if fixture is None:
        common_rng = Random(f"e7-scale:{seed}:common")
        common = [common_rng.randrange(1000, 10_000) for _ in range(prefix)]
        distinct = {}
        for index in range(n):
            rng = Random(f"e7-scale:{seed}:s{index}")
            distinct[f"s{index:03}"] = [
                100 + index, *(rng.randrange(1000, 10_000) for _ in range(maximum - prefix - 1)),
            ]
        warm_rng = Random(f"e7-scale:{seed}:warmup")
        warm = [42, *(warm_rng.randrange(1000, 10_000) for _ in range(CONFIG["warmup_tokens"] - 1))]
        fixture = {"common": common, "private": distinct, "warmup": warm}
    save(arm / "fixture.json", fixture)
    digest = hashlib.sha256(encoded(fixture)).hexdigest()
    save(arm / "manifest.json", {
        "policy": policy, "sessions": n, "approved_prefix_tokens": prefix, "seed": seed,
        "fixture_sha256": digest, "model_revision": CONFIG["revision"],
        "model_identity": f"qwen:{CONFIG['revision']}:{hashlib.sha256(model_bytes).hexdigest()}:bf16:tp1",
        "dtype": "bfloat16", "block_tokens": BLOCK, "block_payload_bytes": slot_bytes,
        "max_model_len": context, "gpu_slots": gpu_slots, "cpu_tier_bytes": CONFIG["cpu_tier_bytes"],
        "estimated_final_inventory": counts,
        "resources_before": {
            "disk_free_bytes": disk.free, "disk_available_inodes": inode.f_favail,
            "upper_allocated_bytes": allocated_upper,
            "dram_available_bytes": available_kib * 1024, "estimated_dram_bytes": projected_cpu,
            "gpu_total_bytes": observed_gpu_total, "estimated_gpu_bytes": projected_gpu,
            "tmpfs_free_bytes": shutil.disk_usage("/dev/shm").free,
        },
    })


def provision(arm, cache, trust):
    fixture = load(arm / "fixture.json")
    manifest = load(arm / "manifest.json")
    session_map = {
        session: CampaignSession(f"u{index % 2}", f"a{index // 2 % 2}", "main")
        for index, session in enumerate(labels(fixture))
    }
    if "assignments" in fixture:
        session_map = {session: CampaignSession(data["tenant"], data["agent"], "main")
                       for session, data in fixture["assignments"].items()}
    session_map["model-warmup"] = CampaignSession("check", "model", "warmup")
    authority = CampaignAuthority.setup(
        trust, policy=manifest["policy"], model=manifest["model_identity"], block_tokens=BLOCK,
        approved={"main": fixture["common"]}, sessions=session_map, authority_key=os.urandom(32),
    )
    write_private_file(trust / "store-master", os.urandom(32))
    objects = ScopedObjectStore(cache, trust, manifest["model_identity"])
    for session in labels(fixture):
        tokens = prompt(fixture, session, 0)
        plan = authority.verify(authority.issue(session, tokens), tokens, BLOCK)
        objects.add_scope(SlotScope("private", plan.private_namespace))
        if manifest["policy"] == "D2-user":
            objects.add_scope(SlotScope("shared", plan.shared_namespace))
    if retired := fixture.get("retire"):
        write_private_file(trust / "retiring-ticket.json", encoded(authority.issue(retired, prompt(fixture, retired, 0))))


def retire_session(arm, cache, trust):
    fixture = load(arm / "fixture.json")
    manifest = load(arm / "manifest.json")
    session = fixture["retire"]
    tokens = prompt(fixture, session, 0)
    authority = CampaignAuthority(trust)
    plan = authority.verify(load(trust / "retiring-ticket.json"), tokens, BLOCK)
    scope = SlotScope("private", plan.private_namespace)
    catalog = load(trust / "objects.json")["references"]
    references = {key: row["digest"] for key, row in catalog.items()
                  if row["scope"]["kind"] == "private" and row["scope"]["owner"] == scope.owner}
    if len(references) != len(fixture["private"][session]) // BLOCK:
        raise RuntimeError("retiring session did not publish its complete private suffix")
    authority.revoke(session)
    store = ScopedObjectStore(cache, trust, manifest["model_identity"])
    store.revoke_private(scope)
    remaining = load(trust / "objects.json")["references"]
    if any(key in remaining for key in references):
        raise RuntimeError("retired private references remain active")
    mirror_removed = not (trust / "mirrors" / f"{scope.owner}.key").exists()
    retained = all(hashlib.sha256((cache / f"{key}.slot").read_bytes()).hexdigest() == digest
                   for key, digest in references.items())
    if not mirror_removed or not retained:
        raise RuntimeError("retirement did not retire the expected mirror while retaining ciphertext")
    save(arm / "retirement.json", {
        "session": session, "private_references_retired": len(references),
        "mirror_removed": mirror_removed, "retained_ciphertext_unchanged": retained,
    })


def verify_retired_ticket(arm, trust, fixture):
    session = fixture["retire"]
    authority = CampaignAuthority(trust)
    tokens = prompt(fixture, session, 0)
    try:
        authority.verify(load(trust / "retiring-ticket.json"), tokens, BLOCK)
    except PermissionError:
        save(arm / "reader-retired-ticket.json", {
            "session": session, "old_ticket_denied": True, "reader_driver_pid": os.getpid(),
        })
        return
    raise RuntimeError("the new reader accepted the retired ticket")


class TraceCursor:
    def __init__(self, path):
        self.path = path
        self.position = 0

    def read(self):
        if not self.path.exists():
            return []
        result = []
        with self.path.open() as source:
            source.seek(self.position)
            while line := source.readline():
                if not line.endswith("\n"):
                    break
                result.append(json.loads(line))
                self.position = source.tell()
        return result


def inventory(cache, trust):
    sizes = [file.stat() for file in cache.glob("*.slot")]
    return {
        "objects": len(sizes), "logical_bytes": sum(row.st_size for row in sizes),
        "allocated_bytes": sum(row.st_blocks * 512 for row in sizes),
        "trusted_catalog_bytes": (trust / "objects.json").stat().st_size,
        "wrapped_key_bytes": sum(file.stat().st_size for file in (trust / "mirrors").glob("*.key")),
    }


def phase_resources(arm, phase, boundary):
    command = (
        "nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu,temperature.gpu",
        "--format=csv,noheader,nounits",
    )
    try:
        observed = subprocess.run(command, capture_output=True, text=True, check=False, timeout=10)
        gpu_lines, returncode = observed.stdout.splitlines(), observed.returncode
    except subprocess.TimeoutExpired:
        gpu_lines, returncode = [], None
    save(arm / f"{phase}-resources-{boundary}.json", {
        "utc": datetime.now(timezone.utc).isoformat(),
        "driver_pid": os.getpid(), "monotonic_ns": monotonic_ns(),
        "gpu_snapshot": gpu_lines, "gpu_query_returncode": returncode,
        "host_memory_available": next(
            row for row in Path("/proc/meminfo").read_text().splitlines() if row.startswith("MemAvailable:")
        ),
        "host_disk_free_bytes": shutil.disk_usage(arm).free,
    })


async def run_engine(phase, arm, cache, trust, model, *, probe=False, memory=False, first_turn_only=False):
    manifest = load(arm / "manifest.json")
    fixture = load(arm / "fixture.json")
    assignments = fixture.get("assignments")
    if phase == "reader" and fixture.get("retire"):
        verify_retired_ticket(arm, trust, fixture)
    trace_path = arm / f"{phase}-events.jsonl"
    os.environ.update(KVSEC_SCOPE_AUTHORITY=str(trust), KVSEC_SCOPE_TRACE=str(trace_path))
    import vllm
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
    probe_sessions = set()
    if probe or os.getenv("KVSEC_ROW_RESIDUAL_NORM") == "1":
        options["worker_cls"] = "kv_probe_worker.ProbeWorker"
    if probe:
        probe_sessions = set(os.getenv("KVSEC_PROBE_SESSIONS", "s005,s015").split(","))
        if not probe_sessions <= set(labels(fixture)):
            raise ValueError("probe session outside the fixture")
        os.environ["KVSEC_GPU_PROBE"] = str(arm / f"{phase}-gpu-probe.jsonl")
    phase_resources(arm, phase, "before-engine")
    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model=str(model), dtype="bfloat16", skip_tokenizer_init=True, attention_backend="FLASH_ATTN",
            enable_flashinfer_autotune=False, enforce_eager=True, max_model_len=manifest["max_model_len"],
            max_num_batched_tokens=manifest["max_model_len"], max_num_seqs=1,
            gpu_memory_utilization=CONFIG["gpu_memory_utilization"],
            num_gpu_blocks_override=manifest["gpu_slots"], block_size=BLOCK, enable_prefix_caching=True,
            disable_log_stats=False, async_scheduling=False,
            scheduler_cls="kvsec.vllm_e7_campaign.CampaignScheduler", **options,
            kv_transfer_config=KVTransferConfig(
                kv_connector="OffloadingConnector", kv_role="kv_both", kv_connector_extra_config={
                    "spec_name": "ScaleTierSpec", "spec_module_path": "scale_tier",
                    "cpu_bytes_to_use": manifest["cpu_tier_bytes"], "secondary_tiers": [{
                        "type": "kvsec-e7-scale", "cache_root": str(cache), "trust_root": str(trust),
                        "model_fingerprint": manifest["model_identity"],
                    }],
                },
            ),
        ), stat_loggers=[TokenSources],
    )
    phase_resources(arm, phase, "after-init")
    authority = CampaignAuthority(trust)
    observed = TraceCursor(trace_path)
    known = load(arm / "writer-objects.json") if phase == "reader" else {}
    sequence = 0

    async def request(session, tokens, probe_route=None):
        nonlocal sequence
        sequence += 1
        identity = f"{phase}-{sequence}"
        if probe_route:
            identity += f"-probe-{probe_route}-{session}"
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
                key for item in stores for key, created in zip(item["blocks"], item["new_objects"], strict=True)
                if created
            }
            if set(keys) <= old | emitted:
                break
        else:
            raise RuntimeError("not all target blocks reached the authenticated catalog")
        reads = [item for item in records if item["event"] == "scoped_load_completed"]
        hits = {}
        kinds = {}
        for item in reads:
            if not item["integrity_verified"] or item["observed_ns"] > row["first_token_ns"]:
                raise RuntimeError("filesystem promotion did not authenticate before first generated token")
            for key, source, kind in zip(item["blocks"], item["verified_sources"], item["slot_kinds"], strict=True):
                if key in hits or known.get(key) != source:
                    raise RuntimeError("a promotion source does not match the prior object")
                hits[key] = source
                kinds[key] = kind
        if set(hits) != old or row["prompt_sources"]["gpu"] != 0:
            raise RuntimeError("expected filesystem reload differs from observed source attribution")
        if row["prompt_sources"]["connector"] != len(hits) * BLOCK:
            raise RuntimeError("connector token counts disagree with authenticated jobs")
        own = sum(value == row["session"] for value in hits.values())
        cross = len(hits) - own
        if cross * BLOCK > admitted[0]["shared_tokens"]:
            raise RuntimeError("observed cross-session promotion exceeds approved prefix")
        if manifest["policy"] == "D2-user":
            if assignments:
                tenant = assignments[row["session"]]["tenant"]
                valid = all(assignments[source]["tenant"] == tenant for source in hits.values())
            else:
                valid = all(int(source[1:]) % 2 == int(row["session"][1:]) % 2 for source in hits.values())
            if not valid:
                raise RuntimeError("observed a promotion from outside the admitted tenant")
        if assignments:
            row["source_blocks"] = [
                {"block_index": index, "source_session": hits[key],
                 "source_tenant": assignments[hits[key]]["tenant"], "slot_kind": kinds[key]}
                for index, key in enumerate(keys) if key in hits
            ]
        write_bytes = sum(sum(item["application_write_bytes"]) for item in stores)
        read_bytes = sum(sum(item["application_read_bytes"]) for item in reads)
        known.update({key: row["session"] for key in emitted})
        return {
            **row, "request": admitted[0]["request"],
            "authenticated_fs_tokens": len(hits) * BLOCK, "cross_session_tokens": cross * BLOCK,
            "authorized_other_session_tokens": admitted[0]["shared_tokens"],
            "logical_application_write_bytes": write_bytes, "logical_application_read_bytes": read_bytes,
            "new_catalog_objects": len(emitted),
        }

    trace_output = arm / f"{phase}-requests.jsonl"
    try:
        await request("model-warmup", fixture["warmup"])
        await reset()
        observed.read()
        turns = (0,) if phase == "writer" or first_turn_only or assignments else range(CONFIG["turns"])
        sessions = fixture["reader_sessions"] if phase == "reader" and assignments else labels(fixture)
        with trace_output.open("x") as output:
            for turn in turns:
                for session in sessions:
                    target = turn == 0 and session in probe_sessions
                    tokens = prompt(fixture, session, turn)
                    route = ("compute" if phase == "writer" else "disk") if target else None
                    request_id, row = await request(session, tokens, route)
                    if target and memory:
                        _, resident = await request(session, tokens, "memory")
                        with (arm / "memory-requests.jsonl").open("a") as resident_log:
                            resident_log.write(json.dumps(resident) + "\n")
                        # This separate arm observes replays from resident tiers.
                        await reset()
                        continue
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
    parser.add_argument("phase", choices=("prepare", "writer", "revoke", "reader"))
    parser.add_argument("arm", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("trust", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("sessions", type=int)
    parser.add_argument("prefix", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("policy", choices=CONFIG["policies"])
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--memory", action="store_true")
    parser.add_argument("--first-turn-only", action="store_true")
    parser.add_argument("--fixture-input", type=Path)
    args = parser.parse_args()
    if args.memory and (args.phase != "writer" or not args.probe):
        parser.error("--memory requires the instrumented writer")
    if args.first_turn_only and (args.phase != "reader" or not args.probe):
        parser.error("--first-turn-only requires the instrumented reader")
    if args.phase == "prepare":
        supplied = load(args.fixture_input) if args.fixture_input else None
        create_fixture(args.arm, args.model, args.sessions, args.prefix, args.seed, args.policy, supplied)
        provision(args.arm, args.cache, args.trust)
    elif args.phase == "revoke":
        retire_session(args.arm, args.cache, args.trust)
    else:
        asyncio.run(run_engine(args.phase, args.arm, args.cache, args.trust, args.model,
                               probe=args.probe, memory=args.memory, first_turn_only=args.first_turn_only))


if __name__ == "__main__":
    main()
