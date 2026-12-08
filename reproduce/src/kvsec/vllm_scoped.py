"""vLLM 0.26.0 scheduler bridge for a local scoped-prefix fixture."""

from __future__ import annotations

import json
import os
from functools import partial
from pathlib import Path

import vllm
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import hash_block_tokens
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_offload.base import make_offload_key
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
from vllm.v1.kv_offload.tiering.fs.manager import FileSystemTierManager
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

from .scoped_admission import NamespacePlan, ScopedAdmission


def _hash_pending(block_tokens, hash_fn, plan, request):
    cursor = len(request.block_hashes) * block_tokens
    parent = request.block_hashes[-1] if request.block_hashes else None
    new_hashes = []
    while cursor + block_tokens <= request.num_tokens:
        parent = hash_block_tokens(
            hash_fn, parent, request.all_token_ids[cursor:cursor + block_tokens],
            plan.at_block_start(cursor),
        )
        new_hashes.append(parent)
        cursor += block_tokens
    return new_hashes


def apply_namespace(request, block_tokens: int, hash_fn, plan: NamespacePlan) -> None:
    """Replace provisional hashes before the first scheduler/connector lookup."""
    if (
        request.num_computed_tokens or request.output_token_ids or request.resumable
        or request.prompt_token_ids is None or request.cache_salt or request.mm_features
        or request.lora_request is not None or request.prompt_embeds is not None
    ):
        raise ValueError("scope fixture needs a fresh token-only request without client salt or adapters")
    request._block_hasher = partial(_hash_pending, block_tokens, hash_fn, plan)
    request.block_hashes.clear()
    request.update_block_hashes()


class _Observation:
    def __init__(self, authority: ScopedAdmission):
        self._authority = authority
        self._path = Path(os.environ["KVSEC_SCOPE_TRACE"])

    def record(self, event: str, req_id: str, keys, **fields) -> None:
        data = {
            "event": event, "request": req_id,
            "blocks": [self._authority.alias_block(bytes(key)) for key in keys],
            **fields,
        }
        with self._path.open("a") as output:
            output.write(json.dumps(data, separators=(",", ":")) + "\n")


def _fixture_authority() -> ScopedAdmission:
    return ScopedAdmission(Path(os.environ["KVSEC_SCOPE_AUTHORITY"]))


class ScopedPrefixScheduler(Scheduler):
    """Rehash authorized fixture requests before they reach cache admission."""

    def __init__(self, vllm_config, kv_cache_config, structured_output_manager, block_size,
                 hash_block_size=None, **kwargs):
        super().__init__(
            vllm_config, kv_cache_config, structured_output_manager, block_size,
            hash_block_size=hash_block_size, **kwargs,
        )
        if (
            len(kv_cache_config.kv_cache_groups) != 1 or block_size != hash_block_size
            or vllm_config.parallel_config.tensor_parallel_size != 1
            or vllm_config.parallel_config.pipeline_parallel_size != 1
            or vllm_config.parallel_config.data_parallel_size != 1
            or vllm_config.speculative_config is not None
        ):
            raise ValueError("scope fixture requires one single-rank KV group on one hash grid")
        self._scope_block_tokens = block_size
        self._scope_hash_fn = get_hash_fn_by_name(vllm_config.cache_config.prefix_caching_hash_algo)
        self._scope_authority = _fixture_authority()
        self._scope_observation = _Observation(self._scope_authority)

    def add_request(self, request):
        plan = self._scope_authority.verify(
            request.kv_transfer_params or {}, request.all_token_ids, self._scope_block_tokens,
        )
        apply_namespace(request, self._scope_block_tokens, self._scope_hash_fn, plan)
        self._scope_observation.record(
            "admission", request.request_id,
            [make_offload_key(key, 0) for key in request.block_hashes],
            shared_tokens=plan.shared_tokens,
        )
        super().add_request(request)


class ObservedScopedFileTier(FileSystemTierManager):
    """Stock plaintext FS tier with per-request successful job observations."""

    def __init__(self, offloading_spec, primary_kv_view, tier_type, **kwargs):
        super().__init__(offloading_spec, primary_kv_view, tier_type, **kwargs)
        if offloading_spec.blocks_per_chunk != 1:
            raise ValueError("scope fixture needs one hash block per disk chunk")
        self._scope_observation = _Observation(_fixture_authority())
        self._observed_jobs = {}

    def submit_load(self, job_metadata):
        super().submit_load(job_metadata)
        self._observed_jobs[job_metadata.job_id] = ("load", job_metadata)

    def submit_store(self, job_metadata):
        super().submit_store(job_metadata)
        self._observed_jobs[job_metadata.job_id] = ("store", job_metadata)

    def get_finished_jobs(self):
        for result in super().get_finished_jobs():
            operation, job = self._observed_jobs.pop(result.job_id)
            self._scope_observation.record(
                f"fs_{operation}_completed", job.req_context.req_id, job.keys,
                success=result.success, job_id=result.job_id,
            )
            yield result


if vllm.__version__ != "0.26.0":
    raise RuntimeError(f"Scoped prefix fixture expects vLLM 0.26.0, found {vllm.__version__}")

SecondaryTierFactory.register_tier("kvsec-scoped-fs", __name__, "ObservedScopedFileTier")


class ScopedFileSpec(TieringOffloadingSpec):
    """Expose the traced stock filesystem tier through the project's plugin."""
