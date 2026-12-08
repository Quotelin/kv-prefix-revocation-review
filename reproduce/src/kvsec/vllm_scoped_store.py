"""Version-pinned authenticated scoped-object tier for local vLLM fixtures."""

from __future__ import annotations

import logging
from concurrent.futures import Future, ThreadPoolExecutor, wait
from pathlib import Path

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_offload.base import LookupResult, make_offload_key
from vllm.v1.kv_offload.tiering.base import JobResult, RequestOffloadingContext, SecondaryTierManager
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

from .scoped_admission import NamespacePlan
from .scoped_store import ScopedObjectStore, SlotScope, read_into_slots
from .session_crypto import IntegrityError
from .slot_transfer import SlotTransfer
from .vllm_scoped import ScopedPrefixScheduler, _Observation, _fixture_authority, apply_namespace

_LOGGER = logging.getLogger(__name__)
_TRANSFER_FIELD = "kvsec_authenticated_slots"
_SOURCE_FIELD = "kvsec_fixture_source"


def shared_slot_scope(plan: NamespacePlan, policy: str) -> SlotScope:
    if plan.shared_namespace is None:
        raise ValueError("plan has no approved leading namespace")
    if policy == "D1":
        return SlotScope("public", None)
    return SlotScope("shared", plan.shared_namespace)


class AuthenticatedScopeScheduler(ScopedPrefixScheduler):
    """Attach scheduler-verified access scopes before connector admission."""

    def add_request(self, request):
        ticket = request.kv_transfer_params or {}
        plan = self._scope_authority.verify(ticket, request.all_token_ids, self._scope_block_tokens)
        apply_namespace(request, self._scope_block_tokens, self._scope_hash_fn, plan)
        keys = [make_offload_key(block, 0) for block in request.block_hashes]
        approved_blocks = plan.shared_tokens // self._scope_block_tokens
        policy = self._scope_authority._state()["policy"]
        leading = shared_slot_scope(plan, policy) if approved_blocks else None
        private = SlotScope("private", plan.private_namespace)
        # Replace all original transfer fields. Only this projection is visible to the tier.
        request.kv_transfer_params = {
            _TRANSFER_FIELD: {
                key.hex(): (leading.kind, leading.owner) if index < approved_blocks
                else (private.kind, private.owner)
                for index, key in enumerate(keys)
            },
            _SOURCE_FIELD: ticket["kvsec_scope_ticket"]["session"],
        }
        self._scope_observation.record("admission", request.request_id, keys,
                                       shared_tokens=plan.shared_tokens)
        Scheduler.add_request(self, request)


class AuthenticatedScopedTier(SecondaryTierManager):
    """Store and authenticate immutable scope-bound blocks off the scheduler thread."""

    def __init__(self, offloading_spec, primary_kv_view, tier_type, *,
                 cache_root: str, trust_root: str, model_fingerprint: str):
        super().__init__(offloading_spec, primary_kv_view, tier_type)
        if offloading_spec.blocks_per_chunk != 1 or primary_kv_view.strides is None:
            raise ValueError("authenticated scope fixture requires one block per contiguous CPU slot")
        self._storage = ScopedObjectStore(Path(cache_root), Path(trust_root), model_fingerprint)
        self._observation = _Observation(_fixture_authority())
        self._block_bytes = primary_kv_view.strides[0]
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._jobs: dict[int, tuple[Future, str, object]] = {}

    @staticmethod
    def _scope(key, req_context):
        value = (req_context.kv_transfer_params or {}).get(_TRANSFER_FIELD, {}).get(key.hex())
        return SlotScope(*value) if value is not None else None

    def lookup(self, key, req_context):
        scope = self._scope(key, req_context)
        if scope is not None and self._storage.reference(key, scope) is not None:
            return LookupResult.HIT
        return LookupResult.MISS

    def on_new_request(self, req_context):
        return RequestOffloadingContext()

    def _transfer(self, metadata):
        transfer = SlotTransfer.from_vectors(metadata.keys, metadata.block_ids, self._block_bytes)
        scopes = tuple(self._scope(key, metadata.req_context) for key in transfer.keys)
        if any(scope is None for scope in scopes):
            raise IntegrityError("scope annotation missing for a transferred slot")
        return transfer, scopes

    def _write(self, metadata):
        transfer, scopes = self._transfer(metadata)
        source = metadata.req_context.kv_transfer_params[_SOURCE_FIELD]
        published = [
            self._storage.store(key, scope, source, bytes(view))
            for key, scope, view in zip(transfer.keys, scopes, transfer.views(self._primary_kv_view), strict=True)
        ]
        return {"new_objects": published, "slot_kinds": [scope.kind for scope in scopes]}

    def _read(self, metadata):
        transfer, scopes = self._transfer(metadata)
        refs = read_into_slots(self._storage, self._primary_kv_view, transfer, scopes)
        return {
            "verified_sources": [ref.source for ref in refs],
            "slot_kinds": [ref.scope.kind for ref in refs],
            "integrity_verified": True,
        }

    def submit_store(self, job_metadata):
        self._jobs[job_metadata.job_id] = (self._executor.submit(self._write, job_metadata),
                                          "store", job_metadata)

    def submit_load(self, job_metadata):
        self._jobs[job_metadata.job_id] = (self._executor.submit(self._read, job_metadata),
                                          "load", job_metadata)

    def get_finished_jobs(self):
        completed = []
        for job_id, (future, direction, metadata) in list(self._jobs.items()):
            if not future.done():
                continue
            del self._jobs[job_id]
            try:
                evidence = future.result()
            except (IntegrityError, OSError, KeyError, ValueError, TypeError) as error:
                _LOGGER.error("Authenticated scoped disk operation failed: %s", type(error).__name__)
                self._observation.record(f"scoped_{direction}_completed", metadata.req_context.req_id,
                                         metadata.keys, success=False, job_id=job_id)
                completed.append(JobResult(job_id, False))
                continue
            self._observation.record(f"scoped_{direction}_completed", metadata.req_context.req_id,
                                     metadata.keys, success=True, job_id=job_id, **evidence)
            completed.append(JobResult(job_id, True))
        return completed

    def has_pending_work(self):
        return bool(self._jobs)

    def drain_jobs(self):
        wait([future for future, _, _ in self._jobs.values()])

    def shutdown(self):
        self._executor.shutdown()


SecondaryTierFactory.register_tier("kvsec-scoped-store", __name__, "AuthenticatedScopedTier")


class AuthenticatedScopedSpec(TieringOffloadingSpec):
    """Project-local engine entry point for the authenticated fixture tier."""
