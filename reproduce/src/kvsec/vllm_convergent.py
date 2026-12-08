"""Bounded vLLM D3 integration using a trusted prior-writer content index."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_offload.base import make_offload_key
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

from .convergent_store import ConvergentStore
from .scoped_admission import NamespacePlan, ScopedAdmission, _encode, _tokens_digest
from .session_crypto import write_private_file
from .vllm_e7_campaign import CampaignObservedTier, _TimedObservation
from .vllm_scoped import ScopedPrefixScheduler, apply_namespace
from .vllm_scoped_store import _SOURCE_FIELD, _TRANSFER_FIELD


@dataclass(frozen=True)
class _GlobalPlan(NamespacePlan):
    """No private namespace boundary in this D3 design."""

    def at_block_start(self, start_token: int):
        return ("kvsec-d3-prefix-v1", self.shared_namespace) if start_token == 0 else None


class ConvergentAuthority(ScopedAdmission):
    """Authorize access to the model-scoped logical index for active fixture sessions."""

    @classmethod
    def setup(cls, root, *, model, block_tokens, sessions, authority_key):
        if block_tokens <= 0 or not model or len(authority_key) != 32:
            raise ValueError("invalid D3 authority")
        write_private_file(root / "authority", authority_key)
        write_private_file(root / "policy.json", _encode({
            "policy": "D3", "model": model, "block_tokens": block_tokens,
            "sessions": {name: {"active": True, "generation": 1} for name in sessions},
        }))
        return cls(root)

    def _derive(self, session, prompt_tokens):
        state = self._state()
        person = state["sessions"].get(session)
        if person is None or not person["active"]:
            raise PermissionError("inactive or unknown fixture session")
        geometry = state["block_tokens"]
        namespace = self._mac("d3-model-token-index", [state["model"], geometry])
        plan = _GlobalPlan(len(prompt_tokens) // geometry * geometry, namespace, namespace)
        ticket = self._mac("d3-admission", [
            session, person["generation"], namespace, _tokens_digest(prompt_tokens),
        ])
        return geometry, plan, ticket


class ConvergentScheduler(ScopedPrefixScheduler):
    """Hash compatible admitted token prefixes and authorize the logical lookup."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._scope_authority = ConvergentAuthority(Path(os.environ["KVSEC_SCOPE_AUTHORITY"]))
        self._scope_observation = _TimedObservation(self._scope_authority)

    def add_request(self, request):
        fields = request.kv_transfer_params or {}
        plan = self._scope_authority.verify(fields, request.all_token_ids, self._scope_block_tokens)
        apply_namespace(request, self._scope_block_tokens, self._scope_hash_fn, plan)
        keys = [make_offload_key(block, 0) for block in request.block_hashes]
        scope = ("shared", plan.shared_namespace)
        table = {key.hex(): scope for key in keys}
        request.kv_transfer_params = {
            _TRANSFER_FIELD: table,
            _SOURCE_FIELD: fields["kvsec_scope_ticket"]["session"],
        }

        base_hasher = request._block_hasher

        def project_decode(current):
            generated_hashes = base_hasher(current)
            for block in generated_hashes:
                table[make_offload_key(block, 0).hex()] = scope
            return generated_hashes

        request._block_hasher = project_decode
        self._scope_observation.record(
            "admission", request.request_id, keys, shared_tokens=plan.shared_tokens,
        )
        Scheduler.add_request(self, request)


class ConvergentTier(CampaignObservedTier):
    """Authenticate prior-writer D3 contents before vLLM CPU slot promotion."""

    def __init__(self, offloading_spec, primary_kv_view, tier_type, *,
                 cache_root: str, trust_root: str, model_fingerprint: str):
        super().__init__(
            offloading_spec, primary_kv_view, tier_type,
            cache_root=cache_root, trust_root=trust_root, model_fingerprint=model_fingerprint,
        )
        self._storage = ConvergentStore(Path(cache_root), Path(trust_root), model_fingerprint)
        self._authority = ConvergentAuthority(Path(trust_root))

    def _references(self, metadata):
        return [self._storage.reference(key, self._scope(key, metadata.req_context))
                for key in metadata.keys]

    def _object_aliases(self, references):
        return [self._authority.alias_block(b"d3-object\x00" + ref.address) for ref in references]

    def _write(self, metadata):
        previous = self._references(metadata)
        result = super()._write(metadata)
        references = self._references(metadata)
        return {
            **result,
            "new_token_records": [record is None for record in previous],
            "object_aliases": self._object_aliases(references),
        }

    def _read(self, metadata):
        result = super()._read(metadata)
        references = self._references(metadata)
        return {
            **result,
            "object_aliases": self._object_aliases(references),
            "verified_physical_sources": [ref.physical_source for ref in references],
        }


SecondaryTierFactory.register_tier("kvsec-convergent", __name__, "ConvergentTier")


class ConvergentTierSpec(TieringOffloadingSpec):
    """D3 reference mode with prior writer records and global content objects."""
