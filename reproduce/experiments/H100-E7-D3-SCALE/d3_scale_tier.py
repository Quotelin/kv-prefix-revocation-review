"""vLLM D3 tier using a bounded append-only trusted catalog."""

from pathlib import Path
from time import monotonic_ns

from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory

from kvsec.convergent_batch import BatchedConvergentStore
from kvsec.vllm_convergent import ConvergentTier, ConvergentTierSpec
from kvsec.vllm_scoped_store import _SOURCE_FIELD


class BatchedConvergentTier(ConvergentTier):
    def __init__(self, offloading_spec, primary_kv_view, tier_type, *,
                 cache_root: str, trust_root: str, model_fingerprint: str):
        super().__init__(
            offloading_spec, primary_kv_view, tier_type, cache_root=cache_root,
            trust_root=trust_root, model_fingerprint=model_fingerprint,
        )
        self._storage = BatchedConvergentStore(Path(cache_root), Path(trust_root), model_fingerprint)

    def _write(self, metadata):
        start = monotonic_ns()
        transfer, scopes = self._transfer(metadata)
        published = self._storage.store_batch(
            zip(transfer.keys, scopes, transfer.views(self._primary_kv_view), strict=True),
            metadata.req_context.kv_transfer_params[_SOURCE_FIELD],
        )
        return {
            "new_token_records": [row.new_record for row in published],
            "new_objects": [bool(row.write_bytes) for row in published],
            "application_write_bytes": [row.write_bytes for row in published],
            "slot_kinds": [scope.kind for scope in scopes],
            "object_aliases": self._object_aliases([row.reference for row in published]),
            "job_start_ns": start, "job_finish_ns": monotonic_ns(),
        }


SecondaryTierFactory.register_tier("kvsec-d3-scale", __name__, "BatchedConvergentTier")


class D3ScaleTierSpec(ConvergentTierSpec):
    """Reuse D3's slot layout and verify buffered immutable objects."""
