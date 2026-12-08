"""Batch the trusted catalog for the large sequential E7 fixture."""

from dataclasses import asdict
from hashlib import sha256
from time import monotonic_ns

from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory

from kvsec.scoped_store import ScopedObjectStore, SlotReference
from kvsec.session_crypto import IntegrityError
from kvsec.vllm_e7_campaign import CampaignObservedTier, CampaignTierSpec
from kvsec.vllm_scoped_store import _SOURCE_FIELD


class BatchedScopedObjectStore(ScopedObjectStore):
    """Reuse durable per-object writes and commit one trusted index per transfer."""

    def store_batch(self, entries, source):
        with self._lock:
            references = self._state["references"].copy()
            sizes = []
            for key, scope, view in entries:
                if self.reference(key, scope) is not None:
                    sizes.append(0)
                    continue
                if key.hex() in references:
                    raise IntegrityError("slot identity already bound in this catalog")
                payload = bytes(view)
                owner = scope.owner
                blob = payload if owner is None else self._sealer(key, owner).seal_chunk(owner, 0, 1, payload)
                reference = SlotReference(scope, source, len(blob), len(payload), sha256(blob).hexdigest())
                self._publish(self._path(key), blob)
                references[key.hex()] = asdict(reference)
                sizes.append(len(blob))
            if any(sizes):
                self._publish_state({**self._state, "references": references})
            return sizes


class ScaleObservedTier(CampaignObservedTier):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        previous = self._storage
        self._storage = BatchedScopedObjectStore(previous.root, previous.trust, previous.model_fingerprint)

    def _write(self, metadata):
        start = monotonic_ns()
        transfer, scopes = self._transfer(metadata)
        entries = zip(transfer.keys, scopes, transfer.views(self._primary_kv_view), strict=True)
        sizes = self._storage.store_batch(entries, metadata.req_context.kv_transfer_params[_SOURCE_FIELD])
        return {
            "new_objects": [bool(size) for size in sizes],
            "slot_kinds": [scope.kind for scope in scopes],
            "application_write_bytes": sizes,
            "job_start_ns": start, "job_finish_ns": monotonic_ns(),
        }


SecondaryTierFactory.register_tier("kvsec-e7-scale", __name__, "ScaleObservedTier")


class ScaleTierSpec(CampaignTierSpec):
    """Project-local entry point retaining the campaign's scoped scheduler."""
