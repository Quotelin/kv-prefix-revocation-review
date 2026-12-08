"""Instrument controlled refusal at the lookup and authenticated-read boundaries."""

import os

from vllm.v1.kv_offload.base import LookupResult
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory

from kvsec.session_crypto import IntegrityError
from kvsec.vllm_e7_campaign import CampaignScheduler
from kvsec.vllm_scoped_store import _SOURCE_FIELD
from scale_tier import ScaleObservedTier, ScaleTierSpec


class RejectionScheduler(CampaignScheduler):
    def add_request(self, request):
        try:
            super().add_request(request)
        except PermissionError:
            self._scope_observation.record("authority_rejected", request.request_id, ())
            raise


class RejectionTier(ScaleObservedTier):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.phase = os.environ["KVSEC_REJECTION_PHASE"]
        self.rejected_loads = set()

    def lookup(self, key, req_context):
        result = super().lookup(key, req_context)
        if result != LookupResult.HIT or (req_context.kv_transfer_params or {}).get(_SOURCE_FIELD) != "target":
            return result
        if self.phase == "deny-lookup":
            self._observation.record("lookup_refused", req_context.req_id, (key,))
            return LookupResult.MISS
        if req_context.req_id in self.rejected_loads:
            self._observation.record("retry_lookup_miss", req_context.req_id, (key,))
            return LookupResult.MISS
        return result

    def _read(self, metadata):
        fields = metadata.req_context.kv_transfer_params or {}
        if self.phase == "deny-read" and fields.get(_SOURCE_FIELD) == "target":
            self.rejected_loads.add(metadata.req_context.req_id)
            self._observation.record("authenticated_read_refused", metadata.req_context.req_id, metadata.keys,
                                     job_id=metadata.job_id)
            raise IntegrityError("fixture verifier rejection before any slot write")
        return super()._read(metadata)


SecondaryTierFactory.register_tier("kvsec-engine-rejection", __name__, "RejectionTier")


class RejectionTierSpec(ScaleTierSpec):
    """Expose the experiment-only tier through the upstream connector."""
