"""Timing and warm-up controls for the existing authenticated E7 block tier."""

import os
from pathlib import Path
from time import monotonic_ns

from vllm.v1.kv_offload.tiering.base import JobResult
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

from .e7_campaign_authority import CampaignAuthority
from .vllm_scoped import _Observation
from .vllm_scoped_store import AuthenticatedScopedTier, _SOURCE_FIELD
from .vllm_support_scoped import SupportScopedScheduler


class _TimedObservation(_Observation):
    def record(self, event, req_id, keys, **fields):
        super().record(event, req_id, keys, observed_ns=monotonic_ns(), **fields)


class CampaignScheduler(SupportScopedScheduler):
    """Use one pinned engine for the two independently admitted case pairs."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        authority = CampaignAuthority(Path(os.environ["KVSEC_SCOPE_AUTHORITY"]))
        self._scope_authority = authority
        self._scope_observation = _TimedObservation(authority)


class CampaignObservedTier(AuthenticatedScopedTier):
    """Use the existing per-block path and record measured job intervals."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        authority = CampaignAuthority(Path(os.environ["KVSEC_SCOPE_AUTHORITY"]))
        self._observation = _TimedObservation(authority)
        self._skipped_warmup = []

    def submit_store(self, job_metadata):
        fields = job_metadata.req_context.kv_transfer_params or {}
        if fields.get(_SOURCE_FIELD) == "model-warmup":
            # This explicit fixture-only bypass releases the reserved CPU slot
            # without admitting a disk object or recording an object store.
            self._skipped_warmup.append(JobResult(job_metadata.job_id, True))
        else:
            super().submit_store(job_metadata)

    def get_finished_jobs(self):
        skipped, self._skipped_warmup = self._skipped_warmup, []
        return skipped + super().get_finished_jobs()

    def has_pending_work(self):
        return bool(self._skipped_warmup) or super().has_pending_work()

    def _write(self, metadata):
        start = monotonic_ns()
        observation = super()._write(metadata)
        finish = monotonic_ns()
        sizes = [
            self._storage.reference(key, self._scope(key, metadata.req_context)).object_bytes
            if new else 0
            for key, new in zip(metadata.keys, observation["new_objects"], strict=True)
        ]
        return {**observation, "application_write_bytes": sizes,
                "job_start_ns": start, "job_finish_ns": finish}

    def _read(self, metadata):
        start = monotonic_ns()
        observation = super()._read(metadata)
        finish = monotonic_ns()
        sizes = [self._storage.reference(key, self._scope(key, metadata.req_context)).object_bytes
                 for key in metadata.keys]
        return {**observation, "application_read_bytes": sizes,
                "job_start_ns": start, "job_finish_ns": finish}


SecondaryTierFactory.register_tier("kvsec-e7-campaign", __name__, "CampaignObservedTier")


class CampaignTierSpec(TieringOffloadingSpec):
    """Shared disk implementation for all three experimental policies."""
