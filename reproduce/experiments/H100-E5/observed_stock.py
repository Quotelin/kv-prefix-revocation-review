"""Observe completed vLLM stock filesystem jobs without changing their I/O."""

import json
from pathlib import Path

from vllm.v1.kv_offload.base import get_offload_group_idx
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
from vllm.v1.kv_offload.tiering.fs.manager import FileSystemTierManager
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec


class ObservedStockTier(FileSystemTierManager):
    def __init__(self, *args, observation_path, **kwargs):
        super().__init__(*args, **kwargs)
        self.observation_path = Path(observation_path)
        self.pending_loads = {}
        self.completed_loads = {}

    def submit_load(self, metadata):
        request = metadata.req_context.kv_transfer_params or {}
        self.pending_loads[metadata.job_id] = (
            request.get("kvsec_observation", metadata.req_context.req_id), len(metadata.keys),
            {get_offload_group_idx(key) for key in metadata.keys},
        )
        super().submit_load(metadata)

    def get_finished_jobs(self):
        jobs = super().get_finished_jobs()
        for job in jobs:
            record = self.pending_loads.pop(job.job_id, None)
            if record is not None:
                request_id, count, groups = record
                observation = self.completed_loads.setdefault(
                    request_id, {"promoted_blocks": 0, "failed_blocks": 0, "groups": []}
                )
                counter = "promoted_blocks" if job.success else "failed_blocks"
                observation[counter] += count
                observation["groups"] = sorted(groups.union(observation["groups"]))
        return jobs

    def shutdown(self):
        super().shutdown()
        self.observation_path.write_text(json.dumps(self.completed_loads, indent=2) + "\n")


SecondaryTierFactory.register_tier("kvsec-observed-fs", __name__, "ObservedStockTier")


class ObservedStockSpec(TieringOffloadingSpec):
    """Load the stock I/O implementation with promotion accounting."""
