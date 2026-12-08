"""Timestamp stock filesystem availability and managed durable publication."""

import json
import os
from pathlib import Path
from threading import Lock, get_native_id
from time import perf_counter_ns, process_time_ns, thread_time_ns

from vllm.v1.kv_offload.base import get_offload_group_idx
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
from vllm.v1.kv_offload.tiering.fs.manager import FileSystemTierManager
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

from kvsec.session_storage import SessionStorage
from kvsec.vllm_managed import ManagedCheckpointTier

_TRACE_LOCK = Lock()


def event(trace, name, scope, **fields):
    payload = {
        "event": name, "scope": scope, "monotonic_ns": perf_counter_ns(),
        "process_cpu_ns": process_time_ns(), "thread_cpu_ns": thread_time_ns(),
        "pid": os.getpid(), "tid": get_native_id(), **fields,
    }
    line = json.dumps(payload, separators=(",", ":")) + "\n"
    with _TRACE_LOCK, Path(trace).open("a", encoding="utf-8") as output:
        output.write(line)


class StockLifecycleTier(FileSystemTierManager):
    def __init__(self, *args, trace_path, **kwargs):
        super().__init__(*args, **kwargs)
        self.trace_path = trace_path
        self.pending = {}

    def submit_store(self, metadata):
        params = metadata.req_context.kv_transfer_params or {}
        scope = params.get("lifecycle_scope")
        if scope:
            keys = [key.hex() for key in metadata.keys]
            groups = sorted({get_offload_group_idx(key) for key in metadata.keys})
            self.pending[metadata.job_id] = (scope, keys, groups)
            event(self.trace_path, "store_submitted", scope, block_count=len(keys))
        super().submit_store(metadata)

    def get_finished_jobs(self):
        jobs = super().get_finished_jobs()
        for job in jobs:
            data = self.pending.pop(job.job_id, None)
            if data:
                scope, keys, groups = data
                event(
                    self.trace_path, "stock_blocks_available", scope,
                    keys=keys, groups=groups, success=job.success,
                    logical_bytes=len(keys) * self._block_size,
                )
        return jobs


class TimedSnapshotStorage(SessionStorage):
    def __init__(self, original, trace_path):
        super().__init__(original.root, original.model_id, original.keystore)
        self.trace_path = trace_path

    def _publish(self, session_id, chunks, snapshot_id, generation):
        event(self.trace_path, "managed_publish_begin", session_id, generation=generation)
        result = super()._publish(session_id, chunks, snapshot_id, generation)
        event(
            self.trace_path, "managed_durable_payload", session_id,
            generation=generation, logical_bytes=result[0],
        )
        return result


class ManagedLifecycleTier(ManagedCheckpointTier):
    def __init__(self, *args, trace_path, **kwargs):
        super().__init__(*args, **kwargs)
        self.trace_path = trace_path
        self._storage = TimedSnapshotStorage(self._storage, trace_path)

    def submit_store(self, metadata):
        if metadata.req_context.req_id == self._checkpoint_request:
            event(self.trace_path, "store_submitted", self._session, block_count=len(metadata.keys))
        super().submit_store(metadata)

    def _save_complete(self, blocks):
        event(
            self.trace_path, "managed_capture_ready", self._session,
            block_count=len(blocks), groups=sorted({get_offload_group_idx(key) for key in blocks}),
        )
        super()._save_complete(blocks)
        event(self.trace_path, "managed_reference_available", self._session)


SecondaryTierFactory.register_tier("kvsec-stock-lifecycle", __name__, "StockLifecycleTier")
SecondaryTierFactory.register_tier("kvsec-managed-lifecycle", __name__, "ManagedLifecycleTier")


class LifecycleSpec(TieringOffloadingSpec):
    """Register the two locally instrumented offload modes."""
