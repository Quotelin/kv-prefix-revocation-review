"""Instrument published checkpoints in the pinned vLLM secondary tiers."""
import os
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter_ns

from vllm.v1.kv_offload.base import get_offload_group_idx
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
from vllm.v1.kv_offload.tiering.fs.manager import FileSystemTierManager
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

from kvsec.session_storage import SessionStorage
from kvsec.vllm_managed import ManagedCheckpointTier
from lifecycle_tiers import event

SCOPE = "publication_scope"


def sync_path(path, directory=False):
    fd = os.open(path, os.O_RDONLY | (os.O_DIRECTORY if directory else 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class NativePublicationTier(FileSystemTierManager):
    """Keep the upstream write path and optionally sync the finished files."""

    def __init__(self, *args, root_dir, trace_path, expected_blocks, durable, **kwargs):
        super().__init__(*args, root_dir=root_dir, **kwargs)
        self.root = Path(root_dir)
        self.trace = trace_path
        self.expected = expected_blocks
        self.durable = durable
        self.starts = {}
        self.pending = {}
        self.completed = {}

    def submit_store(self, metadata):
        scope = (metadata.req_context.kv_transfer_params or {}).get(SCOPE)
        if scope:
            self.starts.setdefault(scope, perf_counter_ns())
            self.pending[metadata.job_id] = (scope, tuple(metadata.keys))
        super().submit_store(metadata)

    def get_finished_jobs(self):
        jobs = super().get_finished_jobs()
        for job in jobs:
            pending = self.pending.pop(job.job_id, None)
            if pending is None:
                continue
            scope, keys = pending
            completed = self.completed.setdefault(scope, set())
            if not job.success or len(set(keys)) != len(keys) or completed.intersection(keys):
                raise RuntimeError(f"invalid native checkpoint completion for {scope}")
            completed.update(keys)
            if len(completed) > self.expected or {get_offload_group_idx(key) for key in completed} != {0}:
                raise RuntimeError(f"unexpected native checkpoint geometry for {scope}")
            if len(completed) < self.expected:
                continue
            paths = sorted(Path(self.file_mapper.get_file_name(key)) for key in completed)
            native_ready = perf_counter_ns()
            payload_ns = dir_ns = 0
            if self.durable:
                for path in paths:
                    if not path.is_relative_to(self.root):
                        raise RuntimeError("native file path escaped the checkpoint root")
                start = perf_counter_ns()
                for path in paths:
                    sync_path(path)
                payload_end = perf_counter_ns()
                directories = {parent for path in paths for parent in path.parents
                               if parent.is_relative_to(self.root)}
                for directory in sorted(directories, key=lambda path: (-len(path.parts), str(path))):
                    sync_path(directory, directory=True)
                payload_ns = payload_end - start
                dir_ns = perf_counter_ns() - payload_end
            end = perf_counter_ns()
            event(self.trace, "publication_complete", scope, start_ns=self.starts[scope], end_ns=end,
                  expected_blocks=len(completed), logical_bytes=self.expected * self._block_size,
                  native_files=[str(path.relative_to(self.root)) for path in paths],
                  native_available_ns=native_ready, native_payload_fsync_ns=payload_ns,
                  native_directory_sync_ns=dir_ns)
        return jobs


class TimedPublicationStorage(SessionStorage):
    """Time the existing snapshot writer without modifying its I/O sequence."""

    def __init__(self, original):
        super().__init__(original.root, original.model_id, original.keystore)
        self.save_start = None
        self.publish_start = None
        self.publish_end = None
        self.stages = []
        self.file_bytes = None

    def save(self, *args, **kwargs):
        self.save_start = perf_counter_ns()
        return super().save(*args, **kwargs)

    def _publish(self, *args, **kwargs):
        self.publish_start = perf_counter_ns()
        output = super()._publish(*args, **kwargs)
        self.publish_end = perf_counter_ns()
        self.file_bytes = output[0]
        return output

    @contextmanager
    def _publication_stage(self, stage):
        start = perf_counter_ns()
        yield
        self.stages.append((stage, start, perf_counter_ns()))


class ProtectedPublicationTier(ManagedCheckpointTier):
    """Observe the full managed publication including the trusted reference."""

    def __init__(self, *args, trace_path, **kwargs):
        super().__init__(*args, **kwargs)
        self.trace = trace_path
        self.started = None
        self.ready = None
        self._storage = TimedPublicationStorage(self._storage)

    def submit_store(self, metadata):
        if metadata.req_context.req_id == self._checkpoint_request and self.started is None:
            self.started = perf_counter_ns()
        super().submit_store(metadata)

    def _save_complete(self, blocks):
        if self.started is None or {get_offload_group_idx(key) for key in blocks} != {0}:
            raise RuntimeError("a complete protected checkpoint needs traced group-zero blocks")
        super()._save_complete(blocks)
        store = self._storage
        self.ready = dict(expected_blocks=len(blocks), logical_bytes=store.file_bytes,
                          save_start_ns=store.save_start, publish_start_ns=store.publish_start,
                          publish_end_ns=store.publish_end, reference_end_ns=perf_counter_ns(), stages=store.stages)

    def get_finished_jobs(self):
        jobs = super().get_finished_jobs()
        if self._commit is None and self.ready is not None:
            event(self.trace, "publication_complete", self._session, start_ns=self.started,
                  end_ns=perf_counter_ns(), **self.ready)
            self.ready = None
        return jobs


SecondaryTierFactory.register_tier("kvsec-e5b-native", __name__, "NativePublicationTier")
SecondaryTierFactory.register_tier("kvsec-e5b-protected", __name__, "ProtectedPublicationTier")


class PublicationSpec(TieringOffloadingSpec):
    """Use the pinned normal offloading connector for all publication modes."""
