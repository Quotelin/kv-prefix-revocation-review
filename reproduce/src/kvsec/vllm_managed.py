"""Version-pinned secondary tier for a managed local vLLM checkpoint fixture."""

from __future__ import annotations

import json
import logging
import os
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import asdict
from hashlib import sha256
from hmac import compare_digest, digest
from pathlib import Path
from uuid import UUID

import vllm
from vllm.v1.kv_offload.base import LookupResult, OffloadPolicy
from vllm.v1.kv_offload.tiering.base import JobResult, RequestOffloadingContext, SecondaryTierManager
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

from .session_crypto import IntegrityError, KeyStore, write_private_file
from .session_storage import SessionReference, SessionStorage
from .slot_transfer import SlotTransfer, load_into_slots, save_from_slots

_TIER = "kvsec-managed-fixture"
_LOGGER = logging.getLogger(__name__)


def admission_fields(trust_root: Path, session_id: str) -> tuple[str, str]:
    """Derive admission and prefix namespace values for the trusted local driver."""
    secret = (trust_root / "authority").read_bytes()
    scope = session_id.encode()
    return (
        digest(secret, b"admission\x00" + scope, sha256).hex(),
        digest(secret, b"prefix namespace\x00" + scope, sha256).hex(),
    )


def read_checkpoint(trust_root: Path) -> tuple[SessionReference, frozenset[bytes]]:
    record = json.loads((trust_root / "checkpoint.json").read_text())
    reference = record["reference"]
    reference["snapshot_id"] = UUID(reference["snapshot_id"])
    reference["key_anchor"] = bytes.fromhex(reference["key_anchor"])
    return SessionReference(**reference), frozenset(bytes.fromhex(key) for key in record["keys"])


class ManagedCheckpointTier(SecondaryTierManager):
    """Capture or promote a complete checkpoint for one authorized fixture session."""

    def __init__(
        self,
        offloading_spec,
        primary_kv_view: memoryview,
        tier_type: str,
        *,
        cache_root: str,
        trust_root: str,
        model_identity: str,
        session_id: str,
        phase: str,
        expected_blocks: int,
    ):
        super().__init__(offloading_spec, primary_kv_view, tier_type)
        if phase not in {"checkpoint", "resume"} or expected_blocks <= 0:
            raise ValueError("managed fixture requires one checkpoint or resume phase")
        if offloading_spec.blocks_per_chunk != 1 or primary_kv_view.strides is None:
            raise ValueError("managed fixture requires contiguous single-block CPU slots")
        self._cache_root = Path(cache_root).resolve()
        self._trust_root = Path(trust_root).resolve()
        trust_status = self._trust_root.stat()
        if trust_status.st_uid != os.geteuid() or trust_status.st_mode & 0o077:
            raise ValueError("managed fixture state must be in an owner-only directory")
        if self._cache_root == self._trust_root or (
            self._cache_root in self._trust_root.parents or self._trust_root in self._cache_root.parents
        ):
            raise ValueError("trusted state and cache directories must be separate")
        keys = KeyStore(self._trust_root / "mirrors", master_key=(self._trust_root / "master").read_bytes())
        self._storage = SessionStorage(self._cache_root, model_identity, keys)
        self._session = session_id
        self._admission = admission_fields(self._trust_root, session_id)[0].encode()
        self._phase = phase
        self._expected_blocks = expected_blocks
        self._block_bytes = primary_kv_view.strides[0]
        self._reference, self._keys = (
            read_checkpoint(self._trust_root) if phase == "resume" else (None, frozenset())
        )
        if phase == "resume" and len(self._keys) != expected_blocks:
            raise ValueError("trusted checkpoint inventory does not match the expected complete session")
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._jobs: dict[int, tuple[Future, bool]] = {}
        self._ready: list[JobResult] = []
        self._captured: dict[bytes, bytes] = {}
        self._checkpoint_request: str | None = None
        self._checkpoint_requested = False
        self._checkpoint_failed = False
        self._commit: Future | None = None
        self._promoted_blocks = 0

    def _authorized(self, req_context) -> bool:
        value = (req_context.kv_transfer_params or {}).get("kvsec_admission")
        return isinstance(value, str) and compare_digest(value.encode(), self._admission)

    def on_new_request(self, req_context) -> RequestOffloadingContext:
        if self._phase == "checkpoint" and self._authorized(req_context):
            if self._checkpoint_request is None:
                self._checkpoint_request = req_context.req_id
            if req_context.req_id == self._checkpoint_request:
                return RequestOffloadingContext(policy=OffloadPolicy.REQUEST_LEVEL)
        return RequestOffloadingContext()

    def on_request_finished(self, req_context) -> None:
        if req_context.req_id == self._checkpoint_request:
            self._checkpoint_requested = True
            self._maybe_commit()

    def lookup(self, key, req_context) -> LookupResult:
        if self._phase == "resume" and key in self._keys and self._authorized(req_context):
            return LookupResult.HIT
        return LookupResult.MISS

    def _capture(self, transfer: SlotTransfer) -> dict[bytes, bytes]:
        views = transfer.views(self._primary_kv_view)
        return dict(zip(transfer.keys, (bytes(view) for view in views), strict=True))

    def _promote(self, transfer: SlotTransfer) -> None:
        load_into_slots(
            self._storage, self._session, self._primary_kv_view, transfer, reference=self._reference
        )
        self._promoted_blocks += len(transfer.keys)
        write_private_file(self._trust_root / "promoted-blocks", str(self._promoted_blocks).encode())

    def submit_store(self, metadata) -> None:
        if self._phase != "checkpoint" or metadata.req_context.req_id != self._checkpoint_request:
            self._ready.append(JobResult(metadata.job_id, True))
            return
        transfer = SlotTransfer.from_vectors(metadata.keys, metadata.block_ids, self._block_bytes)
        self._jobs[metadata.job_id] = (self._pool.submit(self._capture, transfer), False)

    def submit_load(self, metadata) -> None:
        if self._phase != "resume" or not self._authorized(metadata.req_context):
            self._ready.append(JobResult(metadata.job_id, False))
            return
        transfer = SlotTransfer.from_vectors(metadata.keys, metadata.block_ids, self._block_bytes)
        self._jobs[metadata.job_id] = (self._pool.submit(self._promote, transfer), True)

    def _save_complete(self, blocks: dict[bytes, bytes]) -> None:
        keys = sorted(blocks)
        primary = memoryview(b"".join(blocks[key] for key in keys))
        transfer = SlotTransfer.from_vectors(keys, range(len(keys)), self._block_bytes)
        reference = save_from_slots(self._storage, self._session, primary, transfer)
        record = asdict(reference)
        record["snapshot_id"] = str(reference.snapshot_id)
        record["key_anchor"] = reference.key_anchor.hex()
        write_private_file(
            self._trust_root / "checkpoint.json",
            json.dumps({"reference": record, "keys": [key.hex() for key in keys]}).encode(),
        )

    def _maybe_commit(self) -> None:
        if not self._checkpoint_requested or self._jobs or self._commit is not None:
            return
        self._checkpoint_requested = False
        if self._checkpoint_failed or len(self._captured) != self._expected_blocks:
            _LOGGER.error(
                "Managed checkpoint captured %d blocks, expected %d",
                len(self._captured), self._expected_blocks,
            )
            self._captured.clear()
            return
        blocks, self._captured = self._captured, {}
        self._commit = self._pool.submit(self._save_complete, blocks)

    def get_finished_jobs(self) -> list[JobResult]:
        ready, self._ready = self._ready, []
        for job_id, (future, promotion) in list(self._jobs.items()):
            if not future.done():
                continue
            del self._jobs[job_id]
            try:
                result = future.result()
                if not promotion:
                    self._captured.update(result)
                ready.append(JobResult(job_id, True))
            except (IntegrityError, OSError, ValueError, KeyError, RuntimeError) as error:
                self._checkpoint_failed |= not promotion
                _LOGGER.error("Managed transfer failed: %s", error)
                ready.append(JobResult(job_id, False))
        self._maybe_commit()
        if self._commit is not None and self._commit.done():
            try:
                self._commit.result()
            finally:
                self._commit = None
        return ready

    def has_pending_work(self) -> bool:
        return bool(self._jobs or self._ready or self._checkpoint_requested or self._commit)

    def drain_jobs(self) -> None:
        wait([future for future, _ in self._jobs.values()])
        if self._commit is not None:
            self._commit.result()

    def shutdown(self) -> None:
        self._pool.shutdown()


if vllm.__version__ != "0.26.0":
    raise RuntimeError(f"Managed checkpoint fixture expects vLLM 0.26.0, found {vllm.__version__}")

SecondaryTierFactory.register_tier(_TIER, __name__, "ManagedCheckpointTier")


class ManagedCheckpointSpec(TieringOffloadingSpec):
    """Project-local spec entry point registering the authorized checkpoint tier."""
