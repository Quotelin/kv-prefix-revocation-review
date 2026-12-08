"""Engine-neutral persistence for complete encrypted KV session snapshots."""

from __future__ import annotations

import json
import os
import stat
import struct
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from hashlib import sha256
from hmac import compare_digest
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock
from typing import BinaryIO
from uuid import UUID, uuid4

from .session_crypto import MANIFEST_INDEX, IntegrityError, KeyStore, SessionSealer

_RECORD_LENGTH = struct.Struct(">Q")


@dataclass(frozen=True)
class SessionReference:
    """Commit state for the caller to retain outside the cache trust boundary."""

    snapshot_id: UUID
    generation: int
    key_anchor: bytes
    file_bytes: int
    max_record_bytes: int


class SessionStorage:
    """Read and write complete session snapshots within a cache directory.

    Use one active storage instance and a dedicated KeyStore for these
    sessions. The parent of the cache directory must be protected against
    directory replacement. The latest reference is kept in process memory.
    For process restart recovery,
    keep the reference in separately trusted state and use a recoverable
    KeyStore. A crash between mirror advancement and independent checkpointing
    can make the previous reference unusable. Hosts that lose the mirror or
    current reference fail closed. Revoke external references when deleting.
    """

    def __init__(self, root: Path, model_id: str, keystore: KeyStore):
        self.root = Path(root)
        self.model_id = model_id
        self.keystore = keystore
        self._references: dict[str, SessionReference] = {}
        self._lock = RLock()

    def _session_name(self, session_id: str) -> str:
        scope = json.dumps([self.model_id, session_id], separators=(",", ":"))
        return sha256(scope.encode()).hexdigest()

    def _snapshot_path(self, session_id: str, snapshot_id: UUID) -> Path:
        return self.root / f"{self._session_name(session_id)}-{snapshot_id.hex}.kvs"

    def _snapshot_sealer(self, snapshot_id: UUID) -> SessionSealer:
        scope = json.dumps(["kvsec.snapshot.v1", self.model_id, snapshot_id.hex], separators=(",", ":"))
        return SessionSealer(self.keystore, scope)

    def _publication_stage(self, _stage: str):
        """Allow timed storage adapters to observe individual publication operations."""
        return nullcontext()

    @staticmethod
    def _write_record(destination: BinaryIO, sealed: bytes) -> None:
        destination.write(_RECORD_LENGTH.pack(len(sealed)))
        destination.write(sealed)

    @staticmethod
    def _read_record(source: BinaryIO, reference: SessionReference) -> bytes:
        prefix = source.read(_RECORD_LENGTH.size)
        if len(prefix) != _RECORD_LENGTH.size:
            raise IntegrityError("snapshot record length missing")
        length = _RECORD_LENGTH.unpack(prefix)[0]
        if length > min(reference.max_record_bytes, reference.file_bytes - source.tell()):
            raise IntegrityError("snapshot record exceeds its bounds")
        sealed = source.read(length)
        if len(sealed) != length:
            raise IntegrityError("snapshot record truncated")
        return sealed

    def _publish(
        self, session_id: str, chunks: dict[int, bytes], snapshot_id: UUID, generation: int
    ) -> tuple[int, int]:
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        sealer = self._snapshot_sealer(snapshot_id)
        path = self._snapshot_path(session_id, snapshot_id)
        with NamedTemporaryFile(dir=self.root, delete=False) as destination:
            temporary = Path(destination.name)
            try:
                os.fchmod(destination.fileno(), 0o600)
                with self._publication_stage("manifest_serialize_seal"):
                    indices = sorted(chunks)
                    manifest = json.dumps(indices, separators=(",", ":")).encode()
                    sealed_manifest = sealer.seal_chunk(session_id, MANIFEST_INDEX, generation, manifest)
                with self._publication_stage("buffered_write"):
                    self._write_record(destination, sealed_manifest)
                max_record_bytes = len(sealed_manifest)
                for index in indices:
                    with self._publication_stage("aes_gcm_seal"):
                        sealed_chunk = sealer.seal_chunk(session_id, index, generation, chunks[index])
                    with self._publication_stage("buffered_write"):
                        self._write_record(destination, sealed_chunk)
                    max_record_bytes = max(max_record_bytes, len(sealed_chunk))
                file_bytes = destination.tell()
                with self._publication_stage("buffered_write"):
                    destination.flush()
                with self._publication_stage("payload_fsync"):
                    os.fsync(destination.fileno())
                with self._publication_stage("rename_dir_sync"):
                    destination.close()
                    temporary.replace(path)
                    directory = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
                    try:
                        os.fsync(directory)
                    finally:
                        os.close(directory)
            finally:
                temporary.unlink(missing_ok=True)
        return file_bytes, max_record_bytes

    def save(
        self,
        session_id: str,
        chunks: Mapping[int, bytes],
        *,
        expected_reference: SessionReference | None = None,
    ) -> SessionReference:
        """Publish a snapshot, optionally only if the prior reference is current."""
        data = dict(chunks)
        if any(type(index) is not int or index < 0 or type(blob) is not bytes for index, blob in data.items()):
            raise ValueError("chunks must map nonnegative integer indices to bytes")
        with self._lock:
            previous = self._references.get(session_id)
            if expected_reference is not None and previous != expected_reference:
                raise IntegrityError("snapshot reference is stale")
            created = not self.keystore.has(session_id)
            if previous is not None:
                self._validate_key_state(session_id, previous)
            elif not created:
                raise IntegrityError("current snapshot reference unavailable")
            if created:
                self.keystore.create(session_id)
            generation = self.keystore.manifest_counter(session_id) + 1
            snapshot_id = uuid4()
            try:
                file_bytes, max_record_bytes = self._publish(session_id, data, snapshot_id, generation)
                self.keystore.bump_manifest(session_id)
            except Exception:
                if created:
                    self.keystore.shred(session_id)
                raise
            reference = SessionReference(
                snapshot_id, generation, self.keystore.recovery_anchor(session_id), file_bytes, max_record_bytes
            )
            self._references[session_id] = reference
            if previous is not None:
                try:
                    self._snapshot_path(session_id, previous.snapshot_id).unlink(missing_ok=True)
                except OSError:
                    # Unreachable ciphertext can be retried during deletion.
                    pass
            return reference

    def _validate_key_state(self, session_id: str, reference: SessionReference) -> None:
        if not self.keystore.has(session_id):
            raise IntegrityError("session key unavailable")
        if self.keystore.manifest_counter(session_id) != reference.generation or not compare_digest(
            self.keystore.recovery_anchor(session_id), reference.key_anchor
        ):
            raise IntegrityError("snapshot reference disagrees with current key state")

    def _read_snapshot(self, session_id: str, reference: SessionReference) -> dict[int, bytes]:
        path = self._snapshot_path(session_id, reference.snapshot_id)
        sealer = self._snapshot_sealer(reference.snapshot_id)
        try:
            descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(descriptor, "rb") as source:
                status = os.fstat(source.fileno())
                if not stat.S_ISREG(status.st_mode):
                    raise IntegrityError("snapshot is not a regular file")
                if status.st_size != reference.file_bytes:
                    raise IntegrityError("snapshot size differs from the committed size")
                manifest = sealer.open_chunk(
                    session_id, MANIFEST_INDEX, reference.generation, self._read_record(source, reference)
                )
                indices = json.loads(manifest)
                if (
                    not isinstance(indices, list)
                    or any(type(index) is not int or index < 0 for index in indices)
                    or indices != sorted(set(indices))
                ):
                    raise IntegrityError("snapshot manifest has an invalid index list")
                chunks = {
                    index: sealer.open_chunk(
                        session_id, index, reference.generation, self._read_record(source, reference)
                    )
                    for index in indices
                }
                if source.read(1):
                    raise IntegrityError("snapshot has trailing records")
                return chunks
        except (OSError, ValueError) as error:
            raise IntegrityError("snapshot cannot be read") from error

    @contextmanager
    def read_snapshot(
        self, session_id: str, *, reference: SessionReference | None = None
    ) -> Iterator[dict[int, bytes]]:
        """Read the snapshot and hold it current while the caller delivers it."""
        with self._lock:
            current = self._references.get(session_id)
            if current is not None:
                if reference is not None and reference != current:
                    raise IntegrityError("snapshot reference is stale")
                reference = current
            if reference is None:
                raise KeyError(f"no trusted snapshot reference for {session_id!r}")
            if not self.keystore.has(session_id):
                if self.keystore.tmpfs_dir is None:
                    raise IntegrityError("session key unavailable")
                try:
                    self.keystore.restore(session_id, expected_anchor=reference.key_anchor)
                except OSError as error:
                    raise IntegrityError("session key mirror unavailable") from error
            self._validate_key_state(session_id, reference)
            chunks = self._read_snapshot(session_id, reference)
            self._references[session_id] = reference
            yield chunks

    def restore(self, session_id: str, *, reference: SessionReference | None = None) -> dict[int, bytes]:
        """Return a decrypted copy. The caller owns the returned plaintext."""
        with self.read_snapshot(session_id, reference=reference) as chunks:
            return chunks

    def delete(self, session_id: str) -> None:
        """Destroy local session key state, then unlink its snapshot files."""
        with self._lock:
            self.keystore.shred(session_id)
            self._references.pop(session_id, None)
            for path in self.root.glob(f"{self._session_name(session_id)}-*.kvs"):
                path.unlink(missing_ok=True)
