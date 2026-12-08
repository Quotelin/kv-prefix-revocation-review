"""Bounded D3 catalog commits for the sequential vLLM scale fixture."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from threading import RLock

from .convergent_store import ConvergentCodec, ConvergentReference
from .scoped_store import ScopedObjectStore, SlotScope
from .session_crypto import IntegrityError, write_private_file


@dataclass(frozen=True)
class _Content:
    address: bytes
    digest: bytes
    file_digest: bytes
    publisher: str
    file_bytes: int
    payload_bytes: int


@dataclass(frozen=True)
class PublishedBlock:
    reference: ConvergentReference
    new_record: bool
    write_bytes: int


class BatchedConvergentStore:
    """Commit only one indexed relation per native transfer, without a full catalog rewrite.

    The append-only catalog carries content-derived decryption material in
    the independently protected authority directory. One worker publishes
    immutable objects and records. Current lookups use the in-memory index
    rather than taking a lock around disk I/O. Publication syncs the object
    file before the trusted batch becomes visible. An interrupted batch can
    leave unindexed files, which remain unavailable to authorized readers.
    """

    def __init__(self, root: Path, trust: Path, model_fingerprint: str):
        self._files = ScopedObjectStore(root, trust, model_fingerprint)
        self._codec = ConvergentCodec(model_fingerprint)
        self._lock = RLock()
        self._catalog = trust / "d3-catalog"
        self._catalog.mkdir(mode=0o700, exist_ok=True)
        identity = self._catalog / "identity.json"
        layout = {"format": 1, "model": model_fingerprint}
        if not identity.exists():
            write_private_file(identity, json.dumps(layout).encode())
        if json.loads(identity.read_bytes()) != layout:
            raise IntegrityError("D3 catalog model/layout mismatch")
        self._objects: dict[bytes, _Content] = {}
        self._records: dict[bytes, ConvergentReference] = {}
        self._next = 0
        for path in sorted(self._catalog.glob("batch-*.json")):
            if path != self._batch_path():
                raise IntegrityError("D3 catalog sequence has a gap")
            self._restore_batch(json.loads(path.read_bytes()))
            self._next += 1

    def _batch_path(self):
        return self._catalog / f"batch-{self._next:08}.json"

    def _restore_batch(self, batch):
        for address, digest, file_digest, publisher, file_size, payload_bytes in batch["objects"]:
            key = bytes.fromhex(address)
            if key in self._objects:
                raise IntegrityError("D3 catalog repeats an immutable object")
            self._objects[key] = _Content(
                key, bytes.fromhex(digest), bytes.fromhex(file_digest), publisher, file_size, payload_bytes,
            )
        for logical, owner, source, address in batch["token_records"]:
            key = bytes.fromhex(logical)
            content = self._objects.get(bytes.fromhex(address))
            if key in self._records or content is None:
                raise IntegrityError("D3 catalog repeats a token key or has a missing object")
            self._records[key] = self._make_reference(SlotScope("shared", owner), source, content)

    @staticmethod
    def _make_reference(scope, source, content):
        return ConvergentReference(
            scope, source, content.address, content.digest, content.file_bytes,
            content.payload_bytes, content.publisher,
        )

    def reference(self, key: bytes, scope: SlotScope) -> ConvergentReference | None:
        ref = self._records.get(key)
        return ref if ref is not None and ref.scope == scope else None

    def _read_object(self, content: _Content) -> bytes:
        path = self._files._path(content.address)
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as source:
                info = os.fstat(source.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_size != content.file_bytes:
                    raise IntegrityError("D3 object type or length differs from its trusted record")
                blob = source.read(content.file_bytes + 1)
        except OSError as error:
            raise IntegrityError("D3 object unavailable") from error
        if len(blob) != content.file_bytes or not hmac.compare_digest(
            hashlib.sha256(blob).digest(), content.file_digest
        ):
            raise IntegrityError("D3 object bytes differ from its trusted record")
        plain = self._codec.open(content.address, content.digest, blob)
        if len(plain) != content.payload_bytes:
            raise IntegrityError("D3 decoded slot length mismatch")
        return plain

    def store_batch(self, entries, source: str) -> list[PublishedBlock]:
        """Seal actual full slot bytes and atomically register one compatible batch."""
        with self._lock:
            new_objects: dict[bytes, _Content] = {}
            new_records: dict[bytes, ConvergentReference] = {}
            results = []
            for key, scope, view in entries:
                if scope.kind != "shared" or not key:
                    raise ValueError("D3 requires a nonempty key and the verified shared scope")
                digest = hashlib.sha256(view).digest()
                ref = new_records.get(key) or self._records.get(key)
                if ref is not None:
                    if ref.scope != scope or not hmac.compare_digest(ref.digest, digest):
                        raise IntegrityError("D3 token record has a different pinned scope or bytes")
                    results.append(PublishedBlock(ref, False, 0))
                    continue

                address = self._codec._address(digest)
                content = new_objects.get(address) or self._objects.get(address)
                size = 0
                if content is None:
                    address, sealed = self._codec.seal(bytes(view), digest)
                    size = len(sealed)
                    content = _Content(address, digest, hashlib.sha256(sealed).digest(), source, size, len(view))
                    self._files._publish(self._files._path(address), sealed)
                    new_objects[address] = content
                elif self._read_object(content) != view:
                    raise IntegrityError("same D3 content address has different verified slot bytes")
                ref = self._make_reference(scope, source, content)
                new_records[key] = ref
                results.append(PublishedBlock(ref, True, size))

            if new_records:
                batch = {
                    "objects": [
                        [obj.address.hex(), obj.digest.hex(), obj.file_digest.hex(), obj.publisher,
                         obj.file_bytes, obj.payload_bytes] for obj in new_objects.values()
                    ],
                    "token_records": [
                        [key.hex(), ref.scope.owner, ref.source, ref.address.hex()]
                        for key, ref in new_records.items()
                    ],
                }
                write_private_file(self._batch_path(), json.dumps(batch, separators=(",", ":")).encode())
                self._objects.update(new_objects)
                self._records.update(new_records)
                self._next += 1
            return results

    def read(self, key: bytes, scope: SlotScope) -> tuple[bytes, ConvergentReference]:
        ref = self.reference(key, scope)
        if ref is None:
            raise IntegrityError("no compatible committed D3 token record")
        return self._read_object(self._objects[ref.address]), ref

