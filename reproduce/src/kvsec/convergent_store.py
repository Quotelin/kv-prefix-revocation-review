"""Model-scoped D3 objects with an independently trusted engine-key index."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from dataclasses import dataclass
from pathlib import Path
from threading import RLock

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .scoped_store import ScopedObjectStore, SlotScope
from .session_crypto import IntegrityError, write_private_file


class ConvergentCodec:
    """The same address, key and envelope format as PrefixCache D3."""

    def __init__(self, model_fingerprint: str):
        self._context = json.dumps(
            ["kvsec-prefix-v1", "D3", model_fingerprint], separators=(",", ":")
        ).encode()

    def _address(self, digest: bytes) -> bytes:
        return hashlib.sha256(self._context + b"\x00content-address\x00" + digest).digest()

    def _cipher(self, digest: bytes) -> AESGCM:
        key = hmac.digest(digest, self._context + b"\x00content-key\x00", "sha256")
        return AESGCM(key)

    def seal(self, payload: bytes, digest: bytes) -> tuple[bytes, bytes]:
        address = self._address(digest)
        nonce = os.urandom(12)
        blob = nonce + self._cipher(digest).encrypt(nonce, payload, self._context + b"\x00" + address)
        return address, blob

    def open(self, address: bytes, digest: bytes, blob: bytes) -> bytes:
        if address != self._address(digest) or len(blob) < 28:
            raise IntegrityError("D3 address or envelope disagrees with trusted content record")
        try:
            plain = self._cipher(digest).decrypt(blob[:12], blob[12:], self._context + b"\x00" + address)
        except InvalidTag as error:
            raise IntegrityError("D3 ciphertext authentication failed") from error
        if not hmac.compare_digest(hashlib.sha256(plain).digest(), digest):
            raise IntegrityError("D3 plaintext disagrees with the writer's committed digest")
        return plain


@dataclass(frozen=True)
class ConvergentReference:
    scope: SlotScope
    source: str
    address: bytes
    digest: bytes
    object_bytes: int
    payload_bytes: int
    physical_source: str


class ConvergentStore:
    """Resolve admitted engine keys through an immutable trusted writer record.

    The protected token index supplies the digest needed for a content-derived
    key before prefill. A token key alone conveys no such digest. The outer
    store receives sealed D3 envelopes as opaque file payloads. It uses its
    unencrypted-file mode to avoid adding a second encryption layer.
    """

    _OPAQUE_FILE = SlotScope("public", None)

    def __init__(self, root: Path, trust: Path, model_fingerprint: str):
        self._objects = ScopedObjectStore(root, trust, model_fingerprint)
        self._codec = ConvergentCodec(model_fingerprint)
        self._file = trust / "d3-token-index.json"
        self._model = model_fingerprint
        if self._file.exists():
            state = json.loads(self._file.read_bytes())
            if state["model"] != model_fingerprint:
                raise IntegrityError("D3 token index model/layout mismatch")
            self._records = state["records"]
        else:
            self._records = {}
        self._lock = RLock()

    def reference(self, key: bytes, scope: SlotScope) -> ConvergentReference | None:
        record = self._records.get(key.hex())
        if record is None or record["scope"] != scope.kind or record["owner"] != scope.owner:
            return None
        return ConvergentReference(
            scope, record["source"], bytes.fromhex(record["address"]), bytes.fromhex(record["digest"]),
            record["object_bytes"], record["payload_bytes"], record["physical_source"],
        )

    def store(self, key: bytes, scope: SlotScope, source: str, payload: bytes) -> bool:
        """Publish the first object and bind the engine key to its actual bytes."""
        if scope.kind != "shared":
            raise ValueError("D3 admits only the model-scoped shared object path")
        digest = hashlib.sha256(payload).digest()
        with self._lock:
            if key.hex() in self._records:
                old = self.reference(key, scope)
                if old is None or not hmac.compare_digest(digest, old.digest):
                    raise IntegrityError("same logical engine key has a different pinned scope or content")
                return False
            address = self._codec._address(digest)
            raw = self._objects.reference(address, self._OPAQUE_FILE)
            published = raw is None
            if published:
                address, sealed = self._codec.seal(payload, digest)
                self._objects.store(address, self._OPAQUE_FILE, source, sealed)
                raw = self._objects.reference(address, self._OPAQUE_FILE)
            else:
                existing, _ = self._objects.read(address, self._OPAQUE_FILE)
                if self._codec.open(address, digest, existing) != payload:
                    raise IntegrityError("same D3 content object has different verified bytes")

            record = {
                "scope": scope.kind, "owner": scope.owner, "source": source,
                "address": address.hex(), "digest": digest.hex(), "physical_source": raw.source,
                "object_bytes": raw.object_bytes, "payload_bytes": len(payload),
            }
            committed = {**self._records, key.hex(): record}
            write_private_file(self._file, json.dumps(
                {"model": self._model, "records": committed}, separators=(",", ":")
            ).encode())
            self._records = committed
            return published

    def read(self, key: bytes, scope: SlotScope) -> tuple[bytes, ConvergentReference]:
        """Authenticate the currently authorized object and recheck its plaintext digest."""
        with self._lock:
            record = self.reference(key, scope)
            if record is None:
                raise IntegrityError("no compatible trusted writer record for D3 engine key")
            sealed, raw = self._objects.read(record.address, self._OPAQUE_FILE)
            if raw.object_bytes != record.object_bytes or raw.source != record.physical_source:
                raise IntegrityError("D3 file reference disagrees with owned writer record")
            plain = self._codec.open(record.address, record.digest, sealed)
            if len(plain) != record.payload_bytes:
                raise IntegrityError("D3 plaintext payload length mismatch")
            return plain, record
