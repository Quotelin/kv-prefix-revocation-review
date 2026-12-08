"""Authenticated immutable KV objects for the single-owner scoped fixture."""

from __future__ import annotations

import json
import os
import stat
from dataclasses import asdict, dataclass
from hashlib import sha256
from hmac import compare_digest
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock

from .session_crypto import IntegrityError, KeyStore, SessionSealer, write_private_file
from .slot_transfer import SlotTransfer


@dataclass(frozen=True)
class SlotScope:
    kind: str
    owner: str | None

    def __post_init__(self) -> None:
        if self.kind not in {"public", "private", "shared"}:
            raise ValueError("unknown scope category")
        if self.kind == "public":
            if self.owner is not None:
                raise ValueError("public blocks do not require an owner key")
        elif self.owner is None or len(self.owner) != 64 or any(
            digit not in "0123456789abcdef" for digit in self.owner
        ):
            raise ValueError("encrypted blocks require an opaque namespace owner")


@dataclass(frozen=True)
class SlotReference:
    scope: SlotScope
    source: str
    object_bytes: int
    payload_bytes: int
    digest: str

    @classmethod
    def from_record(cls, record: dict) -> "SlotReference":
        return cls(SlotScope(**record["scope"]), record["source"], record["object_bytes"],
                   record["payload_bytes"], record["digest"])


class ScopedObjectStore:
    """One worker may publish immutable objects using a separately trusted catalog.

    The caller verifies admission and constructs slot scopes from engine hashes.
    The owner-only trust directory must be protected from cache-directory
    writers. There must be only one active store per pair of directories.
    Cross-process continuation depends on an available trusted catalog and
    wrapped keys. This fixture does not support concurrent authority changes,
    power-loss transactions, or restoring the trusted state from backups.
    """

    def __init__(self, root: Path, trust: Path, model_fingerprint: str):
        self.root = root.resolve()
        self.trust = trust.resolve()
        if self.root == self.trust or self.trust in self.root.parents or self.root in self.trust.parents:
            raise ValueError("trusted catalog and cache objects must be separate")
        status = self.trust.stat()
        if status.st_uid != os.geteuid() or status.st_mode & 0o077:
            raise ValueError("trusted catalog directory must be owned and private")
        self.model_fingerprint = model_fingerprint
        self._catalog = self.trust / "objects.json"
        if self._catalog.exists():
            self._state = json.loads(self._catalog.read_bytes())
            if self._state["model"] != model_fingerprint:
                raise IntegrityError("catalog model mismatch")
        else:
            self._state = {"model": model_fingerprint, "anchors": {}, "references": {}}
        self._keys = KeyStore(self.trust / "mirrors", master_key=(self.trust / "store-master").read_bytes())
        self._lock = RLock()

    def _publish_state(self, state: dict) -> None:
        write_private_file(self._catalog, json.dumps(state, separators=(",", ":")).encode())
        self._state = state

    def add_scope(self, scope: SlotScope) -> None:
        """Provision a key at trusted admission, before a writer process starts."""
        owner = scope.owner
        if owner is None:
            return
        with self._lock:
            if owner in self._state["anchors"]:
                return
            self._keys.create(owner)
            anchors = dict(self._state["anchors"], **{owner: self._keys.recovery_anchor(owner).hex()})
            try:
                self._publish_state({**self._state, "anchors": anchors})
            except Exception:
                self._keys.shred(owner)
                raise

    def reference(self, key: bytes, scope: SlotScope) -> SlotReference | None:
        """Determine eligibility using only the latest trusted index."""
        state = self._state
        record = state["references"].get(key.hex())
        if record is None or (scope.owner is not None and scope.owner not in state["anchors"]):
            return None
        ref = SlotReference.from_record(record)
        return ref if ref.scope == scope else None

    def _sealer(self, key: bytes, owner: str) -> SessionSealer:
        anchor = self._state["anchors"].get(owner)
        if anchor is None:
            raise IntegrityError("no live key authorization")
        if not self._keys.has(owner):
            try:
                self._keys.restore(owner, expected_anchor=bytes.fromhex(anchor))
            except OSError as error:
                raise IntegrityError("required key mirror is unavailable") from error
        return SessionSealer(self._keys, f"{self.model_fingerprint}:immutable-slot-v1:{key.hex()}")

    def _path(self, key: bytes) -> Path:
        if not key:
            raise ValueError("block key is required")
        return self.root / f"{key.hex()}.slot"

    def _publish(self, path: Path, blob: bytes) -> None:
        self.root.mkdir(mode=0o700, exist_ok=True)
        with NamedTemporaryFile(dir=self.root, delete=False) as output:
            temporary = Path(output.name)
            try:
                output.write(blob)
                output.flush()
                os.fsync(output.fileno())
                output.close()
                temporary.replace(path)
                directory = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
            finally:
                temporary.unlink(missing_ok=True)

    def store(self, key: bytes, scope: SlotScope, source: str, payload: bytes) -> bool:
        """Publish once and retain the first confirmed writer identity."""
        with self._lock:
            if self.reference(key, scope) is not None:
                return False
            if key.hex() in self._state["references"]:
                raise IntegrityError("slot identity already bound to another scope")
            owner = scope.owner
            blob = payload if owner is None else self._sealer(key, owner).seal_chunk(owner, 0, 1, payload)
            ref = SlotReference(scope, source, len(blob), len(payload), sha256(blob).hexdigest())
            self._publish(self._path(key), blob)
            references = dict(self._state["references"], **{key.hex(): asdict(ref)})
            self._publish_state({**self._state, "references": references})
            return True

    def read(self, key: bytes, scope: SlotScope) -> tuple[bytes, SlotReference]:
        """Bind the regular-file bytes to trusted content before returning plaintext."""
        with self._lock:
            ref = self.reference(key, scope)
            if ref is None:
                raise IntegrityError("slot has no current authorized reference")
            try:
                fd = os.open(self._path(key), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                with os.fdopen(fd, "rb") as source:
                    info = os.fstat(source.fileno())
                    if not stat.S_ISREG(info.st_mode) or info.st_size != ref.object_bytes:
                        raise IntegrityError("unexpected slot file type or size")
                    blob = source.read(ref.object_bytes + 1)
            except OSError as error:
                raise IntegrityError("slot file unavailable") from error
            if len(blob) != ref.object_bytes or not compare_digest(sha256(blob).hexdigest(), ref.digest):
                raise IntegrityError("slot digest does not match its current trusted reference")
            owner = scope.owner
            if owner is not None:
                blob = self._sealer(key, owner).open_chunk(owner, 0, 1, blob)
            if len(blob) != ref.payload_bytes:
                raise IntegrityError("authenticated slot payload length mismatch")
            return blob, ref

    def revoke_private(self, scope: SlotScope) -> None:
        """Withdraw private references and destroy recovery state, retaining the files."""
        if scope.kind != "private":
            raise ValueError("only private session ownership is revocable here")
        owner = scope.owner
        with self._lock:
            anchors = {key: value for key, value in self._state["anchors"].items() if key != owner}
            references = {
                key: value for key, value in self._state["references"].items()
                if value["scope"].get("owner") != owner
            }
            self._publish_state({**self._state, "anchors": anchors, "references": references})
            self._keys.shred(owner)


def read_into_slots(
    storage: ScopedObjectStore, primary: memoryview, transfer: SlotTransfer,
    scopes: tuple[SlotScope, ...],
) -> tuple[SlotReference, ...]:
    """Authenticate a complete requested batch before touching destination slots."""
    if primary.readonly:
        raise ValueError("destination CPU buffer must be writable")
    views = transfer.views(primary)
    requested = tuple(storage.read(key, scope) for key, scope in zip(transfer.keys, scopes, strict=True))
    if any(len(payload) != transfer.block_bytes for payload, _ in requested):
        raise IntegrityError("authenticated object does not fit its CPU slot")
    for view, (payload, _) in zip(views, requested, strict=True):
        view[:] = payload
    return tuple(ref for _, ref in requested)
