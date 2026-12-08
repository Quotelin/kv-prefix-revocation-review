"""Reference model for D0–D3 exact-prefix sharing with trusted in-memory references.

The caller supplies bytes for a complete prefix in a canonical representation,
and an immutable model fingerprint covering every condition required for KV
compatibility. A hit means equivalent bytes were already stored in the permitted
sharing scope. It does not predict an inference-engine hit before computation.

The object table contains plaintext for explicitly allowlisted public prefixes
and authenticated ciphertext otherwise. Session references and keys live in
trusted process memory. This model has no restart recovery, inference-engine
integration, concurrency support, or guarantees about erasing Python key
copies. Its optional disk object table uses a new directory under a trusted
parent and keeps its index in memory.
"""
from __future__ import annotations

import errno
import hashlib
import hmac
import json
import os
import stat
import tempfile
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterable

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .session_crypto import IntegrityError

_NONCE_SIZE = 12
_KEY_SIZE = 32
_FORMAT = "kvsec-prefix-v1"


class Design(str, Enum):
    D0 = "D0"
    D1 = "D1"
    D2 = "D2"
    D3 = "D3"


class SharingScope(str, Enum):
    USER = "user"
    AGENT = "agent"


@dataclass(frozen=True)
class PutResult:
    address: str
    hit: bool


@dataclass(frozen=True)
class _Reference:
    public: bool
    # D3 needs content-derived recovery information in its trusted reference.
    content_digest: bytes | None = None
    scope_shared: bool = False


@dataclass
class _Session:
    private_key: bytearray | None
    scope_key: bytearray | None
    references: dict[str, _Reference] = field(default_factory=dict)


class _DiskObjects:
    """One regular file per object, published by same-directory rename."""

    def __init__(self, directory: Path):
        self._directory = directory.absolute()
        self._directory.mkdir(mode=0o700, exist_ok=False)
        self._sizes: dict[str, int] = {}
        self.bytes_written = 0

    def _stat(self, address: str) -> os.stat_result:
        info = (self._directory / address).lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size != self._sizes[address]:
            raise IntegrityError("invalid object file type or size")
        return info

    def __contains__(self, address: str) -> bool:
        if address not in self._sizes:
            return False
        try:
            self._stat(address)
        except FileNotFoundError:
            return False
        return True

    def __getitem__(self, address: str) -> bytes:
        expected_size = self._sizes[address]
        path = self._directory / address
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError as error:
            if error.errno == errno.ELOOP:
                raise IntegrityError("object file must be a regular file") from error
            raise
        with os.fdopen(fd, "rb") as source:
            info = os.fstat(source.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size != expected_size:
                raise IntegrityError("invalid object file type or size")
            blob = source.read(expected_size + 1)
        if len(blob) != expected_size:
            raise IntegrityError("object file size changed during read")
        return blob

    def __setitem__(self, address: str, blob: bytes) -> None:
        descriptor, name = tempfile.mkstemp(dir=self._directory, prefix=".pending-")
        pending = Path(name)
        try:
            with os.fdopen(descriptor, "wb") as output:
                output.write(blob)
                output.flush()
                os.fsync(output.fileno())
            pending.replace(self._directory / address)
        finally:
            pending.unlink(missing_ok=True)
        self._sizes[address] = len(blob)
        self.bytes_written += len(blob)

    @property
    def storage_bytes(self) -> int:
        return sum(self._stat(address).st_size for address in self._sizes)

    @property
    def allocated_bytes(self) -> int:
        return sum(self._stat(address).st_blocks * 512 for address in self._sizes)


class PrefixCache:
    """Store exact-prefix objects under one design and model fingerprint.

    D0 keys belong to individual sessions. D1 uses the same private path and
    shares only allowlisted complete prefix bytes. D2 retains one root key per
    user or (user, agent) scope after individual session deletion. The caller
    can explicitly keep D2 objects outside that scope using session-private
    storage. D3 derives encryption keys from content and uses global content
    addresses within the model fingerprint, exposing equality and precluding
    session-key shredding.
    """

    def __init__(
        self,
        design: Design | str,
        model_fingerprint: str,
        *,
        scope: SharingScope | str = SharingScope.USER,
        public_prefixes: Iterable[bytes] = (),
        object_dir: Path | None = None,
    ):
        self._design = Design(design)
        self._scope = SharingScope(scope)
        if not model_fingerprint:
            raise ValueError("model_fingerprint must not be empty")
        self._context = json.dumps(
            [_FORMAT, self._design.value, model_fingerprint], separators=(",", ":")
        ).encode()
        self._sessions: dict[str, _Session] = {}
        self._scope_keys: dict[tuple[str, ...], bytearray] = {}
        self._public_addresses = frozenset(self._public_address(prefix) for prefix in public_prefixes)
        if self._public_addresses and self._design != Design.D1:
            raise ValueError("public_prefixes apply only to D1")
        self._objects: dict[str, bytes] | _DiskObjects = (
            {} if object_dir is None else _DiskObjects(object_dir)
        )

    def register_session(self, session_id: str, user_id: str, agent_id: str | None = None) -> None:
        if not session_id or not user_id:
            raise ValueError("session_id and user_id must not be empty")
        if session_id in self._sessions:
            raise ValueError(f"session {session_id!r} already exists")

        scope_key = None
        if self._design == Design.D2:
            identity = (user_id,)
            if self._scope == SharingScope.AGENT:
                if not agent_id:
                    raise ValueError("agent_id is required for agent-scoped D2")
                identity = (user_id, agent_id)
            if identity not in self._scope_keys:
                self._scope_keys[identity] = bytearray(os.urandom(_KEY_SIZE))
            scope_key = self._scope_keys[identity]

        private_key = None
        if self._design != Design.D3:
            private_key = bytearray(os.urandom(_KEY_SIZE))
        self._sessions[session_id] = _Session(private_key, scope_key)

    def _derive(self, key: bytes | bytearray, purpose: bytes, value: bytes = b"") -> bytes:
        label = self._context + b"\x00" + purpose + b"\x00"
        return hmac.digest(key, label + value, "sha256")

    def _address(self, purpose: bytes, digest: bytes) -> str:
        return hashlib.sha256(self._context + b"\x00" + purpose + b"\x00" + digest).hexdigest()

    def _public_address(self, payload: bytes) -> str:
        return self._address(b"public", hashlib.sha256(payload).digest())

    def _cipher_key(self, session: _Session, reference: _Reference) -> bytes:
        if reference.content_digest is not None:
            return self._derive(reference.content_digest, b"content-key")
        key = session.scope_key if reference.scope_shared else session.private_key
        if key is None:
            raise RuntimeError("encrypted reference has no key material")
        return self._derive(key, b"sealed-key")

    def _aad(self, address: str) -> bytes:
        return self._context + b"\x00" + bytes.fromhex(address)

    def put(self, session_id: str, payload: bytes, *, session_private: bool = False) -> PutResult:
        """Store an object and grant a reference according to trusted caller policy.

        With `session_private`, D1 bypasses the public allowlist and D2 uses
        only the session-owned key. D3 supports only its global content path.
        """
        session = self._sessions[session_id]
        if session_private and self._design == Design.D3:
            raise ValueError("D3 does not support session-private objects")
        digest = hashlib.sha256(payload).digest()
        public_address = (
            self._address(b"public", digest)
            if self._public_addresses and not session_private else None
        )
        if public_address is not None and public_address in self._public_addresses:
            address = public_address
            reference = _Reference(public=True)
        elif self._design == Design.D3:
            address = self._address(b"content-address", digest)
            reference = _Reference(public=False, content_digest=digest)
        else:
            scope_shared = session.scope_key is not None and not session_private
            key = session.scope_key if scope_shared else session.private_key
            assert key is not None
            address = self._derive(key, b"sealed-address", digest).hex()
            reference = _Reference(public=False, scope_shared=scope_shared)

        hit = address in self._objects
        if not hit:
            if reference.public:
                self._objects[address] = bytes(payload)
            else:
                nonce = os.urandom(_NONCE_SIZE)
                cipher = AESGCM(self._cipher_key(session, reference))
                self._objects[address] = nonce + cipher.encrypt(nonce, payload, self._aad(address))

        session.references[address] = reference
        return PutResult(address, hit)

    def get(self, session_id: str, address: str) -> bytes:
        """Read an object through an authorized session reference."""
        session = self._sessions[session_id]
        reference = session.references[address]
        blob = self._objects[address]
        if reference.public:
            if not hmac.compare_digest(self._public_address(blob), address):
                raise IntegrityError("public prefix failed its content binding")
            return blob

        cipher = AESGCM(self._cipher_key(session, reference))
        try:
            return cipher.decrypt(blob[:_NONCE_SIZE], blob[_NONCE_SIZE:], self._aad(address))
        except (InvalidTag, ValueError) as error:
            raise IntegrityError("sealed prefix failed authentication") from error

    def delete_session(self, session_id: str) -> None:
        """Discard references and zero a session-owned root key if present.

        Objects are intentionally retained to model residual storage. D2 scope
        keys outlive sessions by design and D3 has no random key to discard.
        """
        session = self._sessions.pop(session_id)
        if session.private_key is not None:
            session.private_key[:] = bytes(_KEY_SIZE)

    @property
    def storage_bytes(self) -> int:
        """Object bytes including encryption overhead. Index metadata is excluded."""
        if isinstance(self._objects, _DiskObjects):
            return self._objects.storage_bytes
        return sum(len(blob) for blob in self._objects.values())

    @property
    def allocated_bytes(self) -> int | None:
        """Filesystem blocks allocated to disk object files, excluding metadata."""
        if isinstance(self._objects, _DiskObjects):
            return self._objects.allocated_bytes
        return None

    @property
    def bytes_written(self) -> int | None:
        """Application bytes in successful disk publications, excluding metadata."""
        if isinstance(self._objects, _DiskObjects):
            return self._objects.bytes_written
        return None
