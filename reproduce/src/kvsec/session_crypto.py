"""Per-session AES-256-GCM sealing of persisted KV chunks, with crypto-shredding.

Design (see docs/01_threat_model.md):
  * One random 256-bit key per agent session. An optional private tmpfs mirror
    can be encrypted under a caller-supplied master key. Restoration requires
    a current recovery anchor from independently trusted state.
  * Each KV chunk is sealed with AES-256-GCM and a fresh 96-bit random nonce.
  * Associated data binds: format version, model id, session id, chunk index and
    chunk version. This rejects tampering, splicing across chunks or sessions,
    use with the wrong model, and replay of an older chunk version.
  * A sealed manifest records the current version of every chunk. The KeyStore
    tracks the expected manifest counter independently of the cache directory.
  * Deleting a session destroys its key (crypto-shredding): ciphertext that
    survives on the SSD, in snapshots or in backups can no longer be decrypted.

Keys can leak through swap, core dumps or process memory access. Use a dedicated
tmpfs path and keep recovery anchors and master keys outside the cache's trust
boundary. Recovery survives a process restart while that state and the mirror
remain available. Deletion requires invalidating any external recovery anchor
and eliminating all recoverable key copies. Python zeroisation is best effort.
"""
from __future__ import annotations

import json
import os
import struct
import tempfile
from dataclasses import dataclass, field
from hashlib import sha256
from hmac import compare_digest
from pathlib import Path
from threading import RLock

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

MAGIC = b"KVS1"
FORMAT_VERSION = 1
NONCE_LEN = 12
KEY_LEN = 32
MANIFEST_INDEX = -1  # reserved chunk index for the manifest
_HEADER = struct.Struct(">4sB12s")  # magic, format version, nonce
_KEY_STATE = struct.Struct(">32sQ")
_WRAPPED_KEY_MAGIC = b"KVKW1"


class IntegrityError(Exception):
    """Raised when a sealed blob fails authentication or binding checks."""


@dataclass
class _SessionKey:
    key: bytearray
    manifest_counter: int = 0


@dataclass
class KeyStore:
    """In-memory session key store with crypto-shredding.

    The optional mirror directory must be private, RAM-backed and managed by
    one KeyStore at a time. Supply a 256-bit master key to wrap its records.
    Callers are responsible for storing and revoking trusted recovery anchors.
    """

    tmpfs_dir: Path | None = None
    master_key: bytes | None = field(default=None, repr=False)
    _keys: dict[str, _SessionKey] = field(default_factory=dict, init=False, repr=False)
    _lock: RLock = field(default_factory=RLock, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.master_key is not None and (
            type(self.master_key) is not bytes or len(self.master_key) != KEY_LEN
        ):
            raise ValueError("master key must be 32 bytes")

    def create(self, session_id: str) -> None:
        with self._lock:
            if session_id in self._keys:
                raise ValueError(f"session {session_id!r} already has a key")
            if self.tmpfs_dir is not None and self._mirror_path(session_id).exists():
                raise ValueError(f"session {session_id!r} already has a key mirror")
            session = _SessionKey(bytearray(os.urandom(KEY_LEN)))
            self._mirror(session_id, session, 0)
            self._keys[session_id] = session

    def has(self, session_id: str) -> bool:
        with self._lock:
            return session_id in self._keys

    def _get(self, session_id: str) -> _SessionKey:
        try:
            return self._keys[session_id]
        except KeyError:
            raise KeyError(f"no key for session {session_id!r} (never created or shredded)") from None

    def key_bytes(self, session_id: str) -> bytes:
        with self._lock:
            return bytes(self._get(session_id).key)

    def bump_manifest(self, session_id: str) -> int:
        with self._lock:
            session = self._get(session_id)
            counter = session.manifest_counter + 1
            self._mirror(session_id, session, counter)
            session.manifest_counter = counter
            return counter

    def manifest_counter(self, session_id: str) -> int:
        with self._lock:
            return self._get(session_id).manifest_counter

    def recovery_anchor(self, session_id: str) -> bytes:
        """Return a commitment to the session identity, key and generation."""
        with self._lock:
            session = self._get(session_id)
            state = _KEY_STATE.pack(session.key, session.manifest_counter)
            return self._anchor(session_id, state)

    def restore(self, session_id: str, *, expected_anchor: bytes) -> None:
        """Load a private mirror using the caller's current trusted anchor."""
        if self.tmpfs_dir is None:
            raise ValueError("restoration requires a tmpfs mirror")
        with self._lock:
            if session_id in self._keys:
                raise ValueError(f"session {session_id!r} already has a key")
            state = self._mirror_path(session_id).read_bytes()
            if self.master_key is not None:
                state = self._unwrap(session_id, state)
            if len(state) != _KEY_STATE.size or not compare_digest(
                self._anchor(session_id, state), expected_anchor
            ):
                raise IntegrityError("key mirror does not match the trusted recovery anchor")
            key, counter = _KEY_STATE.unpack(state)
            self._keys[session_id] = _SessionKey(bytearray(key), counter)

    def shred(self, session_id: str) -> None:
        """Destroy the session key (best effort zeroisation in Python)."""
        with self._lock:
            if self.tmpfs_dir is not None:
                self._mirror_path(session_id).unlink(missing_ok=True)
            session = self._keys.pop(session_id, None)
            if session is not None:
                session.key[:] = b"\x00" * KEY_LEN

    def _mirror_path(self, session_id: str) -> Path:
        if not session_id or "/" in session_id or "\x00" in session_id:
            raise ValueError("session ID must be a nonempty filename component")
        return self.tmpfs_dir / f"{session_id}.key"

    @staticmethod
    def _anchor(session_id: str, state: bytes) -> bytes:
        return sha256(b"KVSec recovery anchor v1\x00" + state + session_id.encode()).digest()

    @staticmethod
    def _wrap_aad(session_id: str) -> bytes:
        return _WRAPPED_KEY_MAGIC + session_id.encode()

    def _unwrap(self, session_id: str, record: bytes) -> bytes:
        start = len(_WRAPPED_KEY_MAGIC)
        end = start + NONCE_LEN
        if not record.startswith(_WRAPPED_KEY_MAGIC) or len(record) != end + _KEY_STATE.size + 16:
            raise IntegrityError("invalid wrapped key record")
        try:
            return AESGCM(self.master_key).decrypt(
                record[start:end], record[end:], self._wrap_aad(session_id)
            )
        except InvalidTag as error:
            raise IntegrityError("wrapped key authentication failed") from error

    def _mirror(self, session_id: str, session: _SessionKey, counter: int) -> None:
        if self.tmpfs_dir is None:
            return
        path = self._mirror_path(session_id)
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        state = _KEY_STATE.pack(session.key, counter)
        if self.master_key is not None:
            nonce = os.urandom(NONCE_LEN)
            wrapped = AESGCM(self.master_key).encrypt(nonce, state, self._wrap_aad(session_id))
            state = _WRAPPED_KEY_MAGIC + nonce + wrapped
        write_private_file(path, state)


def write_private_file(path: Path, data: bytes) -> None:
    """Atomically replace a file with an owner-only copy."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            os.fchmod(temporary.fileno(), 0o600)
            temporary.write(data)
            temporary.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


class SessionSealer:
    """Seal/open KV chunks and the session manifest for one model."""

    def __init__(self, keystore: KeyStore, model_id: str):
        self.ks = keystore
        self.model_id = model_id

    def _aad(self, session_id: str, chunk_index: int, version: int) -> bytes:
        return json.dumps(
            [FORMAT_VERSION, self.model_id, session_id, chunk_index, version],
            separators=(",", ":"),
        ).encode()

    def seal_chunk(self, session_id: str, chunk_index: int, version: int, plaintext: bytes) -> bytes:
        nonce = os.urandom(NONCE_LEN)
        ct = AESGCM(self.ks.key_bytes(session_id)).encrypt(nonce, plaintext, self._aad(session_id, chunk_index, version))
        return _HEADER.pack(MAGIC, FORMAT_VERSION, nonce) + ct

    def open_chunk(self, session_id: str, chunk_index: int, version: int, blob: bytes) -> bytes:
        if len(blob) < _HEADER.size + 16:
            raise IntegrityError("blob too short")
        magic, fmt, nonce = _HEADER.unpack_from(blob)
        if magic != MAGIC or fmt != FORMAT_VERSION:
            raise IntegrityError("bad magic or format version")
        try:
            return AESGCM(self.ks.key_bytes(session_id)).decrypt(
                nonce, blob[_HEADER.size:], self._aad(session_id, chunk_index, version)
            )
        except InvalidTag as e:
            raise IntegrityError(f"authentication failed for session={session_id} chunk={chunk_index} v={version}") from e

    # --- manifest -----------------------------------------------------------------
    def seal_manifest(self, session_id: str, chunk_versions: dict[int, int]) -> bytes:
        """Seal a version map. Assign a fresh version to each rewritten chunk."""
        if any(
            type(index) is not int or index < 0 or type(version) is not int or version < 0
            for index, version in chunk_versions.items()
        ):
            raise ValueError("chunk indices and versions must be nonnegative integers")
        with self.ks._lock:
            counter = self.ks.manifest_counter(session_id) + 1
            body = json.dumps({"counter": counter, "chunks": dict(sorted(chunk_versions.items()))}).encode()
            blob = self.seal_chunk(session_id, MANIFEST_INDEX, counter, body)
            self.ks.bump_manifest(session_id)
            return blob

    def open_manifest(self, session_id: str, blob: bytes) -> dict[int, int]:
        with self.ks._lock:
            counter = self.ks.manifest_counter(session_id)
            encoded = self.open_chunk(session_id, MANIFEST_INDEX, counter, blob)
        try:
            body = json.loads(encoded)
            if type(body["counter"]) is not int or body["counter"] != counter:
                raise ValueError
            versions = {}
            for index, version in body["chunks"].items():
                number = int(index)
                if str(number) != index or number < 0 or type(version) is not int or version < 0:
                    raise ValueError
                versions[number] = version
            return versions
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise IntegrityError("invalid manifest body") from error

    def open_current_chunk(
        self, session_id: str, chunk_index: int, manifest_blob: bytes, chunk_blob: bytes
    ) -> bytes:
        """Authenticate the current manifest before opening a listed chunk."""
        with self.ks._lock:
            versions = self.open_manifest(session_id, manifest_blob)
            if chunk_index not in versions:
                raise IntegrityError("chunk missing from manifest")
            return self.open_chunk(session_id, chunk_index, versions[chunk_index], chunk_blob)
