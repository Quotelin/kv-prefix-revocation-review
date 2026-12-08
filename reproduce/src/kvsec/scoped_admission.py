"""Trusted single-host fixture admission and chained prefix namespace policy."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .session_crypto import write_private_file

_FIELD = "kvsec_scope_ticket"
_POLICIES = {"D1", "D2-user", "D2-agent"}


def _encode(value) -> bytes:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True).encode()


def _tokens_digest(tokens: Sequence[int]) -> str:
    return hashlib.sha256(_encode(list(tokens))).hexdigest()


@dataclass(frozen=True)
class NamespacePlan:
    shared_tokens: int
    shared_namespace: str | None
    private_namespace: str

    def at_block_start(self, start_token: int) -> tuple[str, str] | None:
        """Salt the first hash and, if shared tokens precede it, the first private hash."""
        if start_token == 0 and self.shared_namespace is not None:
            return ("kvsec-shared-v1", self.shared_namespace)
        if start_token == self.shared_tokens:
            return ("kvsec-private-v1", self.private_namespace)
        return None


class ScopedAdmission:
    """Fixture authority in an owner-only directory outside the object store."""

    def __init__(self, directory: Path):
        self.directory = directory
        key_path = directory / "authority"
        for path in (directory, key_path, directory / "policy.json"):
            status = path.lstat()
            if path.is_symlink() or status.st_mode & 0o077 or status.st_uid != os.geteuid():
                raise ValueError("scope fixture authority must be owned and private")
        self._key = key_path.read_bytes()
        if len(self._key) != 32:
            raise ValueError("scope authority key must be 32 bytes")

    @classmethod
    def provision(
        cls, directory: Path, *, policy: str, model_fingerprint: str, block_tokens: int,
        shared_prefix: Sequence[int], sessions: dict, authority_key: bytes,
    ) -> "ScopedAdmission":
        if policy not in _POLICIES or not model_fingerprint or block_tokens <= 0:
            raise ValueError("invalid fixture policy, model or alignment")
        if not shared_prefix or len(shared_prefix) % block_tokens:
            raise ValueError("shared prefixes must be aligned to the fixture's full block size")
        if len(authority_key) != 32:
            raise ValueError("scope authority key must be 32 bytes")
        records = {
            name: {"user": identity[0], "agent": identity[1], "generation": 1, "active": True}
            for name, identity in sessions.items()
        }
        if any(not name or not record["user"] or not record["agent"] for name, record in records.items()):
            raise ValueError("session, user and agent names must be nonempty")
        write_private_file(directory / "authority", authority_key)
        write_private_file(directory / "policy.json", _encode({
            "policy": policy,
            "model": model_fingerprint,
            "block_tokens": block_tokens,
            "shared_tokens": len(shared_prefix),
            "shared_prefix_digest": _tokens_digest(shared_prefix),
            "sessions": records,
        }))
        return cls(directory)

    def _state(self) -> dict:
        return json.loads((self.directory / "policy.json").read_bytes())

    def _mac(self, purpose: str, value) -> str:
        return hmac.digest(self._key, _encode([purpose, value]), "sha256").hex()

    def _derive(self, session: str, prompt_tokens: Sequence[int]) -> tuple[int, NamespacePlan, str]:
        state = self._state()
        record = state["sessions"].get(session)
        if record is None or not record["active"]:
            raise PermissionError("inactive or unknown fixture session")
        mode = state["policy"]
        geometry = state["block_tokens"]
        common = [state["model"], geometry, mode]
        generation = record["generation"]
        private_ns = self._mac("private-prefix", [*common, session, generation])
        shared_count = state["shared_tokens"]
        if (
            len(prompt_tokens) < shared_count
            or _tokens_digest(prompt_tokens[:shared_count]) != state["shared_prefix_digest"]
        ):
            shared_count = 0
        shared_ns = None
        if shared_count:
            identity = []
            if mode != "D1":
                identity.append(record["user"])
            if mode == "D2-agent":
                identity.append(record["agent"])
            shared_ns = self._mac("shared-prefix", [*common, *identity])
        plan = NamespacePlan(shared_count, shared_ns, private_ns)
        ticket = self._mac("ticket", [session, generation, shared_ns, private_ns, _tokens_digest(prompt_tokens)])
        return geometry, plan, ticket

    def issue(self, session: str, tokens: Sequence[int]) -> dict:
        """Issue a token-bound ticket after trusted local session selection."""
        _, _, ticket = self._derive(session, tokens)
        return {_FIELD: {"session": session, "ticket": ticket}}

    def verify(self, fields: dict, tokens: Sequence[int], block_tokens: int) -> NamespacePlan:
        value = fields.get(_FIELD)
        if not isinstance(value, dict):
            raise PermissionError("missing fixture admission")
        session, supplied = value.get("session"), value.get("ticket")
        if not isinstance(session, str) or not isinstance(supplied, str):
            raise PermissionError("invalid fixture admission")
        geometry, plan, expected = self._derive(session, tokens)
        if geometry != block_tokens or not hmac.compare_digest(supplied, expected):
            raise PermissionError("fixture admission does not match the request")
        return plan

    def revoke(self, session: str) -> None:
        """Revoke one fixture identity after its engine jobs have quiesced."""
        state = self._state()
        state["sessions"][session]["active"] = False
        write_private_file(self.directory / "policy.json", _encode(state))

    def alias_block(self, key: bytes) -> str:
        return self._mac("observation-only-block-alias", key.hex())
