"""Trusted paired-case authority for the bounded E7 campaign."""

from dataclasses import dataclass

from .scoped_admission import NamespacePlan, ScopedAdmission, _encode, _tokens_digest
from .session_crypto import write_private_file


@dataclass(frozen=True)
class CampaignSession:
    user: str
    agent: str
    placement: str


class CampaignAuthority(ScopedAdmission):
    """Select only the exact approved leading sequence for the session's fixture."""

    @classmethod
    def setup(cls, directory, *, policy, model, block_tokens, approved, sessions, authority_key):
        if policy not in {"D0", "D1", "D2-user"} or not model or block_tokens <= 0:
            raise ValueError("invalid E7 policy or geometry")
        if any(not prefix or len(prefix) % block_tokens for prefix in approved.values()):
            raise ValueError("approved prefixes must be nonempty and aligned")
        if len(authority_key) != 32:
            raise ValueError("authority key must be 32 bytes")
        write_private_file(directory / "authority", authority_key)
        write_private_file(directory / "policy.json", _encode({
            "policy": policy, "model": model, "block_tokens": block_tokens,
            "approved": {placement: [len(prefix), _tokens_digest(prefix)]
                         for placement, prefix in approved.items()},
            "sessions": {name: {
                "user": session.user, "agent": session.agent, "placement": session.placement,
                "generation": 1, "active": True,
            } for name, session in sessions.items()},
        }))
        return cls(directory)

    def _derive(self, session, prompt_tokens):
        state = self._state()
        record = state["sessions"].get(session)
        if record is None or not record["active"]:
            raise PermissionError("inactive or unknown fixture session")
        mode = state["policy"]
        geometry = state["block_tokens"]
        generation = record["generation"]
        context = [state["model"], geometry, mode]
        private = self._mac("private-prefix", [*context, session, generation])
        size, approved = state["approved"].get(record["placement"], (0, None))
        shared = None
        if mode == "D0" or size > len(prompt_tokens) or approved != _tokens_digest(prompt_tokens[:size]):
            size = 0
        if size:
            principal = [record["user"]] if mode == "D2-user" else []
            shared = self._mac("shared-prefix", [*context, *principal])
        plan = NamespacePlan(size, shared, private)
        ticket = self._mac("ticket", [session, generation, shared, private, _tokens_digest(prompt_tokens)])
        return geometry, plan, ticket
