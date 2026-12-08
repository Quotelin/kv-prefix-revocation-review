
import pytest

from kvsec.scoped_admission import ScopedAdmission


@pytest.mark.parametrize(
    ("policy", "b_user", "b_agent", "shares"),
    [
        ("D1", "u2", "a2", True),
        ("D2-user", "u1", "a2", True),
        ("D2-user", "u2", "a1", False),
        ("D2-agent", "u1", "a1", True),
        ("D2-agent", "u1", "a2", False),
    ],
)
def test_admission_checks_scope_and_preserves_partner_after_revocation(
    tmp_path, policy, b_user, b_agent, shares,
):
    prefix = tuple(range(16))
    tokens = prefix + (42,) * 20
    authority = ScopedAdmission.provision(
        tmp_path, policy=policy, model_fingerprint="fixture",
        block_tokens=8, shared_prefix=prefix,
        sessions={"A": ("u1", "a1"), "B": (b_user, b_agent)}, authority_key=b"s" * 32,
    )
    a_ticket, b_ticket = authority.issue("A", tokens), authority.issue("B", tokens)
    a = authority.verify(a_ticket, tokens, 8)
    b = authority.verify(b_ticket, tokens, 8)
    assert (a.at_block_start(0) == b.at_block_start(0)) == shares
    assert a.at_block_start(8) is None
    assert a.at_block_start(16) != b.at_block_start(16)
    assert a.at_block_start(24) is None

    with pytest.raises(PermissionError):
        authority.verify(a_ticket, tokens[:-1], 8)
    with pytest.raises(PermissionError):
        authority.verify(a_ticket, tokens, 16)
    authority.revoke("A")
    with pytest.raises(PermissionError):
        authority.issue("A", tokens)
    with pytest.raises(PermissionError):
        authority.verify(a_ticket, tokens, 8)
    assert authority.verify(b_ticket, tokens, 8) == b


def test_non_exact_or_short_prefix_stays_entirely_private(tmp_path):
    prefix = (5,) * 16
    authority = ScopedAdmission.provision(
        tmp_path, policy="D1", model_fingerprint="fixture",
        block_tokens=8, shared_prefix=prefix,
        sessions={"A": ("u1", "a1")}, authority_key=b"t" * 32,
    )
    for tokens in (prefix[:-1], prefix[:-1] + (6,), (6,) + prefix):
        plan = authority.verify(authority.issue("A", tokens), tokens, 8)
        assert plan.shared_tokens == 0 and plan.shared_namespace is None
        assert plan.at_block_start(0)[0] == "kvsec-private-v1"


def test_authority_requires_block_alignment_and_protects_policy_files(tmp_path):
    with pytest.raises(ValueError, match="aligned"):
        ScopedAdmission.provision(
            tmp_path, policy="D1", model_fingerprint="fixture",
            block_tokens=8, shared_prefix=(5,) * 7,
            sessions={"A": ("u1", "a1")}, authority_key=b"t" * 32,
        )
    ScopedAdmission.provision(
        tmp_path, policy="D1", model_fingerprint="fixture",
        block_tokens=8, shared_prefix=(5,) * 8,
        sessions={"A": ("u1", "a1")}, authority_key=b"t" * 32,
    )
    state = tmp_path / "policy.json"
    state.chmod(0o644)
    with pytest.raises(ValueError, match="owned and private"):
        ScopedAdmission(tmp_path)
