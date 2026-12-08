import hashlib

import pytest

from kvsec.scoped_store import ScopedObjectStore, SlotScope, read_into_slots
from kvsec.session_crypto import IntegrityError, write_private_file
from kvsec.slot_transfer import SlotTransfer


@pytest.fixture
def store_paths(tmp_path):
    trust, root = tmp_path / "trust", tmp_path / "cache"
    trust.mkdir(mode=0o700)
    write_private_file(trust / "store-master", b"m" * 32)
    return root, trust


@pytest.mark.parametrize("shared", [SlotScope("public", None), SlotScope("shared", "c" * 64)])
def test_revoke_preserves_partner_and_shared_across_store_instances(store_paths, shared):
    root, trust = store_paths
    a, b = SlotScope("private", "a" * 64), SlotScope("private", "b" * 64)
    writer = ScopedObjectStore(root, trust, "model")
    for scope in (a, b, shared):
        writer.add_scope(scope)
    assert writer.store(b"common", shared, "A", b"common data")
    assert not writer.store(b"common", shared, "B", b"common data")
    assert writer.store(b"a", a, "A", b"A-private")
    assert writer.store(b"b", b, "B", b"B-private")

    private_cipher = (root / "61.slot").read_bytes()
    assert private_cipher != b"A-private"
    shared_file = (root / f"{b'common'.hex()}.slot").read_bytes()
    assert (shared_file == b"common data") == (shared.kind == "public")

    coordinator = ScopedObjectStore(root, trust, "model")
    coordinator.revoke_private(a)
    assert not (trust / "mirrors" / ("a" * 64 + ".key")).exists()
    assert (root / "61.slot").read_bytes() == private_cipher
    reader = ScopedObjectStore(root, trust, "model")
    with pytest.raises(IntegrityError, match="no current"):
        reader.read(b"a", a)
    with pytest.raises(IntegrityError, match="no current"):
        reader.read(b"a", b)
    assert reader.read(b"b", b)[0] == b"B-private"
    data, origin = reader.read(b"common", shared)
    assert data == b"common data" and origin.source == "A"

    with pytest.raises(IntegrityError, match="model mismatch"):
        ScopedObjectStore(root, trust, "different model")


def test_public_digest_check_is_atomic_at_destination(store_paths):
    root, trust = store_paths
    public = SlotScope("public", None)
    writer = ScopedObjectStore(root, trust, "model")
    writer.store(b"A", public, "A", b"1234")
    writer.store(b"B", public, "A", b"5678")
    original_file = root / "42.slot"
    assert hashlib.sha256(original_file.read_bytes()).hexdigest() == writer.reference(b"B", public).digest
    original_file.write_bytes(b"0000")

    reader = ScopedObjectStore(root, trust, "model")
    target = bytearray(b"abcdefgh")
    transfer = SlotTransfer((b"A", b"B"), (0, 1), 4)
    with pytest.raises(IntegrityError, match="digest"):
        read_into_slots(reader, memoryview(target), transfer, (public, public))
    assert bytes(target) == b"abcdefgh"


def test_authority_and_scope_metadata_must_match(store_paths):
    root, trust = store_paths
    live = SlotScope("private", "a" * 64)
    other = SlotScope("private", "b" * 64)
    writer = ScopedObjectStore(root, trust, "model")
    writer.add_scope(live)
    writer.add_scope(other)
    writer.store(b"block", live, "A", b"private")
    with pytest.raises(IntegrityError, match="another scope"):
        writer.store(b"block", other, "B", b"data")
    with pytest.raises(ValueError, match="separate"):
        ScopedObjectStore(trust / "cache", trust, "model")


@pytest.mark.parametrize("reason", ("record integrity", "session identity", "generation", "manifest context"))
def test_restore_adapter_leaves_destination_unchanged_on_verifier_rejection(reason):
    class ControlledVerifier:
        def read(self, key, scope):
            if key == b"second":
                raise IntegrityError(reason)
            return b"1234", None

    scope = SlotScope("public", None)
    transfer = SlotTransfer((b"first", b"second"), (0, 1), 4)
    destination = bytearray(b"abcddcba")
    with pytest.raises(IntegrityError, match=reason):
        read_into_slots(ControlledVerifier(), memoryview(destination), transfer, (scope, scope))
    assert destination == b"abcddcba"
