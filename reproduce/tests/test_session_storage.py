import stat

import pytest

from kvsec import IntegrityError, KeyStore
from kvsec.session_storage import SessionStorage


def test_snapshot_round_trip_and_replacement(tmp_path):
    storage = SessionStorage(tmp_path, "model", KeyStore())
    payload = b"synthetic session payload"
    first = storage.save("session", {9: payload, 1: b"prefix"})
    assert storage.restore("session") == {1: b"prefix", 9: payload}
    (snapshot,) = tmp_path.glob("*.kvs")
    assert stat.S_IMODE(snapshot.stat().st_mode) == 0o600
    assert payload not in snapshot.read_bytes()

    second = storage.save("session", {1: b"new prefix"})
    assert second.generation == first.generation + 1
    assert storage.restore("session") == {1: b"new prefix"}
    assert not snapshot.exists()
    with pytest.raises(IntegrityError, match="stale"):
        storage.restore("session", reference=first)


def test_reopen_requires_current_trusted_reference(tmp_path):
    cache = tmp_path / "cache"
    key_dir = tmp_path / "key-mirror"
    master_key = b"m" * 32
    storage = SessionStorage(cache, "model", KeyStore(key_dir, master_key=master_key))
    stale = storage.save("session", {0: b"before"})
    current = storage.save("session", {0: b"after", 1: b"prefix"})
    del storage

    recovered = SessionStorage(cache, "model", KeyStore(key_dir, master_key=master_key))
    with pytest.raises(KeyError, match="no trusted snapshot reference"):
        recovered.restore("session")
    with pytest.raises(IntegrityError, match="trusted recovery anchor"):
        recovered.restore("session", reference=stale)
    assert recovered.restore("session", reference=current) == {0: b"after", 1: b"prefix"}


def test_delete_removes_keys_even_when_ciphertext_is_retained(tmp_path):
    cache = tmp_path / "cache"
    key_dir = tmp_path / "key-mirror"
    master_key = b"m" * 32
    storage = SessionStorage(cache, "model", KeyStore(key_dir, master_key=master_key))
    reference = storage.save("session", {0: b"synthetic data"})
    (snapshot,) = cache.glob("*.kvs")
    retained_ciphertext = snapshot.read_bytes()
    storage.delete("session")
    assert not snapshot.exists()
    assert not list(key_dir.glob("*.key"))

    snapshot.write_bytes(retained_ciphertext)
    reopened = SessionStorage(cache, "model", KeyStore(key_dir, master_key=master_key))
    with pytest.raises(IntegrityError, match="key mirror unavailable"):
        reopened.restore("session", reference=reference)


def test_incomplete_snapshot_is_rejected(tmp_path):
    storage = SessionStorage(tmp_path, "model", KeyStore())
    storage.save("session", {0: b"part one", 1: b"part two"})
    (snapshot,) = tmp_path.glob("*.kvs")
    snapshot.write_bytes(snapshot.read_bytes()[:-1])
    with pytest.raises(IntegrityError, match="committed size"):
        storage.restore("session")


def test_save_sync_failure_preserves_current_snapshot(tmp_path, monkeypatch):
    storage = SessionStorage(tmp_path, "model", KeyStore())
    reference = storage.save("session", {0: b"before"})

    def fail_sync(descriptor):
        raise OSError("sync unavailable")

    monkeypatch.setattr("kvsec.session_storage.os.fsync", fail_sync)
    with pytest.raises(OSError, match="sync unavailable"):
        storage.save("session", {0: b"after"})
    assert storage.restore("session", reference=reference) == {0: b"before"}
    assert len(list(tmp_path.iterdir())) == 1


def test_key_state_failure_preserves_current_snapshot(tmp_path, monkeypatch):
    keys = KeyStore()
    storage = SessionStorage(tmp_path, "model", keys)
    reference = storage.save("session", {0: b"before"})

    def fail_counter(session_id):
        raise OSError("key state unavailable")

    monkeypatch.setattr(keys, "bump_manifest", fail_counter)
    with pytest.raises(OSError, match="key state unavailable"):
        storage.save("session", {0: b"after"})
    assert storage.restore("session", reference=reference) == {0: b"before"}
    storage.delete("session")
    assert not list(tmp_path.glob("*.kvs"))


def test_queued_save_cannot_overwrite_newer_or_deleted_snapshot(tmp_path):
    storage = SessionStorage(tmp_path, "model", KeyStore())
    first = storage.save("session", {0: b"before"})
    second = storage.save("session", {0: b"after"}, expected_reference=first)
    with pytest.raises(IntegrityError, match="stale"):
        storage.save("session", {0: b"queued"}, expected_reference=first)
    assert storage.restore("session") == {0: b"after"}

    storage.delete("session")
    with pytest.raises(IntegrityError, match="stale"):
        storage.save("session", {0: b"queued"}, expected_reference=second)
    assert not list(tmp_path.glob("*.kvs"))
