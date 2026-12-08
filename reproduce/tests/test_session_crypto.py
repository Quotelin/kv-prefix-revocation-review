import os
import stat

import pytest

from kvsec import IntegrityError, KeyStore, SessionSealer, write_private_file


@pytest.fixture
def sealer():
    ks = KeyStore()
    ks.create("s1")
    ks.create("s2")
    return SessionSealer(ks, "model-A")


def test_roundtrip(sealer):
    data = os.urandom(4096)
    assert sealer.open_chunk("s1", 0, 1, sealer.seal_chunk("s1", 0, 1, data)) == data


def test_tamper_detected(sealer):
    blob = bytearray(sealer.seal_chunk("s1", 0, 1, b"x" * 1024))
    blob[100] ^= 0x01
    with pytest.raises(IntegrityError):
        sealer.open_chunk("s1", 0, 1, bytes(blob))


def test_splice_across_index_detected(sealer):
    blob = sealer.seal_chunk("s1", 3, 1, b"chunk3")
    with pytest.raises(IntegrityError):
        sealer.open_chunk("s1", 4, 1, blob)


def test_splice_across_session_detected(sealer):
    blob = sealer.seal_chunk("s2", 0, 1, b"other session")
    with pytest.raises(IntegrityError):
        sealer.open_chunk("s1", 0, 1, blob)


def test_replay_old_version_detected(sealer):
    old = sealer.seal_chunk("s1", 0, 1, b"old")
    sealer.seal_chunk("s1", 0, 2, b"new")
    with pytest.raises(IntegrityError):
        sealer.open_chunk("s1", 0, 2, old)


def test_wrong_model_detected(sealer):
    blob = sealer.seal_chunk("s1", 0, 1, b"data")
    other = SessionSealer(sealer.ks, "model-B")
    with pytest.raises(IntegrityError):
        other.open_chunk("s1", 0, 1, blob)


def test_crypto_shredding(sealer):
    blob = sealer.seal_chunk("s1", 0, 1, b"secret FAKE-API-KEY-123")
    sealer.ks.shred("s1")
    assert not sealer.ks.has("s1")
    with pytest.raises(KeyError):
        sealer.open_chunk("s1", 0, 1, blob)


def test_nonces_unique(sealer):
    nonces = {sealer.seal_chunk("s1", 0, 1, b"same")[5:17] for _ in range(1000)}
    assert len(nonces) == 1000


def test_manifest_roundtrip_and_rollback(sealer):
    m1 = sealer.seal_manifest("s1", {0: 1, 1: 1})
    m2 = sealer.seal_manifest("s1", {0: 2, 1: 1})
    assert sealer.open_manifest("s1", m2) == {0: 2, 1: 1}
    with pytest.raises(IntegrityError):
        sealer.open_manifest("s1", m1)  # rollback to an older manifest


def test_private_file_mode(tmp_path):
    old = os.umask(0o000)
    try:
        p = tmp_path / "chunk.bin"
        write_private_file(p, b"abc")
        assert stat.S_IMODE(p.stat().st_mode) == 0o600
    finally:
        os.umask(old)


def test_tmpfs_mirror_shred(tmp_path):
    ks = KeyStore(tmpfs_dir=tmp_path / "keys")
    ks.create("s9")
    keyfile = tmp_path / "keys" / "s9.key"
    assert keyfile.exists() and stat.S_IMODE(keyfile.stat().st_mode) == 0o600
    ks.shred("s9")
    assert not keyfile.exists()


def test_manifest_selects_current_chunk_version(sealer):
    oldest = sealer.seal_chunk("s1", 0, 1, b"first version")
    latest = sealer.seal_chunk("s1", 0, 2, b"second version")
    manifest = sealer.seal_manifest("s1", {0: 2})
    assert sealer.open_current_chunk("s1", 0, manifest, latest) == b"second version"
    with pytest.raises(IntegrityError):
        sealer.open_current_chunk("s1", 0, manifest, oldest)
    with pytest.raises(IntegrityError, match="chunk missing"):
        sealer.open_current_chunk("s1", 1, manifest, latest)


@pytest.mark.parametrize("master_key", [None, b"k" * 32])
def test_restore_recovers_current_key_and_manifest(tmp_path, master_key):
    store = KeyStore(tmpfs_dir=tmp_path, master_key=master_key)
    store.create("s1")
    original = SessionSealer(store, "model-A")
    chunk = original.seal_chunk("s1", 0, 5, b"cache contents")
    manifest = original.seal_manifest("s1", {0: 5})
    anchor = store.recovery_anchor("s1")
    if master_key is not None:
        assert store.key_bytes("s1") not in (tmp_path / "s1.key").read_bytes()

    recovered_store = KeyStore(tmpfs_dir=tmp_path, master_key=master_key)
    recovered_store.restore("s1", expected_anchor=anchor)
    recovered = SessionSealer(recovered_store, "model-A")
    assert recovered.open_current_chunk("s1", 0, manifest, chunk) == b"cache contents"
    recovered_store.shred("s1")
    assert not recovered_store.has("s1")
    with pytest.raises(FileNotFoundError):
        KeyStore(tmpfs_dir=tmp_path, master_key=master_key).restore("s1", expected_anchor=anchor)


def test_wrapped_recovery_requires_correct_master_and_anchor(tmp_path):
    store = KeyStore(tmpfs_dir=tmp_path, master_key=b"k" * 32)
    store.create("s1")
    old_generation = store.recovery_anchor("s1")
    SessionSealer(store, "model-A").seal_manifest("s1", {})
    current_generation = store.recovery_anchor("s1")

    wrong_key = KeyStore(tmpfs_dir=tmp_path, master_key=b"x" * 32)
    with pytest.raises(IntegrityError, match="wrapped key authentication failed"):
        wrong_key.restore("s1", expected_anchor=current_generation)
    assert not wrong_key.has("s1")

    stale_anchor = KeyStore(tmpfs_dir=tmp_path, master_key=b"k" * 32)
    with pytest.raises(IntegrityError, match="trusted recovery anchor"):
        stale_anchor.restore("s1", expected_anchor=old_generation)
    assert not stale_anchor.has("s1")


def test_recreating_session_does_not_reuse_recovery_anchor(tmp_path):
    store = KeyStore(tmpfs_dir=tmp_path, master_key=b"k" * 32)
    store.create("s1")
    previous_anchor = store.recovery_anchor("s1")
    store.shred("s1")
    store.create("s1")
    recovered = KeyStore(tmpfs_dir=tmp_path, master_key=b"k" * 32)
    with pytest.raises(IntegrityError, match="trusted recovery anchor"):
        recovered.restore("s1", expected_anchor=previous_anchor)


def test_mirror_failure_keeps_old_manifest_current(tmp_path, monkeypatch):
    store = KeyStore(tmpfs_dir=tmp_path)
    store.create("s1")
    sealer = SessionSealer(store, "model-A")
    current = sealer.seal_manifest("s1", {0: 1})
    before = store.recovery_anchor("s1")

    def fail_mirror(*args):
        raise OSError("mirror unavailable")

    monkeypatch.setattr("kvsec.session_crypto.write_private_file", fail_mirror)
    with pytest.raises(OSError, match="mirror unavailable"):
        sealer.seal_manifest("s1", {0: 2})
    assert store.recovery_anchor("s1") == before
    assert sealer.open_manifest("s1", current) == {0: 1}
