"""Probe host-side filesystem layout and buffering on one matched KV payload."""

import argparse
import csv
import json
import mmap
import os
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import median
from threading import local
from time import perf_counter_ns

from kvsec import KeyStore
from kvsec.session_storage import SessionStorage
from kvsec.vllm_managed import read_checkpoint


class BlockReader:
    """Reuse one page-aligned buffer per reader thread."""

    def __init__(self, block_bytes):
        self.block_bytes = block_bytes
        self._buffers = local()

    def buffer(self):
        if not hasattr(self._buffers, "mapping"):
            self._buffers.mapping = mmap.mmap(-1, self.block_bytes)
        return self._buffers.mapping

    def split(self, path, flags):
        descriptor = os.open(path, os.O_RDONLY | flags)
        try:
            size = os.readv(descriptor, [self.buffer()])
        finally:
            os.close(descriptor)
        if size != self.block_bytes:
            raise RuntimeError("short read in split I/O probe")
        return size

    def packed(self, descriptor, index):
        size = os.preadv(descriptor, [self.buffer()], index * self.block_bytes)
        if size != self.block_bytes:
            raise RuntimeError("short read in packed I/O probe")
        return size


def write_payload(path, payloads):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as target:
        for payload in payloads:
            target.write(payload)
        target.flush()
        os.fsync(target.fileno())


def payload_hash(paths):
    fingerprint = sha256()
    for path in paths:
        with path.open("rb") as source:
            for data in iter(lambda: source.read(1 << 20), b""):
                fingerprint.update(data)
    return fingerprint.hexdigest()


def open_fixture(run, trust):
    population = json.loads((run / "managed-populate.json").read_text())
    config = json.loads((run / "config.json").read_text())
    scope = f"e5-{config['prompt_seeds'][0]}"
    state = trust / scope
    reference, keys = read_checkpoint(state)
    layout = population["model_layout"]
    identity = ":".join(("qwen", layout["declared_revision"], layout["config_sha256"], "BF16", "TP1"))
    storage = SessionStorage(
        run / "managed", identity, KeyStore(state / "mirrors", master_key=(state / "master").read_bytes())
    )
    chunks = storage.restore(scope, reference=reference)
    count = population["expected_blocks"]
    block_bytes = layout["block_bytes"]
    if len(keys) != count or set(chunks) != set(range(count + 1)):
        raise RuntimeError("managed snapshot did not contain the expected inventory")
    payloads = [chunks[index] for index in range(1, count + 1)]
    if any(len(payload) != block_bytes for payload in payloads):
        raise RuntimeError("managed block shape does not match stock block size")
    if not hasattr(os, "O_DIRECT") or block_bytes % mmap.PAGESIZE:
        raise RuntimeError("direct-I/O probe requires page-aligned Linux blocks")
    return storage, scope, reference, payloads, block_bytes


def probe(run, trust):
    config = json.loads((run / "repeat-config.json").read_text())
    storage, scope, reference, payloads, block_bytes = open_fixture(run, trust)
    fixture = run / "io-fixture"
    fixture.mkdir(mode=0o700)
    paths = [fixture / f"{index}.bin" for index in range(len(payloads))]
    packed = fixture / "packed"
    for path, payload in zip(paths, payloads, strict=True):
        write_payload(path, [payload])
    write_payload(packed, payloads)
    fingerprint = sha256()
    for payload in payloads:
        fingerprint.update(payload)
    expected_hash = fingerprint.hexdigest()
    if payload_hash(paths) != expected_hash or payload_hash([packed]) != expected_hash:
        raise RuntimeError("split and packed I/O fixtures do not contain the same KV payload")
    block_count = len(payloads)
    del payloads
    expected = block_count * block_bytes
    reader = BlockReader(block_bytes)
    rng = Random(config["probe_seed"])
    workers_count = config["stock_io_workers"]
    split_direct = f"split_direct_{workers_count}"
    split_buffered = f"split_buffered_{workers_count}"
    packed_buffered = f"packed_buffered_{workers_count}"

    def packed_materialized():
        with packed.open("rb") as source:
            blocks = {index: source.read(block_bytes) for index in range(block_count)}
        return sum(map(len, blocks.values()))

    def sealed_materialized():
        blocks = storage.restore(scope, reference=reference)
        return sum(len(blocks[index]) for index in range(1, block_count + 1))

    samples = []
    with ThreadPoolExecutor(max_workers=workers_count) as workers:
        def split(flags):
            return sum(workers.map(lambda path: reader.split(path, flags), paths))

        def packed_parallel():
            descriptor = os.open(packed, os.O_RDONLY)
            try:
                return sum(workers.map(lambda index: reader.packed(descriptor, index), range(block_count)))
            finally:
                os.close(descriptor)

        modes = {
            split_direct: lambda: split(os.O_DIRECT),
            split_buffered: lambda: split(0),
            packed_buffered: packed_parallel,
            "packed_materialized_1": packed_materialized,
            "sealed_materialized_1": sealed_materialized,
        }
        for operation in modes.values():
            if operation() != expected:
                raise RuntimeError("I/O probe warm-up moved an unexpected byte count")
        for sweep in range(1, config["probe_repeats"] + 1):
            order = list(modes)
            rng.shuffle(order)
            for position, mode in enumerate(order, 1):
                start = perf_counter_ns()
                logical_bytes = modes[mode]()
                elapsed = (perf_counter_ns() - start) / 1e6
                if logical_bytes != expected:
                    raise RuntimeError("I/O probe moved an unexpected byte count")
                samples.append({
                    "sweep": sweep, "position": position, "mode": mode,
                    "logical_bytes": logical_bytes, "elapsed_ms": round(elapsed, 6),
                })
    with (run / "io-samples.csv").open("x", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(samples[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(samples)
    by_sweep = {
        sweep: {row["mode"]: row["elapsed_ms"] for row in samples if row["sweep"] == sweep}
        for sweep in range(1, config["probe_repeats"] + 1)
    }
    contrasts = {}
    for left, right in (
        (split_buffered, split_direct),
        (packed_buffered, split_buffered),
        ("sealed_materialized_1", "packed_materialized_1"),
    ):
        differences = [record[left] - record[right] for record in by_sweep.values()]
        contrasts[f"{left}_minus_{right}"] = {
            "median_ms": round(median(differences), 6),
            "range_ms": [round(min(differences), 6), round(max(differences), 6)],
        }
    summary = {
        "run": run.name, "block_count": block_count, "block_bytes": block_bytes,
        "logical_bytes_per_read": expected, "sweeps": config["probe_repeats"],
        "matched_payload_sha256": expected_hash,
        "stock_io_workers": workers_count,
        "median_elapsed_ms": {
            mode: round(median(row["elapsed_ms"] for row in samples if row["mode"] == mode), 6)
            for mode in modes
        },
        "paired_contrasts_ms": contrasts,
        "scope": "Warm host-only I/O on the same synthetic BF16 KV payload on the run filesystem",
    }
    (run / "io-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("trust", type=Path)
    args = parser.parse_args()
    probe(args.run, args.trust)
