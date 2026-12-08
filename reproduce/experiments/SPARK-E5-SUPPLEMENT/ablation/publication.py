"""Measure AES-GCM and fsync in the same engine-neutral snapshot layout."""

import argparse
import csv
import os
import random
import stat
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from unittest.mock import patch

from kvsec.session_crypto import KeyStore
from kvsec.session_storage import SessionStorage


def sample(chunks, parent, seal):
    record_ns = 0
    open_ns = 0
    sync_ns = {'payload': 0, 'directory': 0}
    real_fsync = os.fsync
    with TemporaryDirectory(dir=parent) as directory:
        storage = SessionStorage(Path(directory), 'synthetic-publication-ablation', KeyStore())
        original_sealer = storage._snapshot_sealer

        def timed_sealer(snapshot_id):
            sealer = original_sealer(snapshot_id)
            seal_chunk = sealer.seal_chunk
            open_chunk = sealer.open_chunk
            # The bypass exists only in this script, for synthetic bytes in a
            # disposable directory. Both variants write the same record sizes.
            overhead = len(seal_chunk('benchmark', 0, 1, b''))

            def serialize(session, index, generation, payload):
                nonlocal record_ns
                start = perf_counter_ns()
                if seal:
                    record = seal_chunk(session, index, generation, payload)
                else:
                    record = payload + bytes(overhead)
                record_ns += perf_counter_ns() - start
                return record

            def materialize(session, index, generation, record):
                nonlocal open_ns
                start = perf_counter_ns()
                if seal:
                    payload = open_chunk(session, index, generation, record)
                else:
                    payload = record[:-overhead]
                open_ns += perf_counter_ns() - start
                return payload

            sealer.seal_chunk = serialize
            sealer.open_chunk = materialize
            return sealer

        def timed_sync(fd):
            kind = 'directory' if stat.S_ISDIR(os.fstat(fd).st_mode) else 'payload'
            start = perf_counter_ns()
            real_fsync(fd)
            sync_ns[kind] += perf_counter_ns() - start

        with patch.object(storage, '_snapshot_sealer', timed_sealer), patch(
            'kvsec.session_storage.os.fsync', timed_sync
        ):
            start = perf_counter_ns()
            reference = storage.save('benchmark', chunks)
            total = perf_counter_ns() - start
        with patch.object(storage, '_snapshot_sealer', timed_sealer):
            start = perf_counter_ns()
            restored = storage.restore('benchmark')
            restore_ns = perf_counter_ns() - start
        if restored != chunks:
            raise RuntimeError('snapshot failed round-trip')
    return dict(
        bytes=reference.file_bytes,
        publication_ms=total / 1e6,
        seal_or_copy_ms=record_ns / 1e6,
        payload_fsync_ms=sync_ns['payload'] / 1e6,
        directory_fsync_ms=sync_ns['directory'] / 1e6,
        other_ms=(total - record_ns - sum(sync_ns.values())) / 1e6,
        warm_restore_ms=restore_ns / 1e6,
        open_or_copy_ms=open_ns / 1e6,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--pairs', type=int, default=12)
    args = parser.parse_args()
    if args.pairs < 2 or args.pairs % 2:
        parser.error('--pairs must be even and at least two')
    rng = random.Random(2952)
    # Same block geometry as the published Spark checkpoint workload.
    chunks = {index: rng.randbytes(2_359_296) for index in range(128)}
    rows = []
    for pair in range(args.pairs):
        measures = [
            dict(pair=pair, order=order, aes_gcm=int(seal),
                 **sample(chunks, args.output.parent, seal))
            for order, seal in enumerate((False, True) if pair % 2 == 0 else (True, False))
        ]
        if measures[0]['bytes'] != measures[1]['bytes']:
            raise RuntimeError('snapshot layouts differ')
        rows.extend(measures)
    with args.output.open('x', newline='') as output:
        writer = csv.DictWriter(output, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
