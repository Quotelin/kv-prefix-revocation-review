"""Microbenchmark: AES-256-GCM seal/open throughput for KV-sized chunks.

Usage:  python -m kvsec.bench_crypto [--repeats 20] [--out results.csv]
Compare the reported GB/s with the SSD read/write bandwidth measured in E0.
"""
from __future__ import annotations

import argparse
import csv
import os
import platform
import random
import statistics
import sys
import time

from .session_crypto import KeyStore, SessionSealer

SIZES = [256 * 1024, 1 << 20, 4 << 20, 16 << 20, 64 << 20]


def bench(size: int, repeats: int, seed: int | None = None) -> dict:
    ks = KeyStore()
    ks.create("bench")
    s = SessionSealer(ks, "bench-model")
    data = os.urandom(size) if seed is None else random.Random(seed).randbytes(size)
    blob = s.seal_chunk("bench", 0, 1, data)  # warm-up
    enc, dec = [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        blob = s.seal_chunk("bench", 0, 1, data)
        t1 = time.perf_counter()
        s.open_chunk("bench", 0, 1, blob)
        t2 = time.perf_counter()
        enc.append(size / (t1 - t0) / 1e9)
        dec.append(size / (t2 - t1) / 1e9)
    return {
        "chunk_bytes": size,
        "seal_GBps_median": round(statistics.median(enc), 3),
        "open_GBps_median": round(statistics.median(dec), 3),
        "repeats": repeats,
        "machine": platform.machine(),
        "python": sys.version.split()[0],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--out", default="")
    ap.add_argument("--seed", type=int, help="Seed for the synthetic payload")
    args = ap.parse_args()
    rows = [bench(sz, args.repeats, args.seed) for sz in SIZES]
    w = csv.DictWriter(sys.stdout, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
    if args.out:
        with open(args.out, "w", newline="") as f:
            w2 = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w2.writeheader()
            w2.writerows(rows)


if __name__ == "__main__":
    main()
