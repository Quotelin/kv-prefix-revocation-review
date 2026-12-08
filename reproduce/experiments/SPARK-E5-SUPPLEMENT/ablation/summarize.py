"""Reduce counterbalanced same-layout snapshot measurements by paired run."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    args = parser.parse_args()
    with args.input.open(newline='') as source:
        rows = list(csv.DictReader(source))
    pairs = {}
    for row in rows:
        variants = pairs.setdefault(row['pair'], {})
        if row['aes_gcm'] in variants:
            raise ValueError(f"duplicate variant in pair {row['pair']}")
        variants[row['aes_gcm']] = row
    if set(map(len, pairs.values())) != {2}:
        raise ValueError('incomplete pairs')
    byte_counts = {int(row['bytes']) for row in rows}
    if len(byte_counts) != 1:
        raise ValueError('mismatched layout size')
    fields = [column for column in rows[0] if column.endswith('_ms')]
    metrics = {}
    for field in fields:
        paired = [(float(v['0'][field]), float(v['1'][field])) for v in pairs.values()]
        differences = [on - off for off, on in paired]
        metrics[field] = {
            'copy_median': median(off for off, _ in paired),
            'aes_gcm_median': median(on for _, on in paired),
            'paired_delta_median': median(differences),
            'paired_delta_range': [min(differences), max(differences)],
        }
    print(json.dumps({'pairs': len(pairs), 'snapshot_bytes': byte_counts.pop(),
                      'metrics_ms': metrics}, indent=2))


if __name__ == '__main__':
    main()
