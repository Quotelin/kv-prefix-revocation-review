"""Aggregate qualified four-policy cells without combining different geometries."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

POLICIES = ("D0", "D1", "D2-user", "D3")


def aggregate(source):
    by_cell = defaultdict(dict)
    with source.open(newline="") as stream:
        for row in csv.DictReader(stream):
            cell = tuple(int(row[key]) for key in ("sessions", "prefix_tokens", "seed"))
            if row["policy"] in by_cell[cell]:
                raise ValueError(f"duplicate policy at {cell}")
            by_cell[cell][row["policy"]] = row
    by_geometry = defaultdict(list)
    for (sessions, prefix, seed), policies in by_cell.items():
        if set(policies) != set(POLICIES):
            raise ValueError(f"missing policy at {(sessions, prefix, seed)}")
        baseline = int(policies["D0"]["final_logical_bytes"])
        for policy in POLICIES[1:]:
            row = policies[policy]
            savings = (1 - int(row["final_logical_bytes"]) / baseline) * 100
            change = float(row["paired_reader_ttft_minus_D0_median_ms"])
            by_geometry[sessions, prefix, policy].append((savings, change))
    return [
        {"sessions": sessions, "prefix_tokens": prefix, "policy": policy, "qualified_seeds": len(values),
         "median_storage_saved_pct": median(value[0] for value in values),
         "median_seed_paired_ttft_ms": median(value[1] for value in values)}
        for (sessions, prefix, policy), values in sorted(by_geometry.items())
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qualified_cells", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    rows = aggregate(args.qualified_cells)
    with args.out.open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
