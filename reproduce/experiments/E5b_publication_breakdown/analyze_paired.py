"""Compute publication bootstrap intervals from the frozen process triplets."""

import argparse
import csv
import json
import sys
from decimal import Decimal
from itertools import permutations, product
from pathlib import Path
from statistics import median


ROUTES = ("native", "native-sync", "protected")
CONTRASTS = (("native-sync", "native"), ("protected", "native-sync"))


def percentile(values, quantile):
    position = (len(values) - 1) * quantile
    lower = int(position)
    return values[lower] + (position - lower) * (values[lower + 1] - values[lower])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    config = json.loads((args.archive / "config.json").read_text())
    orders = [tuple(order) for order in config["route_orders"]]
    with (args.archive / "round-medians.csv").open(newline="") as stream:
        rounds = list(csv.DictReader(stream))
    if len(orders) != 6 or set(orders) != set(permutations(ROUTES)):
        raise ValueError("Expected each of the six route orders exactly once")
    if [int(row["round"]) for row in rounds] != list(range(1, len(orders) + 1)):
        raise ValueError("Round medians must match the configured order")

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("candidate", "baseline", "triplets", "confidence_percent", "resamples",
                     "paired_median_ms", "order_stratified_lower_ms", "order_stratified_upper_ms"))
    for candidate, baseline in CONTRASTS:
        column = f"{candidate}_minus_{baseline}_ms"
        differences = [Decimal(row[column]) for row in rounds]
        first = [value for order, value in zip(orders, differences, strict=True)
                 if order.index(candidate) < order.index(baseline)]
        last = [value for order, value in zip(orders, differences, strict=True)
                if order.index(candidate) > order.index(baseline)]
        draws = sorted(median(a + b) for a, b in product(
            product(first, repeat=len(first)), product(last, repeat=len(last))))
        lo, hi = (percentile(draws, Decimal(q)) for q in (".025", ".975"))
        writer.writerow((candidate, baseline, len(rounds), 95, len(draws),
                         f"{median(differences):.7f}", f"{lo:.7f}", f"{hi:.7f}"))


if __name__ == "__main__":
    main()
