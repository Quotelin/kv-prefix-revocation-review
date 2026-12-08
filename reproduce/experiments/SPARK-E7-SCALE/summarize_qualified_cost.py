"""Reduce each qualified four-policy cell to per-policy descriptive metrics."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEFAULT_COVERAGE = HERE / "results/full-matrix/coverage.csv"
POLICIES = ("D0", "D1", "D2-user", "D3")


def csv_rows(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def json_record(path):
    return json.loads(path.read_text())


def observations(cell):
    scoped = REPO / cell["scoped_run"]
    matched = REPO / cell["matched_run"]
    if any(cell[f"{stage}_exit_code"] != "0" for stage in ("scoped", "d3", "matched")):
        raise ValueError("a qualified cell must have successful stage exits")
    by_policy = {row["policy"]: row for row in csv_rows(scoped / "summary.csv")}
    if set(by_policy) != set(POLICIES[:-1]):
        raise ValueError("scoped summary does not contain the three planned policies")
    d3 = json_record(matched / "summary.json")
    if d3["exact_output_match_across_four_policies"] is not True:
        raise ValueError("D3 outputs did not qualify")
    timing = json_record(matched / "timing-summary.json")
    if timing["matched_run"] != scoped.name or timing["d3_run"] != d3["run"]:
        raise ValueError("matched report references inconsistent run identities")
    if timing["fixture_sha256"] != d3["manifest"]["fixture_sha256"]:
        raise ValueError("matched report references a different fixture")

    coordinates = {key: int(cell[key]) for key in ("sessions", "prefix_tokens", "seed")}
    reader_pairs = [row for row in csv_rows(matched / "timing-samples.csv")
                    if row["phase"] == "reader" and row["peer"] == "D0"]
    if len(reader_pairs) != int(by_policy["D0"]["reader_requests"]):
        raise ValueError("matched D3 reader timing denominator is inconsistent")
    d3_readers = [row for row in csv_rows(matched / "samples.csv") if row["phase"] == "reader"]
    if [(row["session"], row["turn"]) for row in d3_readers] != [
        (row["session"], row["turn"]) for row in reader_pairs
    ]:
        raise ValueError("matched D3 provenance does not align with reader timing endpoints")
    result = {
        "reader_requests": len(reader_pairs),
        "proven_fs_reader_requests": sum(int(row["verified_fs_tokens"]) > 0 for row in d3_readers),
        "proven_cross_session_reader_requests": d3["proven_other_session_reader_requests"],
        "reader_cross_session_tokens": d3["reader_other_session_tokens"],
        "reader_ttft_median_ms": f"{median(float(row['d3_ms']) for row in reader_pairs):.6f}",
        "paired_reader_ttft_minus_D0_median_ms":
            f"{median(float(row['d3_minus_peer_ms']) for row in reader_pairs):.6f}",
        "writer_logical_bytes": d3["inventory"]["writer"]["logical_bytes"],
        "final_logical_bytes": d3["inventory"]["reader"]["logical_bytes"],
        "final_allocated_bytes": d3["inventory"]["reader"]["allocated_bytes"],
        "final_objects": d3["inventory"]["reader"]["objects"],
    }
    by_policy["D3"] = result
    for policy in POLICIES:
        yield {
            **coordinates,
            "policy": policy,
            **{key: by_policy[policy][key] for key in result},
            "fixture_sha256": timing["fixture_sha256"],
            "scoped_run": cell["scoped_run"],
            "d3_run": cell["d3_run"],
            "matched_run": cell["matched_run"],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage", type=Path, default=DEFAULT_COVERAGE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [row for cell in csv_rows(args.coverage) if cell["status"] == "pass"
            for row in observations(cell)]
    if not rows:
        raise ValueError("coverage table contains no qualified cells")
    with args.out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
