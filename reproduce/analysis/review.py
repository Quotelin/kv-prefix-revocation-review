"""Recompute revision 7 Spark table values and render four figures from the archive."""

import argparse
import csv
import importlib.util
import json
import runpy
import subprocess
import sys
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import median

ANALYSIS = Path(__file__).resolve().parent
RESULTS = ANALYSIS.parents[1] / "results"


def load(relative):
    return json.loads((RESULTS / relative).read_text())


def rows(relative):
    with (RESULTS / relative).open(newline="") as source:
        return list(csv.DictReader(source))


def medians(records, key, metric):
    groups = defaultdict(list)
    for record in records:
        groups[key(record)].append(Decimal(record[metric]))
    return {key: median(samples) for key, samples in groups.items()}


def write_table(out, number, fields, values):
    with (out / f"table-{number}.csv").open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(values)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def compare_printed(actual, expected):
    quantized = [Decimal(value).quantize(Decimal(reference))
                 for value, reference in zip(actual, expected, strict=True)]
    check(quantized == list(map(Decimal, expected)), f"Printed values differ: {quantized} versus {expected}")


def tables(out):
    engine = rows("engine/summary.csv")
    check([int(row["gpu_promoted_blocks"]) for row in engine] == [144, 0, 0, 0],
          "Unexpected Table 2 load counts")
    check([int(row["computed_tokens"]) for row in engine] == [0, 2304, 2304, 0],
          "Unexpected Table 2 recomputation counts")
    check(engine[-1]["engine_error"] == "EngineDeadError" and engine[-1]["scheduler_samples"] == "0",
          "Unexpected engine retirement")
    check(all(x["passed"] for x in load("fit/adapter-rejection.json")["cases"].values()),
          "A verifier case failed")
    write_table(out, 2, ("case", "loads", "computed_tokens", "outcome"),
                [(r["phase"], r["gpu_promoted_blocks"], r["computed_tokens"], r["outcome"]) for r in engine])

    restore = rows("restore/paired-samples.csv")
    labels = ("stock_restore_ms", "managed_restore_ms", "recompute_ms")
    timings = [median(medians(restore, lambda r: r["round"], name).values()) for name in labels]
    compare_printed(timings, ("127", "246", "425"))
    write_table(out, 3, ("native_ms", "protected_ms", "recompute_ms"), [timings])

    conditions = (("host-tier", "cpu", "dram"), ("host-tier", "cpu", "cold"),
                  ("gpu-tier", "gpu", "gpu"), ("gpu-tier", "gpu", "cold"))
    memory = [medians([r for r in rows(f"{subdir}/{name}-samples.csv") if r["condition"] == condition],
                      lambda r: r["prompt_tokens"], "ttft_ms")
              for subdir, name, condition in conditions]
    memory_rows = [(tokens, *(item[tokens] for item in memory)) for tokens in ("2048", "8192")]
    compare_printed(memory_rows[0][1:], ("95.2", "423", "81.4", "410"))
    compare_printed(memory_rows[1][1:], ("117", "1.76E3", "91.0", "1.74E3"))
    write_table(out, 4, ("prompt_tokens", "host_hit_ms", "host_cold_ms", "gpu_hit_ms", "gpu_cold_ms"),
                memory_rows)

    publication = medians(rows("publication/samples.csv"),
                          lambda r: (r["route"], r["round"]), "publication_ms")
    published = []
    for route in ("native", "native-sync", "protected"):
        group = [value for (name, _), value in publication.items() if name == route]
        published.append((route, median(group), min(group), max(group)))
    compare_printed([value[1] for value in published], ("78.9", "101", "370"))
    write_table(out, 5, ("route", "median_ms", "min_round_ms", "max_round_ms"), published)
    command = (sys.executable, ANALYSIS.parent / "experiments/E5b_publication_breakdown/analyze_paired.py",
               RESULTS / "publication")
    bootstrap = subprocess.check_output(command, text=True)
    check(bootstrap == (RESULTS / "publication/paired-bootstrap.csv").read_text(),
          "Table 5 paired intervals differ")
    (out / "publication-bootstrap.csv").write_text(bootstrap)

    sharing = [row for row in rows("sharing/pairs.csv") if row["timing_qualified"] == "True"]
    fields = ("saved_percent", "writer_D2_user_hits", "writer_paired_median_delta_ms",
              "reader_paired_median_delta_ms")
    metrics = [medians(sharing, lambda r: r["tenants"], field) for field in fields]
    pairs = [(tenant, *(item[tenant] for item in metrics)) for tenant in ("2", "4", "8")]
    check(len(sharing) == 9, "Unexpected paired tenant coverage")
    for pair, expected in zip(pairs, (("77.8", "14", "-327", "0.0"),
                                      ("66.7", "12", "-308", "-6.3"),
                                      ("44.4", "8", "-134", "1.8")), strict=True):
        compare_printed(pair[1:], expected)
    write_table(out, 7, ("tenants", *fields), pairs)

    grid = rows("scale-combined/qualified-cell-costs.csv")
    key = lambda r: (r["sessions"], r["prefix_tokens"], r["policy"])
    aggregates = medians(grid, key, "paired_reader_ttft_minus_D0_median_ms")
    geometry = rows("scale-combined/qualified-by-geometry.csv")
    check(len(grid) == 27 * 4 and len(geometry) == 27, "Unexpected qualified scale denominator")
    for value in geometry:
        check(abs(aggregates[key(value)] - Decimal(value["median_seed_paired_ttft_ms"])) < Decimal("0.000001"),
              f"Different TTFT aggregate at {key(value)}")
    compare_printed((aggregates["64", "32768", p] for p in ("D1", "D2-user", "D3")),
                    ("-9.38E3", "-7.91E3", "-6.18E3"))
    write_table(out, 8, ("sessions", "prefix_tokens", "policy", "median_paired_ttft_ms"),
                [(*key(r), aggregates[key(r)]) for r in geometry])


def figures(out):
    subprocess.run([sys.executable, ANALYSIS / "plot_trust_boundary.py", out / "trust-boundary.pdf"],
                   check=True)
    source = runpy.run_path(str(ANALYSIS / "analyze_revision.py"))
    settings = source["fit"].__globals__
    settings.update(ROOT=RESULTS.parent, CLEAN=RESULTS / "fit",
                    CPU_SWEEP=RESULTS / "crossover/crossover-summary.csv",
                    CPU_CONTROL=RESULTS / "host-tier/cpu-summary.csv",
                    AES=RESULTS / "ablation/spark-arm-aes-gcm-cpu-5.csv")
    payload = source["payload_check"](RESULTS / "fit/qwen3-8b-config.json")
    fit = source["fit"](payload, out / "crossover-fit.pdf")
    archived = load("fit/analysis.json")["host_fit"]
    for name in ("intercept_ms", "combined_slope_ms_per_token", "predicted_break_even_tokens"):
        check(abs(archived[name] - fit[name]) < 1e-9, f"Figure 2 fit differs: {name}")
    (out / "crossover-fit.json").write_text(json.dumps(fit, indent=2) + "\n")

    spec = importlib.util.spec_from_file_location("scale", ANALYSIS / "plot_scale_revision.py")
    scale = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scale)
    scale.PAPER = out
    original = scale.coverage(RESULTS / "scale-original/coverage.csv")
    combined = scale.coverage(RESULTS / "scale-combined/coverage.csv")
    check((sum(original.values()), sum(combined.values())) == (12, 27),
          "Figure 3 coverage counts differ")
    costs = scale.reader_deltas(RESULTS / "scale-combined/qualified-cell-costs.csv")
    with scale.plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9}):
        scale.plot_coverage(original, combined, False)
        scale.plot_reader(costs, False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    output = options.out.resolve()
    output.mkdir(parents=True)
    tables(output)
    figures(output)
    report = {
        "recomputed_tables": [2, 3, 4, 5, 7, 8],
        "design_tables": [1, 6],
        "regenerated_figures": [1, 2, 3, 4],
        "scale_qualified": {"original": 12, "combined": 27},
        "status": "PASS",
    }
    (output / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
