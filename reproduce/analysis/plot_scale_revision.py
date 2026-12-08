"""Plot matched row-wise Spark qualification and reader TTFT."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.ticker import MaxNLocator


PAPER = Path(__file__).resolve().parents[1]
RESULTS = PAPER.parent / "experiments/SPARK-E7-SCALE/results"
SESSIONS = (4, 16, 64)
PREFIXES = (2048, 8192, 32768)
POLICIES = (("D1", "#10586f", "o"), ("D2-user", "#ab511e", "s"), ("D3", "#5b508e", "^"))


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def coverage(path):
    coordinates = set()
    counts = defaultdict(int)
    for row in read_rows(path):
        key = tuple(int(row[field]) for field in ("sessions", "prefix_tokens", "seed"))
        if key in coordinates or row["status"] not in {"pass", "unqualified"}:
            raise ValueError(f"invalid or repeated completed cell: {key}")
        coordinates.add(key)
        counts[key[:2]] += row["status"] == "pass"
    expected = {(n, p, seed) for n in SESSIONS for p in PREFIXES for seed in (1, 2, 3)}
    if coordinates != expected:
        raise ValueError("expected all preregistered Spark scale cells")
    return counts


def save(figure, stem, chinese):
    dest = PAPER / ("zh-TW/figures" if chinese else "figures")
    dest.mkdir(parents=True, exist_ok=True)
    if chinese:
        figure.savefig(dest / f"{stem}.png", dpi=240)
    else:
        figure.savefig(dest / f"{stem}.pdf", metadata={"CreationDate": None})
    plt.close(figure)


def plot_coverage(before, after, chinese):
    figure, axes = plt.subplots(figsize=(3.5, 2.52), layout="constrained")
    gaps = [[after[n, p] - before[n, p] for p in PREFIXES] for n in SESSIONS]
    axes.imshow(gaps, cmap=ListedColormap(["#eff3f4", "#d5e9ee", "#a5d0df", "#72b2c8"]),
                vmin=-.5, vmax=3.5, aspect="auto")
    for i, n in enumerate(SESSIONS):
        for j, prefix in enumerate(PREFIXES):
            axes.text(j, i, f"{before[n, prefix]}/3 → {after[n, prefix]}/3", ha="center",
                      va="center", fontsize=9, color="#193747", weight="bold")
    axes.set_title("原設定 → 新設定" if chinese else "Original → combined profile", fontsize=9)
    axes.set_xticks(range(len(PREFIXES)), [f"{value // 1024}K" for value in PREFIXES])
    axes.set_yticks(range(len(SESSIONS)), SESSIONS)
    axes.set_xlabel("共同前綴 token 數" if chinese else "Common prefix tokens")
    axes.set_ylabel("會話數" if chinese else "Sessions")
    axes.tick_params(length=0, labelsize=9)
    axes.set_xticks([.5, 1.5], minor=True)
    axes.set_yticks([.5, 1.5], minor=True)
    axes.grid(which="minor", color="white", linewidth=1.5)
    axes.tick_params(which="minor", length=0)
    for side in axes.spines.values():
        side.set_visible(False)
    save(figure, "scale-coverage" if chinese else "e7-coverage", chinese)


def reader_deltas(path):
    values = defaultdict(dict)
    for row in read_rows(path):
        if row["policy"] == "D0":
            continue
        key = int(row["sessions"]), int(row["prefix_tokens"]), row["policy"]
        seed = int(row["seed"])
        if seed in values[key]:
            raise ValueError(f"repeated seed at {key}")
        values[key][seed] = float(row["paired_reader_ttft_minus_D0_median_ms"]) / 1000
    return values


def plot_reader(values, chinese):
    figure, panels = plt.subplots(1, 3, figsize=(7.35, 2.65), sharey=True)
    figure.subplots_adjust(left=.085, right=.985, top=.78, bottom=.26, wspace=.13)
    for panel, n in zip(panels, SESSIONS):
        panel.axhline(0, color="#566572", linewidth=.8)
        panel.grid(axis="y", color="#e0e6e9", linewidth=.65)
        panel.set_axisbelow(True)
        for offset, (policy, color, marker) in zip((-.085, 0, .085), POLICIES):
            centers = []
            x = []
            for idx, prefix in enumerate(PREFIXES):
                by_seed = values[n, prefix, policy]
                if set(by_seed) != {1, 2, 3}:
                    raise ValueError(f"missing seeds for {n}/{prefix}/{policy}")
                group = list(by_seed.values())
                x.append(idx + offset)
                centers.append(median(group))
                panel.scatter([idx + offset + d for d in (-.022, 0, .022)], group,
                              marker=marker, c=color, s=12, alpha=.40, linewidths=0)
            panel.plot(x, centers, color=color, marker=marker, markersize=3.7,
                       linewidth=1.3, label=policy)
        panel.set_title(f"{n} 個會話" if chinese else f"{n} sessions", fontsize=10, pad=5)
        panel.set_xticks((0, 1, 2), ("2K", "8K", "32K"))
        panel.tick_params(labelsize=8, length=2)
        panel.yaxis.set_major_locator(MaxNLocator(7))
        for side in ("right", "top"):
            panel.spines[side].set_visible(False)
    panels[0].set_ylabel("相對 D0 的 TTFT 差（秒）" if chinese else "Reader TTFT minus D0 (s)", fontsize=9)
    figure.supxlabel("共同前綴 token 數" if chinese else "Common prefix tokens", y=.062, fontsize=9)
    figure.legend(*panels[0].get_legend_handles_labels(), loc="upper center", ncols=3,
                  frameon=False, fontsize=9, bbox_to_anchor=(.5, .97))
    save(figure, "reader-ttft" if chinese else "e7-reader-ttft", chinese)


def main():
    before = coverage(RESULTS / "full-matrix/coverage.csv")
    after = coverage(RESULTS / "rowwise-full-matrix/coverage.csv")
    values = reader_deltas(RESULTS / "rowwise-full-matrix/qualified-cell-costs.csv")
    for chinese, font in ((False, "DejaVu Sans"), (True, "Noto Sans CJK TC")):
        with plt.rc_context({"font.family": font, "font.size": 9}):
            plot_coverage(before, after, chinese)
            plot_reader(values, chinese)


if __name__ == "__main__":
    main()
