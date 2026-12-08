"""Render the persisted KV restore trust boundary from sections 3 and 8.

Run from the repository root:
    .venv/bin/python paper/figures/plot_trust_boundary.py
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


TRUST = "#23546f"
STORAGE = "#86583a"
INK = "#16242c"
MUTED = "#4e5a61"


def card(axes, box, title, lines, edge, fill, *, width=1.0):
    x, y, w, h = box
    axes.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.11",
        linewidth=width, edgecolor=edge, facecolor=fill,
    ))
    axes.text(x + 0.18, y + h - 0.20, title, va="top", color=edge,
              fontsize=10.2, fontweight="bold")
    axes.text(x + 0.18, y + h - 0.55, "\n".join(lines), va="top",
              color=INK, fontsize=9, linespacing=1.3)


def arrow(axes, start, end, label, at, *, style="-", ha="center"):
    axes.annotate("", xy=end, xytext=start, arrowprops={
        "arrowstyle": "-|>", "color": MUTED, "linewidth": 1.1,
        "linestyle": style, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 10,
    })
    axes.text(*at, label, color=MUTED, ha=ha, va="center", fontsize=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?",
                        default=Path(__file__).with_name("trust-boundary.pdf"))
    args = parser.parse_args()

    figure, axes = plt.subplots(figsize=(8.8, 3.0))
    figure.subplots_adjust(left=.02, right=.98, bottom=.08, top=.94)
    axes.set(xlim=(0, 12), ylim=(0, 4.1))
    axes.set_axis_off()

    card(axes, (0.12, 2.48, 3.42, 1.24), "Trusted authority",
         ("Restore grant + current reference",), TRUST, "#edf4f8")
    card(axes, (4.02, 2.48, 3.65, 1.24), "Key registry",
         ("Private session key / shared scope key",), TRUST, "#edf4f8")
    card(axes, (0.12, 0.42, 3.42, 1.28), "Cache files",
         ("Manifest + KV objects",), STORAGE, "#fcf6f0")
    card(axes, (4.02, 0.42, 3.65, 1.28), "Verify restore",
         ("Freshness, identity, and integrity",), TRUST, "#edf4f8")
    card(axes, (8.42, 0.42, 3.42, 1.28), "Inference engine",
         ("Promote verified KV",), TRUST, "#edf4f8")

    arrow(axes, (3.54, 3.01), (4.02, 3.01), "", (3.80, 3.30))
    arrow(axes, (2.5, 2.48), (4.32, 1.70), "Expected state", (3.55, 2.35))
    arrow(axes, (6.18, 2.48), (6.18, 1.70), "Selected key", (7.08, 2.08))
    arrow(axes, (3.54, 0.98), (4.02, 0.98), "", (3.78, 1.14))
    arrow(axes, (7.67, 0.98), (8.42, 0.98), "", (8.05, 1.14))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, metadata={"CreationDate": None})
    plt.close(figure)


if __name__ == "__main__":
    main()
