"""Draws the paper's result figures from the CSV files in results/.

Usage: python -m experiments.make_figures
"""
from __future__ import annotations

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from experiments.common import AGENTS, PROPOSED  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(RESULTS, "figures")

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 200,
    "savefig.bbox": "tight", "font.family": "DejaVu Sans",
})


def read(name):
    with open(os.path.join(RESULTS, name)) as f:
        return list(csv.DictReader(f))


def fig_matrix(summary):
    order = AGENTS
    idx = {a: i for i, a in enumerate(order)}
    m = [[float("nan")] * len(order) for _ in order]
    for r in summary:
        m[idx[r["agent"]]][idx[r["opponent"]]] = float(r["score"])
    cmap = LinearSegmentedColormap.from_list("seq", ["#f2f7fd", "#9cc4f0", BLUE, "#0d3d75"])
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    ax.grid(False)
    im = ax.imshow(m, cmap=cmap, vmin=0, vmax=1)
    for i in range(len(order)):
        for j in range(len(order)):
            if i == j:
                ax.text(j, i, "–", ha="center", va="center", color=MUTED)
                continue
            v = m[i][j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if v > 0.6 else TEXT)
    ax.set_xticks(range(len(order)), order, rotation=35, ha="right")
    ax.set_yticks(range(len(order)), order)
    ax.set_xlabel("Opponent")
    ax.set_ylabel("Agent")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cb.set_label("Score (win = 1, draw = 0.5)")
    cb.outline.set_visible(False)
    ax.set_title("Round-robin score of each agent against each opponent", color=TEXT, loc="left")
    fig.savefig(os.path.join(FIGS, "fig_tournament_matrix.png"))
    plt.close(fig)


def fig_proposed(summary):
    rows = [r for r in summary if r["agent"] == PROPOSED]
    rows.sort(key=lambda r: float(r["score"]))
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ys = range(len(rows))
    for y, r in zip(ys, rows):
        s, lo, hi = float(r["score"]), float(r["ci95_low"]), float(r["ci95_high"])
        ax.plot([lo, hi], [y, y], color=BLUE, lw=2, solid_capstyle="round")
        ax.plot([s], [y], "o", color=BLUE, ms=8, mec="white", mew=2)
        ax.text(1.045, y, f"{s:.3f}", va="center", ha="left", fontsize=9, color=TEXT)
    ax.axvline(0.5, color=MUTED, lw=1, ls="--")
    ax.text(0.505, -0.45, "even (0.5)", color=MUTED, fontsize=8, va="center")
    ax.set_yticks(list(ys), [r["opponent"] for r in rows])
    ax.set_ylim(-0.7, len(rows) - 0.5)
    ax.set_xlim(0.3, 1.1)
    ax.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("Score of AlphaBeta-d10 (95% Wilson interval)")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Proposed agent ({PROPOSED}) against each opponent", color=TEXT, loc="left")
    fig.savefig(os.path.join(FIGS, "fig_proposed_vs_opponents.png"))
    plt.close(fig)


def fig_depth(sweep):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for algo, colour, marker in (("Minimax", ORANGE, "s"), ("Alpha-beta", BLUE, "o")):
        pts = [(int(r["depth"]), float(r["mean_nodes"])) for r in sweep if r["algorithm"] == algo]
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=colour, lw=2, marker=marker, ms=6, mec="white", mew=1.5,
                label=algo)
        ax.text(xs[-1] + 0.25, ys[-1], algo, color=TEXT, va="center", fontsize=9)
    ax.set_yscale("log")
    ax.set_xlabel("Search depth (plies)")
    ax.set_ylabel("Mean positions searched per move")
    ax.set_xticks(range(1, 13))
    ax.set_xlim(0.5, 13.8)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Search effort grows far more slowly with alpha-beta pruning",
                 color=TEXT, loc="left")
    fig.savefig(os.path.join(FIGS, "fig_depth_sweep.png"))
    plt.close(fig)


def fig_times(bench):
    names = []
    for r in bench:
        if r["agent"] not in names:
            names.append(r["agent"])
    data = [[1000 * float(r["seconds"]) for r in bench if r["agent"] == n] for n in names]
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    bp = ax.boxplot(data, orientation="horizontal", widths=0.5, patch_artist=True, showfliers=True,
                    flierprops={"marker": "o", "ms": 2.5, "mfc": MUTED, "mec": "none",
                                "alpha": 0.5},
                    medianprops={"color": TEXT, "lw": 1.5},
                    whiskerprops={"color": MUTED}, capprops={"color": MUTED})
    for patch in bp["boxes"]:
        patch.set(facecolor="#d6e6fa", edgecolor=BLUE, linewidth=1.2)
    ax.set_yticks(range(1, len(names) + 1), names)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("Decision time per move (ms, log scale)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Decision time on 300 benchmark positions", color=TEXT, loc="left")
    fig.savefig(os.path.join(FIGS, "fig_decision_time.png"))
    plt.close(fig)


def main():
    os.makedirs(FIGS, exist_ok=True)
    if os.path.exists(os.path.join(RESULTS, "tournament_summary.csv")):
        s = read("tournament_summary.csv")
        fig_matrix(s)
        fig_proposed(s)
    if os.path.exists(os.path.join(RESULTS, "depth_sweep.csv")):
        fig_depth(read("depth_sweep.csv"))
    if os.path.exists(os.path.join(RESULTS, "search_benchmark.csv")):
        fig_times(read("search_benchmark.csv"))
    print("figures written to", FIGS)


if __name__ == "__main__":
    main()
