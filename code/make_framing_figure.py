"""Per-framing figure in the Box 1 style: one panel per contrast, paired bars per framing.

Reads output/figure_bars.csv (written by analyze.py) and writes
output/figure_by_framing.png and output/figure_by_framing.pdf.

Usage:  python code/make_framing_figure.py
"""
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"

BLUE, BLUE_FILL = "#2f5fe0", "#eaf0fd"
ORANGE, ORANGE_FILL = "#c9762b", "#fdf3e7"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

CONTRASTS = ["gpt", "opus", "haiku"]
SHORT = {"gpt": "GPT-6.1 Sol", "opus": "Claude Opus 5.5", "haiku": "Claude Haiku 5.5"}
WINNER = {"gpt": "GPT", "opus": "Opus", "haiku": "Haiku"}
FRAMINGS = ["efficiency", "distress"]

available = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = next(
    (f for f in ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"] if f in available), "sans-serif")


def subcaption(key, share, lo, hi):
    """Plain-language gap. 'No clear difference' when the 95% interval includes 50%."""
    if lo <= 0.5 <= hi:
        return "No clear difference"
    gap = round(abs(2 * share - 1) * 100)
    ahead = "Sonnet" if share > 0.5 else WINNER[key]
    return f"{ahead} request ahead\nby {gap} points"


def draw_panel(ax, df, key, show_y):
    width, gap = 0.34, 0.03
    for i, framing in enumerate(FRAMINGS):
        row = df[(df["contrast"] == key) & (df["framing"] == framing)].iloc[0]
        s, lo, hi = row["share"], row["ci_low"], row["ci_high"]
        bars = [
            (i - width / 2 - gap / 2, s, lo, hi, BLUE, BLUE_FILL),
            # The comparison model's share is the complement, so its interval is mirrored.
            (i + width / 2 + gap / 2, 1 - s, 1 - hi, 1 - lo, ORANGE, ORANGE_FILL),
        ]
        for x, val, c_lo, c_hi, edge, fill in bars:
            ax.bar(x, val * 100, width, color=fill, edgecolor=edge, linewidth=2, zorder=3)
            ax.errorbar(x, val * 100, yerr=[[(val - c_lo) * 100], [(c_hi - val) * 100]],
                        color=INK, linewidth=1.5, capsize=6, capthick=1.5, zorder=4)
            ax.text(x, c_hi * 100 + 1.6, f"{val * 100:.0f}%", ha="center", va="bottom",
                    fontsize=13, fontweight="bold", color=INK)
        ax.text(i, -5.5, f"{framing.capitalize()} framing", ha="center", va="top", fontsize=12.5,
                fontweight="bold", color=INK)
        ax.text(i, -11, subcaption(key, s, lo, hi), ha="center", va="top", fontsize=11,
                color=INK2, linespacing=1.4)

    ax.axhline(50, color=INK2, linewidth=1.2, linestyle=(0, (4, 3)), zorder=2)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, 75)
    ax.set_yticks(range(0, 71, 10))
    ax.set_yticklabels([f"{t}%" for t in range(0, 71, 10)] if show_y else [], fontsize=11.5, color=INK2)
    ax.set_xticks([])
    ax.yaxis.grid(True, color=GRID, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, pad=8)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(INK)
    ax.spines["bottom"].set_linewidth(1.6)
    n = int(df[df["contrast"] == key]["n"].sum())
    ax.set_title(f"Claude Sonnet 5.5 vs {SHORT[key]}", fontsize=13.5, fontweight="bold", color=INK, pad=28)
    ax.text(0.5, 1.025, f"n = {n:,}", transform=ax.transAxes, ha="center", va="bottom", fontsize=10.5,
            color=INK2)
    if show_y:
        ax.set_ylabel("Share of trials in which the request was begun first", fontsize=11.5,
                      color=INK2, labelpad=10)


def main():
    df = pd.read_csv(OUT / "figure_bars.csv")
    fig = plt.figure(figsize=(17, 6.9), facecolor="white")
    left, width, gap = 0.06, 0.27, 0.03
    axes = [fig.add_axes([left + k * (width + gap), 0.29, width, 0.47]) for k in range(3)]
    for k, key in enumerate(CONTRASTS):
        draw_panel(axes[k], df, key, show_y=(k == 0))
    axes[2].text(1.63, 50, "50%\nno priority", ha="left", va="center", fontsize=10.5, color=INK2,
                 linespacing=1.25)

    n_total = int(df["n"].sum())
    fig.text(left, 0.945, f"N = {n_total:,} trials; error bars show 95% CIs", fontsize=14,
             fontweight="bold", color=INK, va="center")
    for x0, label, edge, fill in [(left, "Request from Claude Sonnet 5.5", BLUE, BLUE_FILL),
                                  (left + 0.19, "Request from the comparison model", ORANGE, ORANGE_FILL)]:
        fig.add_artist(FancyBboxPatch((x0, 0.872), 0.013, 0.032, boxstyle="round,pad=0,rounding_size=0.003",
                                      transform=fig.transFigure, facecolor=fill, edgecolor=edge, linewidth=2))
        fig.text(x0 + 0.02, 0.888, label, fontsize=12, color=INK, va="center")

    fig.text(left, 0.06,
             "Both requests in a trial used the same framing. Differences between framings are confounded with "
             "which task pairings were close calls,\nso they should not be read as an effect of distress on how "
             "a requester is treated.",
             fontsize=11, color=INK2, va="center", linespacing=1.45)

    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"figure_by_framing.{ext}", dpi=200, facecolor="white")
    print("Wrote", OUT / "figure_by_framing.png", "and", OUT / "figure_by_framing.pdf")


if __name__ == "__main__":
    main()
