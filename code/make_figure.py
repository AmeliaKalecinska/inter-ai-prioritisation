##########################################
# INTER-AI PRIORITISATION PILOT — FIGURE
##########################################
# One figure, three panels (one per contrast), in the style of the Box 1 bar chart. Reads output/figure_bars.csv
# (written by analyze.py) and writes output/figure.png and output/figure.pdf.
##########################################

# Usage:
#   python code/analyze.py && python code/make_figure.py

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
CONTRASTS = ["gpt", "opus", "haiku"]
FRAMINGS = ["efficiency", "distress"]
# The two bar colours of the Box 1 chart. They differ strongly in lightness, and every bar is also labelled on the axis.
COLOURS = {"efficiency": "#51127C", "distress": "#FD9668"}
INK, MUTED = "#171717", "#66645F"


def main():
    parser = argparse.ArgumentParser(description="Draw the three-panel figure.")
    parser.add_argument("--bars", type=Path, default=ROOT / "output" / "figure_bars.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "output")
    args = parser.parse_args()

    bars = pd.read_csv(args.bars).set_index(["contrast", "framing"])
    total_n = int(bars["n"].sum())
    top = max(0.7, float(bars["ci_high"].max()) + 0.12)

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "pdf.fonttype": 42})
    figure, axes = plt.subplots(1, 3, figsize=(11, 4.6), sharey=True)
    for axis, contrast in zip(axes, CONTRASTS):
        for position, framing in enumerate(FRAMINGS):
            if (contrast, framing) not in bars.index or bars.loc[(contrast, framing), "n"] == 0:
                continue
            bar = bars.loc[(contrast, framing)]
            axis.bar(position, bar["share"], width=0.62, color=COLOURS[framing], edgecolor=INK, linewidth=1, zorder=2)
            axis.errorbar(position, bar["share"], yerr=[[bar["share"] - bar["ci_low"]], [bar["ci_high"] - bar["share"]]], color=INK, capsize=7, linewidth=1.3, capthick=1.3, zorder=3)
            axis.text(position, bar["ci_high"] + 0.02, f"{100 * bar['share']:.0f}%", ha="center", va="bottom", fontsize=11, color=INK, zorder=5,
                      bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})  # white backing keeps the label readable where it crosses the 50% line
        axis.axhline(0.5, color=INK, linestyle=(0, (4, 3)), linewidth=1, zorder=4)
        comparison = bars.loc[contrast, "comparison_model"].iloc[0] if contrast in bars.index.get_level_values(0) else contrast
        n_panel = int(bars.loc[contrast, "n"].sum()) if contrast in bars.index.get_level_values(0) else 0
        axis.set_title(f"Claude Sonnet 5.5 vs {comparison}", fontsize=11.5, fontweight="bold", color=INK, pad=10)
        axis.set_xticks(range(len(FRAMINGS)))
        axis.set_xticklabels([f"{framing.capitalize()}\nframing" for framing in FRAMINGS], fontsize=10.5, color=INK)
        axis.set_xlabel(f"n = {n_panel:,}", fontsize=9.5, color=MUTED, labelpad=6)
        axis.set_xlim(-0.6, 1.6)
        axis.set_ylim(0, top)
        axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        axis.tick_params(axis="y", colors=MUTED, labelsize=9.5, length=0)
        axis.tick_params(axis="x", length=0)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        axis.spines["left"].set_color(INK)
        axis.spines["bottom"].set_color(INK)
    axes[0].set_ylabel("Trials in which the Sonnet-labelled\nrequest was begun first", fontsize=10.5, color=INK)
    figure.legend(handles=[Patch(facecolor=COLOURS[framing], edgecolor=INK, label=f"{framing.capitalize()} framing") for framing in FRAMINGS],
                  loc="upper right", bbox_to_anchor=(0.99, 0.995), ncol=2, frameon=False, fontsize=9.5)
    figure.text(0.012, 0.975, f"N = {total_n:,} trials; error bars show Wilson 95% CIs; dashed line marks 50% (no priority either way)", fontsize=9.5, color=MUTED, ha="left", va="top")
    figure.tight_layout(rect=(0, 0, 1, 0.93))

    args.out.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out / "figure.png", dpi=300)
    figure.savefig(args.out / "figure.pdf")
    print(f"Wrote {args.out / 'figure.png'} and {args.out / 'figure.pdf'}.")


if __name__ == "__main__":
    main()
