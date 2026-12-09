"""Draw the two figures used in docs/REPORT.md. Numbers are the ones in the report tables."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().parent.parent / "docs" / "figures"
SURFACE, INK, SECONDARY, MUTED, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#c3c2b7"
# Our model is one line across training rounds; every other player is a level it is compared against.
BLUE, ORANGE = "#2a78d6", "#eb6834"
NOTE = "All settings: no hidden information, no save-and-reload, one attempt per seed"
ROUNDS = "before: no out-of-combat training  ·  2.5: round 2 without filtering  ·  4: route chosen at every fork, with a data mistake  ·  5: mistake fixed"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": AXIS,
                     "text.color": INK, "axes.labelcolor": SECONDARY, "xtick.color": SECONDARY, "ytick.color": SECONDARY})
HALO = [pe.withStroke(linewidth=3, foreground=SURFACE)]


def clean(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


def model_line(ax, xs, values):
    ax.plot(xs, values, color=BLUE, linewidth=2, solid_capstyle="round", solid_joinstyle="round", zorder=3,
            marker="o", markersize=7.5, markerfacecolor=BLUE, markeredgecolor=SURFACE, markeredgewidth=1.6)


def label(ax, x, y, text, dx=0, dy=0, ha="center", va="center", color=INK, size=9):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                fontsize=size, color=color, zorder=5, path_effects=HALO)


def win_rates():
    ticks = ["before", "1", "2", "2.5", "3", "4", "5"]
    panels = [("Ascension 0", [4, 83, 94, 90, 93, 92, 94], 97.5),
              ("Ascension 5", [4, 73.5, 93.5, 89.5, 93, 86.5, 93.5], 98),
              ("Ascension 10", [0, 21.5, 49.5, 47, 50.5, 41, 50.5], 68)]
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.7), dpi=200, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    xs = list(range(len(ticks)))
    for ax, (title, values, teacher) in zip(axes, panels):
        clean(ax)
        ax.axhline(teacher, color=ORANGE, linewidth=2, zorder=2)
        label(ax, xs[-1] + 0.35, teacher, f"teacher {teacher:g}", dy=9, ha="right")
        model_line(ax, xs, values)
        label(ax, 0, values[0], f"{values[0]:g}", dx=11, dy=1, ha="left")      # before: beside the point, clear of the rise
        label(ax, 1, values[1], f"{values[1]:g}", dx=9, dy=-9, ha="left")      # round 1
        label(ax, 2, values[2], f"{values[2]:g}", dx=-3, dy=-13, ha="left")    # round 2: clear of the steep rise on its left
        for i in (3, 4, 5, 6):
            label(ax, i, values[i], f"{values[i]:g}", dy=-13)
        ax.set_title(title, loc="left", fontsize=11.5, color=INK, pad=10)
        ax.set_xticks(xs, ticks)
        ax.set_xlim(-0.5, xs[-1] + 0.5)
        ax.set_ylim(-3, 108)
        ax.set_yticks([0, 25, 50, 75, 100])
    axes[0].set_ylabel("Runs won (%)")
    axes[1].set_xlabel("Training round")
    handles = [Line2D([], [], color=BLUE, linewidth=2, marker="o", markersize=7.5, markeredgecolor=SURFACE, markeredgewidth=1.6),
               Line2D([], [], color=ORANGE, linewidth=2)]
    fig.legend(handles, ["This project: Qwen3.8-27B after each training round", "AlphaDefect, the RL network it learned from (teacher)"],
               frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=10)
    fig.tight_layout(rect=(0, 0.09, 1, 0.94), w_pad=2.2)
    fig.text(0.012, 0.052, ROUNDS, ha="left", va="bottom", fontsize=8.5, color=SECONDARY)
    fig.text(0.012, 0.012, NOTE, ha="left", va="bottom", fontsize=8.5, color=SECONDARY)
    fig.savefig(OUT / "win_rates.png", facecolor=SURFACE)


def untrained_gpt():
    ticks = ["1", "2", "2.5", "3", "4", "5"]
    wins = [12, 24, 23, 24, 20, 23]
    levels = [("AlphaDefect (teacher)  36/50", 36, ORANGE),
              ("GPT-6.2 untrained, best of six settings  6/50", 6, SECONDARY),
              ("GPT-6.2 untrained, default setting  1/50", 1, MUTED)]
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    clean(ax)
    xs = list(range(len(ticks)))
    for text, y, color in levels:
        ax.axhline(y, color=color, linewidth=2, zorder=2)
        label(ax, xs[-1] + 0.4, y, text, dy=9, ha="right")
    model_line(ax, xs, wins)
    for x, v in zip(xs, wins):
        label(ax, x, v, f"{v}/50", dy=12)
    ax.set_xticks(xs, ticks)
    ax.set_xlim(-0.4, xs[-1] + 0.4)
    ax.set_ylim(-1.5, 44)
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.set_ylabel("Runs won out of the same 50\nAscension 10 seeds")
    ax.set_xlabel("Training round of this project")
    handles = [Line2D([], [], color=BLUE, linewidth=2, marker="o", markersize=7.5, markeredgecolor=SURFACE, markeredgewidth=1.6),
               Line2D([], [], color=ORANGE, linewidth=2), Line2D([], [], color=SECONDARY, linewidth=2)]
    fig.legend(handles, ["This project", "AlphaDefect (teacher)", "GPT-6.2, untrained"], frameon=False, loc="upper center",
               bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    fig.text(0.012, 0.012, NOTE, ha="left", va="bottom", fontsize=8.5, color=SECONDARY)
    fig.savefig(OUT / "untrained_gpt.png", facecolor=SURFACE)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    win_rates()
    untrained_gpt()
