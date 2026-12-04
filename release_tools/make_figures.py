"""Draw the two figures used in docs/REPORT.md. Numbers are the ones in the report tables."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent.parent / "docs" / "figures"
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
# One hue for our own model, darker with each round; other hues for other players.
BEFORE, R1, R2, R25, R3 = "#a3a29c", "#86b6ef", "#5598e7", "#256abf", "#104281"
ORANGE = "#eb6834"
NOTE = "All settings: no hidden information, no save-and-reload, one attempt per seed"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GRID,
                     "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


def base(figsize):
    fig, ax = plt.subplots(figsize=figsize, dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    return fig, ax


def win_rates():
    levels = ["Ascension 0", "Ascension 5", "Ascension 10"]
    series = [("Before out-of-combat training", BEFORE, [4, 4, 0]),
              ("Round 1 (75M tokens)", R1, [83, 73.5, 21.5]),
              ("Round 2 (320M tokens)", R2, [94, 93.5, 49.5]),
              ("Round 2.5 (same size, unfiltered)", R25, [90, 89.5, 47]),
              ("Round 3 (+500M tokens, correction data)", R3, [93, 93, 50.5]),
              ("AlphaDefect (teacher)", ORANGE, [97.5, 98, 68])]
    fig, ax = base((10.5, 4.8))
    width = 0.13
    for i, (name, color, values) in enumerate(series):
        xs = [x + (i - 2.5) * (width + 0.012) for x in range(3)]
        ax.bar(xs, values, width, color=color, label=name, zorder=3)
        for x, v in zip(xs, values):
            ax.text(x, v + 1.5, f"{v:g}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(range(3), levels)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Runs won (%)")
    handles, labels = ax.get_legend_handles_labels()
    order = [0, 3, 1, 4, 2, 5]  # matplotlib fills columns first; this makes rows read in round order
    ax.legend([handles[i] for i in order], [labels[i] for i in order], frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=3, fontsize=9.5)
    fig.tight_layout()
    fig.text(0.995, 0.012, NOTE, ha="right", va="bottom", fontsize=8.5, color=MUTED)
    fig.subplots_adjust(bottom=0.13)
    fig.savefig(OUT / "win_rates.png", facecolor=SURFACE)


def untrained_gpt():
    rows = [("GPT-6.2, untrained, default setting", 1, MUTED),
            ("GPT-6.2, untrained, best of six settings", 6, MUTED),
            ("This project, round 1", 12, R1),
            ("This project, round 2", 24, R2),
            ("This project, round 2.5", 23, R25),
            ("This project, round 3", 24, R3),
            ("AlphaDefect (teacher)", 36, ORANGE)]
    fig, ax = base((8.6, 4.3))
    names = [r[0] for r in rows][::-1]
    values = [r[1] for r in rows][::-1]
    colors = [r[2] for r in rows][::-1]
    ax.barh(names, values, 0.62, color=colors, zorder=3)
    for y, v in enumerate(values):
        ax.text(v + 0.6, y, f"{v}/50", va="center", fontsize=10, color=INK)
    ax.set_xlim(0, 50)
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    ax.set_xlabel("Runs won out of the same 50 Ascension 10 seeds")
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", labelcolor=INK)
    fig.tight_layout()
    fig.text(0.995, 0.012, NOTE, ha="right", va="bottom", fontsize=8.5, color=MUTED)
    fig.subplots_adjust(bottom=0.2)
    fig.savefig(OUT / "untrained_gpt.png", facecolor=SURFACE)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    win_rates()
    untrained_gpt()
