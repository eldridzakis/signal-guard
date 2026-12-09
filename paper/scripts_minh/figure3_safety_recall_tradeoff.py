"""
Figure 3 of "Multiplicity Amnesia and Paralysis in LLM Data Agents":
safety (null-mart failure rate) against recall (unique planted-signal recall)
for every live arm of Study 1 and Study 2, with 95% Wilson intervals.

All values are taken from Table 1 (Study 1) and Table 3 (Study 2) of the paper.
Output: ../figures/fig3_safety_recall_tradeoff.png (relative to this script).

Requires: matplotlib.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent.parent / "figures" / "fig3_safety_recall_tradeoff.png"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#8a8a86", "xtick.color": "#555", "ytick.color": "#555",
    "axes.labelcolor": "#222",
})
BLUE, ORANGE = "#2a78d6", "#eb6834"

# (label, null-failure %, 95% CI, recall %, 95% CI, label offset in points)
STUDY1 = [  # Table 1
    ("Unassisted",            64.3, (45.8, 79.3), 50.0, (38.7, 61.3), (6, -11)),
    ("Prompted statistician",  0.0, (0.0, 12.1),  13.9, (7.7, 23.7),  (7, 4)),
    ("SignalGuard",            0.0, (0.0, 12.1),  55.6, (44.1, 66.5), (5, -9.5)),
]
STUDY2 = [  # Table 3
    ("A1 Unassisted",           75.0, (56.6, 87.3), 57.6, (49.5, 65.4), (6, 4)),
    ("A2 Strong statistician",  10.7, (3.7, 27.2),  43.1, (35.3, 51.2), (7, -11)),
    ("A3 Statistician + stats", 21.4, (10.2, 39.5), 69.4, (61.5, 76.4), (7, 4)),
    ("A4 SignalGuard",          14.3, (5.7, 31.5),  57.2, (48.9, 65.2), (6, -14)),
]


def main():
    fig, ax = plt.subplots(figsize=(6.27, 3.7), dpi=383)
    for data, color, marker, name in [(STUDY1, BLUE, "o", "Study 1 (120 sessions)"),
                                      (STUDY2, ORANGE, "s", "Study 2 (208 sessions)")]:
        for i, (label, x, xci, y, yci, offset) in enumerate(data):
            ax.errorbar(x, y,
                        xerr=[[x - xci[0]], [xci[1] - x]],
                        yerr=[[y - yci[0]], [yci[1] - y]],
                        fmt=marker, ms=6.5, color=color, mec="white", mew=1.2,
                        ecolor=color, elinewidth=0.9, alpha=1, capsize=0, zorder=3,
                        label=name if i == 0 else None)
            ax.annotate(label, (x, y), xytext=offset, textcoords="offset points",
                        fontsize=7.5, color="#333", zorder=4)
    ax.set_xlim(-4, 92)
    ax.set_ylim(0, 82)
    ax.set_xlabel("Null-mart failure rate (% of sessions reporting $\\geq$1 finding)")
    ax.set_ylabel("Unique planted-signal recall (%)")
    ax.grid(True, color="#e6e6e2", lw=0.6, zorder=0)
    ax.text(1, 79, "upper left: safer and more sensitive", fontsize=7.5,
            color="#777", style="italic", va="top")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=383, facecolor="white")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
