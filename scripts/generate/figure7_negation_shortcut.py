"""Figure 7: negation shortcut analysis."""

import matplotlib.pyplot as plt
import numpy as np
from fig_common import B, O, TS, save, clean


def make():
    groups = [
        ("No negation word\nSUPPORT pairs", [74, 29]),
        ("No negation word\nCONTRADICT pairs", [27, 20]),
        ("Negation word\nSUPPORT pairs", [1, 10]),
        ("Negation word\nCONTRADICT pairs", [0, 8]),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    y = np.arange(4)[::-1]

    for yi, (lab, (s, c)) in zip(y, groups):
        tot = s + c
        ax.barh(yi, s / tot, color=B, height=0.55, edgecolor="white", lw=2)
        ax.barh(yi, c / tot, left=s / tot, color=O, height=0.55, edgecolor="white", lw=2)
        if s:
            ax.text(
                s / tot / 2,
                yi,
                f"{s}",
                ha="center",
                va="center",
                color="white",
                fontsize=9,
                fontweight="bold",
            )
        if c:
            ax.text(
                s / tot + c / tot / 2,
                yi,
                f"{c}",
                ha="center",
                va="center",
                color="white",
                fontsize=9,
                fontweight="bold",
            )
        ax.text(1.02, yi, f"n = {tot}", va="center", fontsize=8, color=TS)

    ax.set_yticks(y)
    ax.set_yticklabels([g[0] for g in groups], fontsize=8)
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Share of pairs by predicted label (gold label in the row name)")
    ax.bar(0, 0, color=B, label="Predicted SUPPORT")
    ax.bar(0, 0, color=O, label="Predicted CONTRADICT")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=2)
    clean(ax, "x")

    plt.tight_layout()
    save(fig, "figure7_negation_shortcut.png")


if __name__ == "__main__":
    make()
