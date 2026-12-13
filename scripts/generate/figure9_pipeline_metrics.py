"""Figure 8: full pipeline metrics (Table 8)."""

import matplotlib.pyplot as plt
import numpy as np
from fig_common import B, O, GR, TS, save, clean


def make():
    names = [
        "Abstract\nlabel-only",
        "Abstract\nrationalized",
        "Sentence\nselection",
        "Sentence\n+ label",
    ]
    P = [0.136, 0.110, 0.095, 0.060]
    R = [0.373, 0.301, 0.298, 0.189]
    F = [0.199, 0.161, 0.144, 0.091]

    fig, ax = plt.subplots(figsize=(6.4, 3.1))
    x = np.arange(4)
    w = 0.26
    for off, v, c, l in [(-w, P, B, "Precision"), (0, R, O, "Recall"), (w, F, GR, "F1")]:
        ax.bar(x + off, v, w, color=c, label=l, edgecolor="white", lw=1)
        for xi, val in zip(x, v):
            ax.text(xi + off, val + 0.008, f"{val:.2f}", ha="center", fontsize=7.4, color=TS)

    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 0.45)
    ax.set_ylabel("Score")
    ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=3)
    clean(ax)

    plt.tight_layout()
    save(fig, "figure9_pipeline_metrics.png")


if __name__ == "__main__":
    make()
