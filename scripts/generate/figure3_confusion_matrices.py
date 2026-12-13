"""Figure 3: confusion matrices (rows = true)."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from fig_common import B, T, TS, save


def make():
    cls = ["Method", "Background", "Result"]
    M = {
        "Before fine-tuning": np.array([[111, 108, 3], [59, 390, 8], [65, 96, 8]]),
        "After fine-tuning": np.array([[141, 74, 7], [71, 351, 35], [31, 34, 104]]),
    }
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.2))
    cm = LinearSegmentedColormap.from_list("b", ["#f4f8fd", B])

    for ax, (t, m) in zip(axs, M.items()):
        r = m / m.sum(1, keepdims=True)
        ax.imshow(r, cmap=cm, vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(
                    j,
                    i,
                    f"{m[i, j]}\n{r[i, j]*100:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="white" if r[i, j] > 0.55 else T,
                    fontweight="bold" if i == j else "normal",
                )
        ax.set_xticks(range(3))
        ax.set_xticklabels(cls, fontsize=8)
        ax.set_yticks(range(3))
        ax.set_yticklabels(cls, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{t} (n = {m.sum()})", fontsize=9, loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks(np.arange(-0.5, 3), minor=True)
        ax.set_yticks(np.arange(-0.5, 3), minor=True)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="both", length=0)

    fig.text(
        0.5,
        -0.02,
        "Counts and share of each true class (row). Shading = row share.",
        ha="center",
        fontsize=7.6,
        color=TS,
    )
    plt.tight_layout()
    save(fig, "figure3_confusion_matrices.png")


if __name__ == "__main__":
    make()
