"""Figure 6: NEI recall by tier."""

import matplotlib.pyplot as plt
import numpy as np
from fig_common import B, O, save, clean


def make():
    fig, ax = plt.subplots(figsize=(5.2, 3.1))
    x = np.arange(2)
    w = 0.34
    bef = [1.0, 0.852]
    aft = [1.0, 0.981]

    ax.bar(x - w / 2, bef, w, color=O, label="Before rebalancing")
    ax.bar(x + w / 2, aft, w, color=B, label="After rebalancing")
    for xi, (p, q_) in enumerate(zip(bef, aft)):
        ax.text(xi - w / 2, p + 0.015, f"{p:.3f}", ha="center", fontsize=8.5, fontweight="bold")
        ax.text(xi + w / 2, q_ + 0.015, f"{q_:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["Easy tier\n(random_negative)", "Hard tier\n(cited_no_evidence)"])
    ax.set_ylim(0, 1.2)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("NEI recall")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=2)
    clean(ax)

    plt.tight_layout()
    save(fig, "figure6_nei_recall_by_tier.png")


if __name__ == "__main__":
    make()
