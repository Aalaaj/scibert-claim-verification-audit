"""Figure 10: TF-IDF vs BM25 vs oracle (Table 22)."""

import matplotlib.pyplot as plt
from fig_common import B, O, G, TS, save, clean


def make():
    fig, ax = plt.subplots(figsize=(5.6, 3.2))

    ax.axhline(0.559, color=G, lw=1.2, ls=(0, (4, 3)))
    ax.text(10, 0.575, "Oracle retrieval (gold documents): 0.559", ha="right", fontsize=8, color=TS)

    ax.plot(
        [1, 3, 5, 10],
        [0.287, 0.198, 0.154, 0.101],
        color=B,
        lw=2,
        marker="o",
        ms=6,
        mec="white",
        mew=1.2,
    )
    ax.plot([1, 3, 5], [0.323, 0.209, 0.169], color=O, lw=2, marker="o", ms=6, mec="white", mew=1.2)
    ax.text(10.15, 0.101, "TF-IDF", color=B, fontsize=8.5, va="center")
    ax.text(5.15, 0.19, "BM25", color=O, fontsize=8.5, va="bottom")

    ax.set_xticks([1, 3, 5, 10])
    ax.set_xlim(0.6, 11.2)
    ax.set_ylim(0, 0.65)
    ax.set_xlabel("Retrieved documents per claim (k)")
    ax.set_ylabel("Abstract label-only F1")
    clean(ax)

    plt.tight_layout()
    save(fig, "figure11_retriever_vs_oracle.png")


if __name__ == "__main__":
    make()
