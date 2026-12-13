"""Figure 1: framework diagram (conceptual)."""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from fig_common import B, G, T, TS, LT, save


def make():
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")

    def box(x, y, w, h, title, lines, evaluated, tag=None):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.25,rounding_size=1.2",
                lw=1.4,
                ec=T if evaluated else G,
                fc=LT if evaluated else "white",
                ls="-" if evaluated else (0, (4, 3)),
            )
        )
        ax.text(
            x + w / 2,
            y + h - 3.2,
            title,
            ha="center",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color=T if evaluated else TS,
        )
        for i, s_ in enumerate(lines):
            ax.text(
                x + w / 2,
                y + h - 7.4 - 3.4 * i,
                s_,
                ha="center",
                va="center",
                fontsize=7.4,
                color=TS,
            )
        if tag:
            ax.text(
                x + w / 2,
                y + h - 7.4 - 3.4 * len(lines),
                tag,
                ha="center",
                va="center",
                fontsize=7.4,
                color=B,
                fontweight="bold",
            )

    def arrow(x1, y1, x2, y2, dashed=False):
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1),
                (x2, y2),
                arrowstyle="-|>",
                mutation_scale=11,
                lw=1.3,
                color=G if dashed else T,
                ls=(0, (4, 3)) if dashed else "-",
                shrinkA=0,
                shrinkB=0,
            )
        )

    box(0.5, 24, 18.5, 14, "Candidate claim", ["one sentence"], False)
    ax.text(
        9.7,
        21.8,
        "extracted upstream\nor identified manually",
        ha="center",
        va="top",
        fontsize=6.8,
        color=TS,
    )

    box(
        24,
        42.5,
        34,
        16,
        "Module 1: Claim typing",
        ["SciBERT", "Method / Background / Result"],
        True,
        "Section 5.1",
    )
    box(
        24,
        22,
        34,
        12.5,
        "Module 2: Evidence retrieval",
        ["TF-IDF or BM25", "documents and sentences"],
        True,
    )
    box(
        24,
        0.8,
        34,
        16,
        "Module 3: Verification",
        ["SciBERT", "SUPPORT / CONTRADICT / NEI"],
        True,
        "Section 5.2",
    )
    box(
        72,
        25,
        27,
        15,
        "Assessment",
        ["supported / contradicted /", "insufficient evidence", "in retrieved material"],
        False,
    )

    arrow(19.6, 35, 23.6, 49)  # claim -> typing
    arrow(19.6, 29, 23.6, 28)  # claim -> retrieval
    arrow(41, 21.5, 41, 17.5)  # retrieval -> verification
    arrow(58.7, 9, 82, 24.4, dashed=True)  # verification -> assessment
    arrow(58.7, 51, 83, 40.7, dashed=True)  # typing -> assessment

    ax.text(
        75,
        54.5,
        "context only: not passed on\nto retrieval or verification",
        ha="center",
        va="center",
        fontsize=7,
        style="italic",
        color=TS,
    )

    ax.add_patch(Rectangle((22.3, 0.0), 38.4, 37.7, fill=False, ec=B, lw=1.0, ls=(0, (1, 2))))
    ax.text(
        23.2,
        39.1,
        "Retrieve-then-verify pipeline (Sections 5.3–5.5)",
        fontsize=7.4,
        color=B,
        fontweight="bold",
        va="center",
    )

    ax.add_patch(Rectangle((66, 9.5), 3.4, 3, fc=LT, ec=T, lw=1.2))
    ax.text(71, 11, "evaluated experimentally", fontsize=7.2, va="center", color=TS)
    ax.add_patch(Rectangle((66, 4.5), 3.4, 3, fc="white", ec=G, lw=1.2, ls=(0, (3, 2))))
    ax.text(71, 6, "conceptual, not evaluated", fontsize=7.2, va="center", color=TS)

    save(fig, "figure1_framework.png")


if __name__ == "__main__":
    make()
