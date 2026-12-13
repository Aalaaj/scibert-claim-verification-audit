"""Figure 5: leave-one-paper-out (Table 23)."""

import matplotlib.pyplot as plt
import numpy as np
from fig_common import B, O, TS, LT, save, clean


def make():
    papers = [
        "Colombian Law",
        "JUMPING THE LINE",
        "Candidate Coverage",
        "Native lang. identification",
        "AI-Encoded Meaning",
        "ICD-10-CM coding",
        "DXA vs MRI",
    ]
    bef = [0.345, 0.421, 0.461, 0.632, 0.553, 0.638, 0.518]
    aft = [0.885, 0.766, 0.789, 0.885, 0.776, 0.938, 0.687]
    n = [148, 107, 76, 87, 85, 80, 83]
    gt = [0.710, 0.699, 0.703, 0.693, 0.708, 0.690, 0.698]
    order = np.argsort(bef)[::-1]

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.4), gridspec_kw={"width_ratios": [1.35, 1]})
    y = np.arange(7)[::-1]

    for yi, i in zip(y, order):
        a.plot([bef[i], aft[i]], [yi, yi], color="#cccccc", lw=2, zorder=1)
        a.scatter(bef[i], yi, s=42, color=O, zorder=3, edgecolor="white", lw=1.2)
        a.scatter(aft[i], yi, s=42, color=B, zorder=3, edgecolor="white", lw=1.2)
        a.text(aft[i] + 0.02, yi, f"{aft[i]:.2f}", va="center", fontsize=8, color=TS)
    a.set_yticks(y)
    a.set_yticklabels([f"{papers[i]} ({n[i]})" for i in order], fontsize=8)
    a.set_xlim(0.25, 1.03)
    a.set_xlabel("Accuracy on the held-out paper")
    a.set_title("Held-out paper (claims in parentheses)", fontsize=9, loc="left")
    a.scatter([], [], s=42, color=O, label="Before fine-tuning")
    a.scatter([], [], s=42, color=B, label="After (paper left out)")
    a.legend(frameon=False, fontsize=8, loc="upper left")
    clean(a, "x")
    a.set_ylim(-0.6, 8.2)

    b.axvspan(0.693, 0.707, color=LT, zorder=0)
    b.axvline(0.700, color=B, lw=1, zorder=1)
    for yi, i in zip(y, order):
        b.scatter(gt[i], yi, s=42, color=B, zorder=3, edgecolor="white", lw=1.2)
    b.set_yticks(y)
    b.set_yticklabels([])
    b.set_ylim(-0.6, 8.2)
    b.set_xlim(0.67, 0.73)
    b.set_xlabel("Ground-truth accuracy (n = 848)")
    b.set_title("Same run, evaluation set", fontsize=9, loc="left")
    b.text(0.7, 7.3, "mean 0.700 ± 0.007", ha="center", fontsize=8, color=B)
    clean(b, "x")

    plt.tight_layout()
    save(fig, "figure5_leave_one_paper_out.png")


if __name__ == "__main__":
    make()
