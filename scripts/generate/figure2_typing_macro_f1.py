"""Figure 2: typing in/out of domain (Tables 3–4)."""

import matplotlib.pyplot as plt
import numpy as np
from fig_common import B, O, G, save, clean


def make():
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.0, 3.1), gridspec_kw={"width_ratios": [1.15, 1.1]})

    lab = ["SciCite\n(in-domain)", "17-paper GT\nbefore", "17-paper GT\nafter"]
    v = [0.85, 0.44, 0.68]
    a.bar(range(3), v, color=[G, O, B], width=0.58)
    for i, x in enumerate(v):
        a.text(i, x + 0.02, f"{x:.2f}", ha="center", fontsize=8.5, fontweight="bold")
    a.set_xticks(range(3))
    a.set_xticklabels(lab, fontsize=7)
    a.set_ylim(0, 1)
    a.set_ylabel("Macro F1")
    a.set_title("Macro F1", fontsize=9, loc="left")
    clean(a)

    cls = ["Method", "Background", "Result"]
    bef = [0.49, 0.74, 0.09]
    aft = [0.61, 0.77, 0.66]
    x = np.arange(3)
    w = 0.34
    b.bar(x - w / 2, bef, w, color=O, label="Before fine-tuning")
    b.bar(x + w / 2, aft, w, color=B, label="After fine-tuning")
    for xi, (p, q_) in enumerate(zip(bef, aft)):
        b.text(xi - w / 2, p + 0.02, f"{p:.2f}", ha="center", fontsize=8)
        b.text(xi + w / 2, q_ + 0.02, f"{q_:.2f}", ha="center", fontsize=8)
    b.set_xticks(x)
    b.set_xticklabels(cls)
    b.set_ylim(0, 1)
    b.set_ylabel("F1")
    b.set_title("Per-class F1 on the 17-paper ground truth", fontsize=9, loc="left")
    b.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, 1.02), ncol=1)
    clean(b)

    plt.tight_layout()
    save(fig, "figure2_typing_macro_f1.png")


if __name__ == "__main__":
    make()
