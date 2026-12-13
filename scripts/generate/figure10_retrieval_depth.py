"""Figure 9: sensitivity to retrieval depth (Table 21)."""

import matplotlib.pyplot as plt
from fig_common import B, O, GR, TS, save, clean


def make():
    k = [1, 3, 5, 10]
    cov = [0.457, 0.627, 0.693, 0.750]
    P = [0.297, 0.137, 0.096, 0.058]
    R = [0.278, 0.354, 0.388, 0.421]
    F = [0.287, 0.198, 0.154, 0.101]

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.0))

    a.plot(k, cov, color=B, lw=2, marker="o", ms=6, mec="white", mew=1.2)
    for x, y in zip(k, cov):
        a.text(x, y + 0.03, f"{y:.2f}", ha="center", fontsize=8, color=TS)
    a.set_ylim(0.3, 0.85)
    a.set_xticks(k)
    a.set_xlabel("Retrieved documents per claim (k)")
    a.set_ylabel("Retrieval coverage")
    a.set_title("Gold document among top-k", fontsize=9, loc="left")
    clean(a)

    for v, c, l, dy in [(P, B, "Precision", 0), (R, O, "Recall", 0), (F, GR, "F1", 0)]:
        b.plot(k, v, color=c, lw=2, marker="o", ms=6, mec="white", mew=1.2)
        b.text(10.25, v[-1] + dy, l, color=c, fontsize=8, va="center")
    b.set_xlim(0.6, 12.3)
    b.set_ylim(0, 0.5)
    b.set_xticks(k)
    b.set_xlabel("Retrieved documents per claim (k)")
    b.set_ylabel("Abstract label-only score")
    b.set_title("Precision, recall and F1", fontsize=9, loc="left")
    clean(b)

    plt.tight_layout()
    save(fig, "figure10_retrieval_depth.png")


if __name__ == "__main__":
    make()
