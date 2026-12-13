"""Figure 4: continued fine-tuning curves.
Per-epoch values were read off the original plot; replace with trainer_state.json
if available."""

import matplotlib.pyplot as plt
from fig_common import B, O, TS, save, clean

EPOCH_ACC = [0.839, 0.850, 0.873, 0.896]
EPOCH_F1 = [0.835, 0.844, 0.867, 0.890]
EPOCH_LOSS = [0.497, 0.378, 0.353, 0.345]


def make():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.9))
    e = [1, 2, 3, 4]

    a.plot(e, EPOCH_ACC, color=B, lw=2, marker="o", ms=6, mec="white", mew=1.2)
    a.plot(e, EPOCH_F1, color=O, lw=2, marker="o", ms=6, mec="white", mew=1.2)
    a.text(4.08, EPOCH_ACC[-1], "Accuracy", color=B, fontsize=8, va="center")
    a.text(4.08, EPOCH_F1[-1] - 0.004, "Macro F1", color=O, fontsize=8, va="center")
    a.set_xlim(0.8, 5.0)
    a.set_xticks(e)
    a.set_xlabel("Epoch")
    a.set_ylabel("Validation score")
    a.set_title("Validation accuracy and macro F1 (held-out paper)", fontsize=8.6, loc="left")
    clean(a)

    b.plot(e, EPOCH_LOSS, color=B, lw=2, marker="o", ms=6, mec="white", mew=1.2)
    for x, y in zip(e, EPOCH_LOSS):
        b.text(x, y + 0.008, f"{y:.2f}", ha="center", fontsize=8, color=TS)
    b.set_xlim(0.8, 4.3)
    b.set_xticks(e)
    b.set_ylim(0.32, 0.52)
    b.set_xlabel("Epoch")
    b.set_ylabel("Validation loss")
    b.set_title("Validation loss", fontsize=8.6, loc="left")
    clean(b)

    plt.tight_layout()
    save(fig, "figure4_finetuning_curves.png")


if __name__ == "__main__":
    make()
