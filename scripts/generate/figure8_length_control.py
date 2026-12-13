"""Figure: Length control experiment (NEI recall vs false NEI predictions).
Run from the repo root:
  python figure_length_control.py [output_dir]

Note: Compares the original verifier against a retrained, length-matched NEI model 
across different formatting conditions.
"""

import sys
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Use the shared styles if available, otherwise fallback to local definitions
try:
    from fig_common import save, clean, out_dir
    OR, BL = "#E8702A", "#2A7DE1"   # orange, blue
    INK, MUTED = "#222222", "#666666"
except ImportError:
    OR, BL = "#E8702A", "#2A7DE1"
    INK, MUTED = "#222222", "#666666"
    
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.edgecolor": "#999999", "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": MUTED
    })
    
    def out_dir(default='figures'):
        d = sys.argv[1] if len(sys.argv) > 1 else default
        os.makedirs(d, exist_ok=True)
        return d

    def save(fig, name, directory=None):
        directory = directory or out_dir()
        path = os.path.join(directory, name)
        fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight")
        plt.close(fig)
        print(f"saved {path}")

def make():
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.2, 3.5), gridspec_kw={"width_ratios": [3, 2]})
    w = 0.36

    def bars(ax, labels, orig, ret, ret_sd):
        x = np.arange(len(labels))
        b1 = ax.bar(x - w/2, orig, w, color=OR, label="Original verifier (1 run)")
        b2 = ax.bar(x + w/2, ret, w, color=BL, yerr=ret_sd, capsize=3,
                    error_kw={"elinewidth": 1, "ecolor": "#1a4f94"}, label="Retrained, length-matched NEI (3 seeds)")
        
        for r, v in zip(b1, orig):
            ax.text(r.get_x() + r.get_width()/2, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=8, color=INK)
        for r, v, s in zip(b2, ret, ret_sd):
            ax.text(r.get_x() + r.get_width()/2, v + s + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=8, color=INK)
        
        ax.set_xticks(x); ax.set_xticklabels(labels)
        ax.set_ylim(0, 1.12)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        ax.yaxis.grid(True, color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)

    bars(a, ["Original\nformat", "NEI length-\nmatched", "Length-matched,\nclaim-relevant"],
         [0.981, 0.093, 0.148], [0.858, 0.852, 0.722], [0.032, 0.047, 0.088])
    a.set_ylabel("NEI recall (54 cited, no-evidence pairs)")
    a.set_title("(a) Insufficient evidence recognised", loc="left", fontsize=9.5, color=INK)

    bars(b, ["Original\nformat", "Evidence padded\nto NEI length"],
         [0.0, 0.888], [0.069, 0.176], [0.034, 0.034])
    b.set_ylabel("SUPPORT/CONTRADICT pairs predicted NEI")
    b.set_title("(b) Wrongly sent to NEI", loc="left", fontsize=9.5, color=INK)

    h, l = a.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    
    # Use the centralized save function
    save(fig, "figure8_length_control.png")

if __name__ == "__main__":
    make()