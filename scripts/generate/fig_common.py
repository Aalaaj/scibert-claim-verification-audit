"""Shared style, colors and helpers for all figures."""

import os
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- colors ----
B, O, G, GR = "#257de0", "#f47230", "#9c9c9c", "#2f9e6b"  # blue, orange, grey, green
T, TS, LT = "#191919", "#666666", "#e6effa"  # text, subtext, light tint

DPI = 220

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": "#cccccc",
        "axes.labelcolor": TS,
        "xtick.color": TS,
        "ytick.color": TS,
        "text.color": T,
    }
)


def out_dir(default="figures"):
    """Return (and create) the output directory from argv[1] or default."""
    d = sys.argv[1] if len(sys.argv) > 1 else default
    os.makedirs(d, exist_ok=True)
    return d


def save(fig, name, directory=None):
    """Save figure into the output directory, then close it."""
    directory = directory or out_dir()
    path = os.path.join(directory, name)
    fig.savefig(path, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def clean(ax, grid="y"):
    """Remove top/right spines and add a light grid."""
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color="#eeeeee", lw=0.8)
    ax.set_axisbelow(True)
