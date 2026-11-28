"""Shared purple theme (matches my e-portfolio) for every chart and banner in this repo."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

PRIMARY, SECONDARY, ACCENT = "#c8b6e2", "#e8dff5", "#a78bca"
SUBACCENT, DARK, LIGHT, TEXT = "#7f46c5", "#7d6b94", "#f5f0fa", "#4a4a4a"
DEEP, GOLD = "#4b2a7a", "#e0a96d"
SEQ = LinearSegmentedColormap.from_list("cos", [LIGHT, PRIMARY, SUBACCENT, DEEP])
CYCLE = [SUBACCENT, GOLD, ACCENT, DEEP, PRIMARY, DARK]


def apply():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.edgecolor": SECONDARY, "axes.labelcolor": DARK, "axes.titlecolor": DEEP,
        "axes.titleweight": "bold", "axes.titlesize": 12, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": SECONDARY, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "xtick.color": DARK, "ytick.color": DARK, "text.color": TEXT, "font.size": 10,
        "axes.prop_cycle": plt.cycler(color=CYCLE), "legend.frameon": False,
    })


def finish(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("saved", path)


def banner(tag, title, subtitle, path):
    """1600x400 gradient banner used at the top of each README."""
    fig = plt.figure(figsize=(16, 4)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    g = np.linspace(0, 1, 512)[None, :]
    ax.imshow(g, extent=[0, 16, 0, 4], aspect="auto", cmap=LinearSegmentedColormap.from_list("b", [DEEP, SUBACCENT, ACCENT]))
    for x, y, r, a in [(14.6, 3.4, 1.6, .18), (13.2, 0.4, 1.1, .12), (15.4, 0.9, .6, .16), (1.0, 4.0, .9, .10)]:
        ax.add_patch(plt.Circle((x, y), r, color="white", alpha=a))
    ax.set_xlim(0, 16); ax.set_ylim(0, 4)
    ax.text(0.7, 3.15, tag.upper(), color=PRIMARY, fontsize=15, fontweight="bold")
    ax.text(0.7, 2.15, title, color="white", fontsize=36, fontweight="bold")
    ax.text(0.7, 1.35, subtitle, color=SECONDARY, fontsize=17)
    ax.text(0.7, 0.45, "Zamokuhle Zwane  ·  University of Pretoria  ·  github.com/cybersurfe", color=PRIMARY, fontsize=12)
    fig.savefig(path, dpi=100); plt.close(fig)
    print("saved", path)
