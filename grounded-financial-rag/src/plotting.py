"""Shared figure style so the notebooks only contain analysis code."""
from pathlib import Path

import matplotlib.pyplot as plt

NAVY, BLUE, SKY, LIGHT, PALE, GREY, RED = "#1B2A4A", "#1B37A4", "#1975D2", "#8FB0E3", "#C9D3E3", "#5A6B7B", "#9B1C2C"
SERIES = [BLUE, SKY, LIGHT, NAVY, PALE]
FIG_DIR = Path(__file__).resolve().parents[1] / "reports" / "figures"


def setup():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.edgecolor": PALE, "axes.labelcolor": NAVY, "axes.spines.top": False,
        "axes.spines.right": False, "xtick.color": NAVY, "ytick.color": NAVY, "axes.grid": True,
        "grid.color": "#EEF1F5", "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
        "axes.prop_cycle": plt.cycler(color=SERIES),
    })


def save(fig, name: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png")


def label_bars(ax, fmt="{:.2f}", fontsize=8.5, color=NAVY, horizontal=False):
    for container in ax.containers:
        values = container.datavalues
        ax.bar_label(container, labels=[fmt.format(v) for v in values], padding=2, fontsize=fontsize, color=color)
