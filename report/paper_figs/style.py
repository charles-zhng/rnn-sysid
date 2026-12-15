"""Shared style for the four writeup figures (report/paper_figs/fig1.py ... fig4.py).

Every figure imports this module so that colours, labels, fonts and scales agree:
blue = supervised, orange = RL, positions on a 0-1 scale (0 = supervised set, 1 = RL set),
percent correct on a 0-100 scale with a dashed line at random chance (50 %).
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent

# Learners (same hues as the report page).
SL = "#0b6fae"
RL = "#c85a00"
NEUTRAL = "#5a6577"   # intermediate learners, annotations
LIGHT = "#c9d0da"     # tracks, reference lines
CHANCE = "#8a94a3"    # the random-chance line

# The four core measurements, in display order. Keys are the names used in the figures' own code;
# each figure script maps them onto the keys of the result files it reads. (The InputDSA input response,
# "inputdsa_irf" in the result files, was dropped from the figures on 2026-12-04.)
CORE = ["filter", "push", "activity", "dsa"]
LABEL = {
    "filter": "Feedback filter",
    "push": "Push response",
    "activity": "Neural activity patterns",
    "dsa": "Dynamical similarity analysis (DSA)",
}
SHORT = {
    "filter": "Feedback\nfilter",
    "push": "Push\nresponse",
    "activity": "Activity\npatterns",
    "dsa": "Dynamical\nsimilarity\nanalysis (DSA)",
}
# One colour per measurement, used only where measurements are drawn as lines or markers that
# must be told apart (never blue or orange, which mean supervised and RL).
METRIC_COLOR = {
    "filter": "#00796b",
    "push": "#c2185b",
    "activity": "#6d6d6d",
    "dsa": "#9a7b00",
}
METRIC_MARKER = {"filter": "o", "push": "^", "activity": "D", "dsa": "v"}

FULL_WIDTH = 7.2   # inches; every figure is this wide
FONT = 8


def apply():
    """Set the matplotlib defaults shared by all four figures."""
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": FONT,
        "axes.titlesize": FONT,
        "axes.labelsize": FONT,
        "xtick.labelsize": FONT - 1,
        "ytick.labelsize": FONT - 1,
        "legend.fontsize": FONT - 1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.2,
        "lines.markersize": 4,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })


def panel_label(ax, letter, dx=-0.02, dy=1.04):
    """Bold panel letter at the top-left corner of an axes."""
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=FONT + 2, fontweight="bold",
            ha="right", va="bottom")


def chance_line(ax, horizontal=True, value=50.0):
    """Dashed line at random chance."""
    if horizontal:
        ax.axhline(value, color=CHANCE, lw=0.8, ls=(0, (3, 2)), zorder=0)
    else:
        ax.axvline(value, color=CHANCE, lw=0.8, ls=(0, (3, 2)), zorder=0)


def position_axis(ax, axis="x"):
    """A 0-1 'position between learners' axis: 0 = supervised set, 1 = RL set."""
    ticks = [0.0, 0.5, 1.0]
    labels = ["0\nsupervised", "0.5", "1\nRL"]
    if axis == "x":
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels)
        ax.axvline(0.0, color=SL, lw=0.8, alpha=0.5, zorder=0)
        ax.axvline(1.0, color=RL, lw=0.8, alpha=0.5, zorder=0)
    else:
        ax.set_yticks(ticks)
        ax.set_yticklabels(["0 (supervised)", "0.5", "1 (RL)"])
        ax.axhline(0.0, color=SL, lw=0.8, alpha=0.5, zorder=0)
        ax.axhline(1.0, color=RL, lw=0.8, alpha=0.5, zorder=0)


def clopper_pearson(k, n, level=0.95):
    """Exact binomial interval for k successes of n, returned in percent (lo, hi)."""
    from scipy.stats import beta
    a = (1.0 - level) / 2.0
    lo = 0.0 if k == 0 else beta.ppf(a, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1.0 - a, k + 1, n - k)
    return 100.0 * lo, 100.0 * hi


def percent_with_ci(k, n):
    """(percent, lower error, upper error) for matplotlib's yerr/xerr."""
    p = 100.0 * k / n
    lo, hi = clopper_pearson(k, n)
    return p, p - lo, hi - p


def save(fig, name):
    """Write report/paper_figs/<name>.png (300 dpi) and .pdf, and close the figure."""
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return OUT_DIR / f"{name}.png"


def jitter(n, width=0.12, seed=0):
    """Fixed horizontal jitter for n points, so that a figure is identical on every run."""
    return np.random.default_rng(seed).uniform(-width, width, size=n)
