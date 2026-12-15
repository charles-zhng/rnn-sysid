"""exp_47 figures: co-contraction before the go cue and test reward along training (median over seeds, quartile band).
Reads results/motornet/exp47/cocontraction_along_training.json; writes report/exp47_figs/cocontraction_task2.png,
cocontraction_task2_fraction.png, cocontraction_task1.png.
    python report/exp47_fig.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/motornet/exp47/cocontraction_along_training.json"
FIGS = ROOT / "report/exp47_figs"
plt.rcParams.update({"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 13,
                     "ytick.labelsize": 13, "axes.spines.top": False, "axes.spines.right": False})

# cell -> (label, colour, line style)
TASK2 = {
    "codol": ("standard RL, 6e9", "#000000", "-"),
    "codol-fs0.2": ("clip 0.1, 6e9", "#0072B2", "-"),
    "codol-fs0.2-clip0.1-12e9": ("clip 0.1, 12e9", "#56B4E9", "-"),
    "codol-fs0.2-clip0.1-24e9": ("clip 0.1, 24e9 (2 seeds)", "#56B4E9", ":"),
    "codol-fs0.2-clip0.03-12e9": ("clip 0.03, 12e9", "#D55E00", "-"),
    "codol-fs0.2-clip0.03-24e9": ("clip 0.03, 24e9", "#E69F00", "-"),
    "codol-fs0.2-clip0.03-48e9": ("clip 0.03, 48e9 (2 seeds)", "#E69F00", ":"),
}
REWARD_YLIM = (-2.4, -1.9)


def series(cell_data, key, x_of):
    s = cell_data["summary"]                       # includes params_init at x = 0
    x =np.array([x_of(r) for r in s])
    med = np.array([r[key]["median"] for r in s])
    q1 = np.array([r[key]["q1"] for r in s])
    q3 = np.array([r[key]["q3"] for r in s])
    return x, med, q1, q3


def draw(ax, cd, key, x_of, label, color, ls, label_at_end=True, ylim=None):
    x, med, q1, q3 = series(cd, key, x_of)
    pilot = cd["n_seeds"] <= 2
    ax.plot(x, med, color=color, ls=ls, lw=1.6 if pilot else 2.6)
    if not pilot:
        ax.fill_between(x, q1, q3, color=color, alpha=0.18, lw=0)
    ax.plot(x[-1], med[-1], "o", color=color, ms=8 if not pilot else 6)
    return x[-1], med[-1]


def label_ends(ax, ends, dx, xwin):
    """Direct labels right of the end dots; a label is moved up (in axes units) while it would sit within `gap` of an
    already placed label whose end is within `xwin` in x."""
    to_ax = lambda y: ax.transAxes.inverted().transform(ax.transData.transform((0, y)))[1]
    from_ax = lambda a: ax.transData.inverted().transform(ax.transAxes.transform((0, a)))[1]
    placed = []
    for x, y, text, color in sorted(ends, key=lambda e: e[1]):
        a = min(max(to_ax(y), 0.03), 0.97)
        for px, pa in sorted(placed, key=lambda p: p[1]):
            if abs(px - x) < xwin and abs(pa - a) < 0.07:
                a = pa + 0.07
        placed.append((x, a))
        ax.annotate(text, (x, y), xytext=(x + dx, from_ax(a)), color=color, fontsize=12, va="center",
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.6, alpha=0.6))


def panel_pair(cells, D, x_of, xlabel, sl_cell, fname, title, xmax, reward_ylim, dx, cc_ylim=(0.015, 1.5),
               sl_text_x=0.99):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 9.5), sharex=True)
    ends_c, ends_r = [], []
    for cell, (label, color, ls) in cells.items():
        if cell not in D:
            continue
        x, y = draw(a1, D[cell], "cocontraction_pre_go", x_of, label, color, ls)
        ends_c.append((x, y, label, color))
        x, y = draw(a2, D[cell], "episode_reward", x_of, label, color, ls)
        ends_r.append((x, y, label, color))
    if sl_cell:                                    # dashed line at the supervised set's final median
        sl = D[sl_cell]["summary"][-1]
        for ax, key in ((a1, "cocontraction_pre_go"), (a2, "episode_reward")):
            ax.axhline(sl[key]["median"], color="#009E73", ls="--", lw=2)
            ax.text(sl_text_x, sl[key]["median"], "supervised, final (median)", color="#009E73", fontsize=12,
                    ha="right" if sl_text_x > 0.5 else "left", va="bottom", transform=ax.get_yaxis_transform())
    a1.set_yscale("log")
    a1.set_yticks([0.02, 0.05, 0.1, 0.2, 0.5, 1.0])
    a1.set_yticklabels(["0.02", "0.05", "0.1", "0.2", "0.5", "1"])
    a1.set_ylim(*cc_ylim)
    a1.minorticks_off()
    a1.set_ylabel("co-contraction before go\n(log scale)")
    a1.set_title(title)
    a2.set_ylim(*reward_ylim)
    a2.set_ylabel("test reward")
    a2.set_xlabel(xlabel)
    a2.set_xlim(0, xmax)
    for ax in (a1, a2):
        ax.grid(alpha=0.25)
    label_ends(a1, ends_c, dx, 0.12 * xmax)
    label_ends(a2, ends_r, dx, 0.12 * xmax)
    a2.text(0.99, 0.02, f"y axis clipped at {reward_ylim[0]:g}: earlier checkpoints lie below",
            transform=a2.transAxes, ha="right", fontsize=11, color="0.4")
    fig.tight_layout()
    fig.savefig(FIGS / fname, dpi=110)
    plt.close(fig)


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    D = json.loads(DATA.read_text())["cells"]
    steps = lambda r: r["x"]["median"] / 1e9
    frac = lambda r: r["fraction_of_run"]["median"]
    panel_pair(TASK2, D, steps, "env steps (billions)", "codol-sl", "cocontraction_task2.png",
               "Task 2 (random reaches): median over 16 seeds, band = quartiles", 62, REWARD_YLIM, 1.5)
    panel_pair(TASK2, D, frac, "fraction of the run (schedules stretched over each run)", "codol-sl",
               "cocontraction_task2_fraction.png", "Task 2, x = fraction of each run", 1.36, REWARD_YLIM, 0.03, sl_text_x=0.01)
    # task 1: both sets on x = fraction of training (RL env steps vs supervised updates)
    T1 = {"varbody-u300": ("RL (varbody-u300)", "#CC79A7", "-"), "varbody-sl": ("supervised (varbody-sl)", "#009E73", "-")}
    panel_pair(T1, D, frac, "fraction of training (RL: env steps of 6.05e9; supervised: updates of 15000)",
               None, "cocontraction_task1.png", "Task 1 (delayed centre-out): median over 16 seeds",
               1.36, (540, 592), 0.03, cc_ylim=(0.1, 1.5))


if __name__ == "__main__":
    main()
