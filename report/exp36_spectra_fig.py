"""Figures of results/motornet/exp36_spectra/summary.json (scripts/exp36_spectra.py collect): one figure per task,
one dot per network, median and middle 50 % per set.

    python report/exp36_spectra_fig.py      -> report/exp36_figs/spectra_task1.{png,pdf}, spectra_task2.{png,pdf}
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results/motornet/exp36_spectra/summary.json"
FIGS = ROOT / "report/exp36_figs"
RL, SL = "#c0392b", "#2c6fbb"
SETS = {
    "center_out": [("base", "RL\nfixed body", RL), ("base-sl", "supervised\nfixed body", SL),
                   ("base-noise-sl", "supervised,\nnoise 0.2,\nfixed body", "#7f8fa6"),
                   ("varbody-u300", "RL\nvaried bodies", RL), ("varbody-sl", "supervised\nvaried bodies", SL)],
    "codol": [("codol", "RL", RL), ("codol-sl", "supervised", SL), ("codol-cn0.2-sl", "supervised, noise 0.2", SL),
              ("codol-cn0.4-sl", "supervised, noise 0.4", SL), ("codol-cn0.7-sl", "supervised, noise 0.7", SL),
              ("codol-pinit", "RL", RL), ("codol-pinit-sl", "supervised", SL),
              ("codol-cn0.2-pinit-sl", "supervised, noise 0.2", SL),
              ("codol-cn0.4-pinit-sl", "supervised, noise 0.4", SL),
              ("codol-cn0.7-pinit-sl", "supervised, noise 0.7", SL)],
}
PANELS = [
    ("le_drive_max", "Largest Lyapunov exponent,\nnetwork driven by its recorded inputs", "per 10 ms step", 0.0),
    ("le_cl_max", "Largest Lyapunov exponent,\nnetwork and arm in closed loop", "per 10 ms step", 0.0),
    ("le_fp_max_median", "Largest Lyapunov exponent at fixed points\n(paper's method, input frozen)",
     "per 10 ms step", 0.0),
    ("jac_traj_rho_median", "Largest eigenvalue modulus of dF/dh\nalong the reaches", "modulus", 1.0),
    ("jac_fp_frac09", "Share of eigenvalues of dF/dh with modulus\nabove 0.9, at fixed points", "share of 64", None),
    ("fp_spread_median", "Spread of fixed points from perturbed starts\n(0 = one point, 1 = spread kept)",
     "ratio of distances", None),
]


def strip(ax, data, sets, key, ref):
    xs = []
    for i, (cell, _, color) in enumerate(sets):
        x = i + (0.6 if len(sets) > 5 and i >= 5 else 0.0)
        xs.append(x)
        if cell not in data:
            continue
        v = np.asarray(data[cell][key]["values"], float)
        jit = np.random.default_rng(i).uniform(-0.18, 0.18, len(v))
        ax.scatter(x + jit, v, s=9, color=color, alpha=0.55, lw=0)
        q25, med, q75 = np.nanpercentile(v, [25, 50, 75])
        ax.plot([x - 0.3, x + 0.3], [med, med], color="k", lw=1.6)
        ax.plot([x, x], [q25, q75], color="k", lw=1.0)
    if ref is not None:
        ax.axhline(ref, color="0.5", lw=0.8, ls="--")
    return xs


def figure(task, data, title, path):
    sets = SETS[task]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 9.0) if task == "codol" else (13, 7.8), constrained_layout=True)
    for ax, (key, name, unit, ref) in zip(axes.ravel(), PANELS):
        xs = strip(ax, data, sets, key, ref)
        ax.set_title(name, fontsize=9.5, pad=16 if task == "codol" else 6)
        ax.set_ylabel(unit, fontsize=9)
        ax.set_xticks(xs)
        if task == "codol":
            ax.set_xticklabels([lab for _, lab, _ in sets], fontsize=7, rotation=40, ha="right",
                               rotation_mode="anchor")
        else:
            ax.set_xticklabels([lab for _, lab, _ in sets], fontsize=7)
        ax.spines[["top", "right"]].set_visible(False)
        if task == "codol":
            for x0, x1, lab in ((xs[0], xs[4], "project starting weights"), (xs[5], xs[9], "paper's starting weights")):
                ax.annotate(lab, xy=((x0 + x1) / 2, 1.0), xycoords=("data", "axes fraction"), ha="center",
                            va="bottom", fontsize=7.5, color="0.35")
    fig.suptitle(title, fontsize=11)
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + ext), dpi=150)
    plt.close(fig)


def main():
    s = json.loads(SUMMARY.read_text())
    FIGS.mkdir(parents=True, exist_ok=True)
    figure("center_out", s["center_out"], "Task 1, delayed centre-out reach: stability of the trained networks "
           "(16 networks per set; dots = networks, bar = median, line = middle 50 %)", FIGS / "spectra_task1")
    figure("codol", s["codol"], "Task 2, random reaches: stability of the trained networks "
           "(16 networks per set; dots = networks, bar = median, line = middle 50 %)", FIGS / "spectra_task2")
    print("wrote", FIGS / "spectra_task1.png", FIGS / "spectra_task2.png")


if __name__ == "__main__":
    main()
