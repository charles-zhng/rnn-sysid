"""Figure 6, panel B replotted against optimizer updates (PRELIMINARY, 2 networks per learner; exp_54). Plots only, from
results/motornet/exp54/updates_positions.json (report/exp54_updates.py).

x axis: total optimizer updates (Adam steps) at each checkpoint = batches done x updates per batch (1 for the
learners without batch reuse: whole-trial learners and short rollouts; 4 epochs x 16 minibatches = 64 for
"+ minibatch epochs" and "+ clipping"), log scale.
  A  DSA position (as Fig 6B: set-level line, per-network points faint). The shaded band is the update range covered by
     the three learners without batch reuse.
  B  test reward (median of the 2 networks, 256 fixed reaches) at the same checkpoints.
  C-E  the other three measures, same rule (positions not shown in Fig 6B; computed by report/exp54_updates.py).
The two batch-reuse learners have extra checkpoints at 0.2, 0.4, 0.6, 0.8, 2 and 4e9 env steps (recorded for this
figure; open-ringed in the plot) so that their curves overlap the update range of the others.
Markers, line styles and legend as Fig 6 (report/paper_figs/fig6_equal_settings.py).
    python report/paper_figs/fig6_updates.py      (through SLURM; the venv Python hangs on the login node)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fig6_equal_settings as f6  # noqa: E402
import style  # noqa: E402

ROOT = HERE.parents[1]
SRC = ROOT / "results/motornet/exp54/updates_positions.json"
KEY = f6.KEY
REW_LIM = (-3.2, -1.8)


def lines():
    P = json.loads(SRC.read_text())
    return P, {L["cell"]: P["learners"][L["cell"]] for L in f6.PILOT}


def plot_measure(ax, D, val, per=None):
    for L in f6.PILOT:
        pts = D[L["cell"]]["points"]
        x = np.array([p["optimizer_updates"] for p in pts], float)
        y = np.array([val(p) for p in pts])
        if per is not None:
            for p in pts:
                for v in per(p):
                    f6.mark(ax, p["optimizer_updates"], v, L, ms=2.8, alpha=0.3, z=2)
        ax.plot(x, y, ls=L["ls"], color=L["color"], lw=1.1, zorder=3)
        for p, xi, yi in zip(pts, x, y):
            f6.mark(ax, xi, yi, L)
            if p["extra_checkpoint"]:
                ax.plot([xi], [yi], "o", mfc="none", mec=L["color"], mew=0.6, ms=7.5, zorder=4)


def band(ax, D):
    xs = [p["optimizer_updates"] for c, d in D.items() if d["updates_per_batch"] == 1 for p in d["points"]]
    ax.axvspan(min(xs), max(xs), color="0.93", zorder=0, lw=0)
    return min(xs), max(xs)


def setup_x(ax, label=True):
    ax.set_xscale("log")
    ax.set_xlim(7e3, 1e7)
    if label:
        ax.set_xlabel("Optimizer updates")


def main():
    style.apply()
    P, D = lines()
    fig = plt.figure(figsize=(style.FULL_WIDTH, 6.6))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.25, 1.0], hspace=0.5)
    top = outer[0].subgridspec(1, 2, width_ratios=[1.6, 1.0], wspace=0.32)
    bot = outer[1].subgridspec(1, 3, wspace=0.12)
    axA, axB = fig.add_subplot(top[0]), fig.add_subplot(top[1])
    axs = [fig.add_subplot(bot[0])]
    axs += [fig.add_subplot(bot[i], sharey=axs[0]) for i in (1, 2)]

    rng = band(axA, D)
    plot_measure(axA, D, lambda p: p["position"]["DSA"]["set_level"], lambda p: p["position"]["DSA"]["per_network"])
    allv = [v for d in D.values() for p in d["points"] for v in [p["position"]["DSA"]["set_level"]]
            + p["position"]["DSA"]["per_network"]]
    axA.set_ylim(min(-0.3, min(allv) - 0.1), max(1.3, max(allv) + 0.1))
    style.position_axis(axA, "y")
    setup_x(axA)
    axA.set_ylabel("Dynamical similarity analysis\n(DSA) position")
    axA.text(np.sqrt(rng[0] * rng[1]), axA.get_ylim()[0] + 0.04, "update range of the\nlearners without batch reuse",
             ha="center", va="bottom", fontsize=style.FONT - 1.5, color="0.4")

    band(axB, D)
    plot_measure(axB, D, lambda p: p["reward_median"], lambda p: p["reward_per_seed"])
    setup_x(axB)
    axB.set_ylim(*REW_LIM)
    axB.set_ylabel("Test reward (median of 2 networks)")
    off = {}
    for L in f6.PILOT:
        for p in D[L["cell"]]["points"]:
            if p["reward_median"] < REW_LIM[0]:
                off.setdefault(L["label"].split(",")[0].replace("\n", " "), []).append(
                    f"{p['optimizer_updates']:,} ({p['reward_median']:.1f})")
    if off:
        lo = [float(x.split("(")[1].rstrip(")")) for v in off.values() for x in v]
        axB.text(0.98, 0.03, f"{sum(map(len, off.values()))} checkpoints below the axis\n(reward {min(lo):.0f} to "
                 f"{max(lo):.1f}; listed in\nfig6_updates_numbers.json)", transform=axB.transAxes, ha="right",
                 va="bottom", fontsize=style.FONT - 1.5, color="0.4", linespacing=1.1)

    allo = []
    for ax, k in zip(axs, ("filter", "push", "activity")):
        m = KEY[k]
        band(ax, D)
        plot_measure(ax, D, lambda p, m=m: p["position"][m]["set_level"],
                     lambda p, m=m: p["position"][m]["per_network"])
        allo += [v for d in D.values() for p in d["points"] for v in [p["position"][m]["set_level"]]
                 + p["position"][m]["per_network"]]
        setup_x(ax)
        ax.set_title(style.LABEL[k], fontsize=style.FONT)
        style.position_axis(ax, "y")
    axs[0].set_ylim(min(-0.3, min(allo) - 0.1), max(1.3, max(allo) + 0.1))
    axs[0].set_ylabel("Position")
    for ax in axs[1:]:
        ax.tick_params(axis="y", labelleft=False)

    h = [plt.Line2D([], [], ls=L["ls"], marker=L["marker"], color=L["color"], mfc=L["color"] if L["fill"] else "white",
                    mec=L["color"], ms=4.5, lw=1.1) for L in f6.PILOT]
    h.append(plt.Line2D([], [], ls="none", marker="o", mfc="none", mec="0.3", mew=0.6, ms=7.5))
    labels = [L["label"].replace("\n", " ") for L in f6.PILOT] + ["extra checkpoint (this figure)"]
    fig.subplots_adjust(left=0.13, right=0.985, top=0.95, bottom=0.15)
    fig.legend(h, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.55, 0.0), handlelength=2.6,
               columnspacing=1.2)
    for ax, letter in ((axA, "A"), (axB, "B"), (axs[0], "C"), (axs[1], "D"), (axs[2], "E")):
        bb = ax.get_position()
        fig.text(bb.x0 - (0.09 if ax in (axA, axs[0]) else 0.07 if ax is axB else 0.015), bb.y1 + 0.015, letter,
                 fontsize=style.FONT + 2, fontweight="bold", ha="left", va="bottom")
    out = style.save(fig, "fig6_updates")
    numbers = {"figure": "fig6_updates", "script": f6.REL(__file__), "source": f6.REL(SRC),
               "preliminary": "2 networks (seeds 0, 1) per learner; no intervals",
               "x_axis": "optimizer updates = batches done x updates per batch (log scale)",
               "updates_per_batch": {c: dict(updates_per_batch=d["updates_per_batch"],
                                             env_steps_per_batch=d["env_steps_per_batch"],
                                             source=d["update_count_source"]) for c, d in D.items()},
               "band_no_reuse_update_range": list(rng), "panel_B_ylim": list(REW_LIM), "panel_B_off_axis": off,
               "position_rule": P["position_rule"], "ends_raw": P["ends_raw"],
               "learners": {c: dict(label=L["label"].replace("\n", " "), points=[dict(
                   optimizer_updates=p["optimizer_updates"], batches=p["batches"], env_steps=p["env_steps"],
                   extra_checkpoint=p["extra_checkpoint"], reward_per_seed=p["reward_per_seed"],
                   reward_median=p["reward_median"],
                   position={k: dict(set_level=p["position"][KEY[k]]["set_level"],
                                     per_network=p["position"][KEY[k]]["per_network"]) for k in style.CORE})
                   for p in D[c]["points"]]) for L in f6.PILOT for c in [L["cell"]]}}
    (HERE / "fig6_updates_numbers.json").write_text(json.dumps(numbers, indent=1, default=float))
    print("wrote", out, HERE / "fig6_updates_numbers.json")
    for L in f6.PILOT:
        d = D[L["cell"]]
        print(L["cell"], "updates/batch", d["updates_per_batch"])
        for p in d["points"]:
            print(f"  {p['optimizer_updates']:>9,} upd {p['env_steps'] / 1e9:6.2f}e9 env "
                  f"{'x' if p['extra_checkpoint'] else ' '} R {p['reward_median']:7.2f} | " + " ".join(
                      f"{k} {p['position'][KEY[k]]['set_level']:.2f}" for k in style.CORE))


if __name__ == "__main__":
    main()
