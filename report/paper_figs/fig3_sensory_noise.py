"""Figure 3, sensory-noise version (exp_57): does sensory noise in training move networks toward RL the way motor
noise does? Plots only, from results/motornet/exp57/summary.json (scripts/exp57_sensory_noise.py analyze).
Task 2 (random reaches), project starting weights, GRU-64, 16 networks per group.

Panels
  A  Supervised networks: position between learners on the four core measurements, motor noise 0.2 / 0.7
     (Figure 3A's rows, filled) next to sensory noise at the matched reward cost (open; same shade = same cost).
     Sensory 0.09 (about 2 x the cost of motor 0.7) has no motor partner; motor 0.4 has no sensory partner and is left out.
  B  RL networks trained with the same three sensory-noise levels.
  C  RL against supervised at each sensory-noise level (both learners trained with that noise): % of the 32 networks
     whose nearest other network (same starting weights excluded) is of the same learner; 95 % Clopper-Pearson.

Position: as report/paper_figs/fig3.py (0 = the supervised model set, 1 = the RL model set; 95 % bootstrap over the
group's 16 networks).
    python report/paper_figs/fig3_sensory_noise.py      (through SLURM; the venv Python hangs on the login node)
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
import style  # noqa: E402

ROOT = HERE.parents[1]
SUMMARY = ROOT / "results/motornet/exp57/summary.json"
KEY = {"filter": "filter", "push": "push", "activity": "activity", "dsa": "dsa"}   # summary.json uses the style keys
MOTOR = (0.2, 0.7, None)   # motor partner of each sensory level, by reward cost
SL_SHADES = ("#6baed6", "#0b6fae", "#08306b")      # as fig3.py: darker = more noise
RL_SHADES = ("#f2a65a", "#c85a00", "#7a3300")


def hbar(ax, x, lo, hi, y, color, fill=True, marker="o", ms=4.5):
    ax.plot([lo, hi], [y, y], color=color, lw=1.0, solid_capstyle="butt", zorder=3)
    ax.plot([x], [y], marker, color=color, mfc=color if fill else "white", mec=color, mew=1.0, ms=ms, zorder=4)


def rows_panel(ax, S, lanes, ylabels=True):
    ks = style.CORE
    ys = np.arange(len(ks))[::-1].astype(float)
    n = len(lanes)
    offs = np.linspace(0.32, -0.32, n) if n > 1 else [0.0]
    for y, k in zip(ys, ks):
        G = S["positions"][KEY[k]]["groups"]
        for (g, col, fill, mk), dy in zip(lanes, offs):
            v = G[g]
            hbar(ax, v["position"], *v["ci95"], y + dy, col, fill, mk)
    ax.set_yticks(ys)
    ax.set_yticklabels([style.LABEL[k] for k in ks] if ylabels else [])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(ks) - 0.4)
    style.position_axis(ax, "x")
    ax.set_xlabel("Position between learners")
    lo = min(min(S["positions"][KEY[k]]["groups"][g]["ci95"][0] for g, *_ in lanes) for k in ks)
    hi = max(max(S["positions"][KEY[k]]["groups"][g]["ci95"][1] for g, *_ in lanes) for k in ks)
    ax.set_xlim(min(-0.35, lo - 0.08), max(1.35, hi + 0.08))


def main():
    style.apply()
    S = json.loads(SUMMARY.read_text())
    L = S["levels"]
    lvl = [f"{x:g}" for x in L]
    fig = plt.figure(figsize=(style.FULL_WIDTH, 4.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 0.75], wspace=0.35)
    axA, axB, axC = (fig.add_subplot(gs[i]) for i in range(3))

    lanesA = []
    for i, m in enumerate(MOTOR):
        if m is not None:
            lanesA.append((f"motor {m}", SL_SHADES[i], True, "o"))
        lanesA.append((f"SL sensory {lvl[i]}", SL_SHADES[i], False, "s"))
    rows_panel(axA, S, lanesA)
    # column-major legend: motor levels on the left, the sensory level of the same reward cost on its right
    hA, tA = [], []
    for i, m in enumerate(MOTOR):
        hA.append(plt.Line2D([], [], marker="o", color=SL_SHADES[i], ls="", ms=4.5) if m is not None
                  else plt.Line2D([], [], ls="", marker=""))
        tA.append(f"motor {m}" if m is not None else "")
    for i in range(len(MOTOR)):
        hA.append(plt.Line2D([], [], marker="s", color=SL_SHADES[i], mfc="white", ls="", ms=4.5))
        tA.append(f"sensory {lvl[i]}")
    axA.legend(hA, tA, title="noise level (same shade = same reward cost)", title_fontsize=style.FONT - 1,
               loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.2), handletextpad=0.3, columnspacing=1.2,
               fontsize=style.FONT - 1)
    axA.set_title("Supervised networks", fontsize=style.FONT, color=style.SL)

    lanesB = [(f"RL sensory {lvl[i]}", RL_SHADES[i], False, "s") for i in range(len(L))]
    rows_panel(axB, S, lanesB, ylabels=False)
    hB = [plt.Line2D([], [], marker="s", color=c, mfc="white", ls="", ms=4.5) for c in RL_SHADES[:len(L)]]
    axB.legend(hB, lvl, title="sensory noise level", title_fontsize=style.FONT - 1, loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, -0.2), handletextpad=0.2, columnspacing=0.8, fontsize=style.FONT - 1)
    axB.set_title("RL networks, sensory noise", fontsize=style.FONT, color=style.RL)

    # C: RL vs supervised, both with sensory noise, per level
    ks = style.CORE
    x = np.arange(len(ks))
    w = 0.22
    for i, lv in enumerate(lvl):
        p, lo, hi = [], [], []
        for k in ks:
            v = S["rl_vs_sl"][KEY[k]][lv]
            p.append(v["pct"])
            lo.append(v["pct"] - v["ci95_pct"][0])
            hi.append(v["ci95_pct"][1] - v["pct"])
        axC.errorbar(x + (i - (len(lvl) - 1) / 2) * w, p, yerr=[lo, hi], fmt="s", color=style.NEUTRAL,
                     mfc=["#d0d5dd", "#8a94a3", "#3b4350"][i], mec=style.NEUTRAL, ms=4, lw=0.9, capsize=0,
                     label=f"sensory noise {lv}")
    style.chance_line(axC)
    axC.text(-0.45, 53, "random chance", ha="left", va="bottom", fontsize=style.FONT - 1.5, color=style.CHANCE)
    axC.set_xticks(x)
    axC.set_xticklabels(["Filter", "Push", "Activity", "DSA"], fontsize=style.FONT - 1.5)
    axC.set_title("RL vs supervised,\nsame sensory noise", fontsize=style.FONT)
    axC.set_xlim(-0.5, len(ks) - 0.5)
    axC.set_ylim(0, 105)
    axC.set_yticks([0, 25, 50, 75, 100])
    axC.set_ylabel("% assigned to the correct learner")
    axC.legend(loc="lower left", handletextpad=0.2, borderaxespad=0.1, fontsize=style.FONT - 1.5)
    fig.subplots_adjust(left=0.2, right=0.99, top=0.88, bottom=0.33)
    for ax, letter in ((axA, "A"), (axB, "B"), (axC, "C")):
        bb = ax.get_position()
        fig.text(bb.x0 - (0.19 if ax is axA else 0.03 if ax is axB else 0.06), 0.92, letter,
                 fontsize=style.FONT + 2, fontweight="bold", ha="left", va="bottom")
    out = style.save(fig, "fig3_sensory_noise")
    nums = {"figure": "fig3_sensory_noise", "script": str(Path(__file__).relative_to(ROOT)),
            "source": str(SUMMARY.relative_to(ROOT)), "levels": L, "rl_suffix": S["rl_suffix"],
            "panel_A": {k: {g: S["positions"][KEY[k]]["groups"][g] for g, *_ in lanesA} for k in ks},
            "panel_B": {k: {g: S["positions"][KEY[k]]["groups"][g] for g, *_ in lanesB} for k in ks},
            "panel_C": {k: S["rl_vs_sl"][KEY[k]] for k in ks}}
    (HERE / "fig3_sensory_noise_numbers.json").write_text(json.dumps(nums, indent=1, default=float))
    print("wrote", out)


if __name__ == "__main__":
    main()
