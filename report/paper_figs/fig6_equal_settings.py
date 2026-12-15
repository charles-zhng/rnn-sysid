"""Figure 6 (PRELIMINARY, 2 networks per pilot learner): the learner ladder of Fig 3B/3C retrained with every setting
held at the RL set's values (exp_54, 48e9 environment steps each). Plots only, from saved result files.

Panels
  A  Remake of Fig 3B. Rows 1-3 (supervised, no noise / + action noise 0.2 / + RL objective; 16 networks each) are
     fig3.data_B unchanged. Rows 4-8 are the exp_54 pilot learners (2 networks each): main marker = set-level
     position, small open markers = each network's position, no interval.
  B  Remake of Fig 3C: DSA position of the five pilot learners at checkpoints about every 6e9 environment steps
     (set-level line, per-network points faint).
  C  Remake of fig3c_vs_reward: the same DSA positions against the median test reward (256 fixed reaches) of the two
     networks at each checkpoint.

Position rule (identical to Fig 3B, report/codol_ladder.py): raw pos = d_S / (d_S + d_R), d_S / d_R = median
distance over pairs of different seeds to the 16 `codol-sl` / 16 `codol` networks; rescaled
(pos - pos_sup) / (pos_rl - pos_sup) with the reference sets' own positions. Per network: the same rule restricted to
that network's pairs. Pilot positions come from results/motornet/exp54/fig6_positions.json (report/exp54_ckpt.py).

    python report/paper_figs/fig6_equal_settings.py      (run through SLURM; the venv Python hangs on the login node)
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
import fig3  # noqa: E402
import style  # noqa: E402

ROOT = HERE.parents[1]
POS_JSON = ROOT / "results/motornet/exp54/fig6_positions.json"
REL = fig3.REL
KEY = fig3.KEY   # style key -> file key
N_OLD = 3        # rows reused from Fig 3B

PILOT = [  # top to bottom; line styles in panels B and C (greys only, as Fig 3C)
    dict(cell="codol-fs0.2-pglin-eq48e9", label="+ sampled gradient,\nwhole-trial returns", color="#a3abb6",
         marker="o", fill=False, ls=(0, (3, 2))),
    dict(cell="codol-fs0.2-pgcritic-eq48e9", label="+ critic as baseline", color="#7d8796", marker="s", fill=True,
         ls=(0, (3, 2))),
    dict(cell="codol-fs0.2-a2c-eq48e9", label="+ short rollouts", color="#5a6372", marker="^", fill=False, ls="-"),
    dict(cell="codol-fs0.2-noclip-eq48e9", label="+ minibatch epochs", color="#363c46", marker="D", fill=True,
         ls="-"),
    dict(cell="codol-fs0.2-eq48e9", label="+ clipping", color="#101215", marker="o", fill=True, ls="-"),
]
A_GAP = 0.6       # rows of extra space above the pilot rows in panel A
PRELIM = "Preliminary: 2 networks per learner in rows 4-8 and panels B, C"


def load(p):
    return json.loads(Path(p).read_text())


def data():
    P = load(POS_JSON)
    old = fig3.data_B()
    rows = []
    for L, r in zip(fig3.LEARNERS[:N_OLD], old["learners"][:N_OLD]):
        assert r["cell"] == L["cell"]
        rows.append(dict(label=L["label"], cell=r["cell"], n=16, pilot=False, color=L["color"] or style.NEUTRAL,
                         source="fig3.data_B (" + r.get("source", "reference set") + ")",
                         measures={k: dict(position=r["measures"][k]["position"], ci95=r["measures"][k]["ci95"],
                                           position_raw=r["measures"][k].get("position_raw"))
                                   for k in style.CORE}))
    # the reference-set positions used to rescale must be the ones Fig 3B used
    for k in style.CORE:
        e = old["end_levels"][k]
        f = P["ends_raw"][KEY[k]]
        assert np.isclose(e["supervised_raw"], f["supervised"]) and np.isclose(e["RL_raw"], f["RL"]), k
    for L in PILOT:
        F = P["final"][L["cell"]]
        rows.append(dict(label=L["label"], cell=L["cell"], n=2, pilot=True, color=style.NEUTRAL,
                         source=REL(POS_JSON), reward_per_seed=F["reward_per_seed"],
                         measures={k: dict(position=F["position"][KEY[k]]["set_level"],
                                           position_raw=F["position"][KEY[k]]["set_level_raw"],
                                           per_network=F["position"][KEY[k]]["per_network"],
                                           per_network_raw=F["position"][KEY[k]]["per_network_raw"],
                                           seeds=F["position"][KEY[k]]["seeds"]) for k in style.CORE}))
    lines = {}
    for L in PILOT:
        pts = P["along_training"][L["cell"]]["points"]
        lines[L["cell"]] = dict(label=L["label"].replace("\n", " "), points=[dict(
            env_steps=p["env_steps"], step=p["step"], dsa_position=p["dsa"]["set_level"],
            dsa_position_per_network=p["dsa"]["per_network"], dsa_position_raw=p["dsa"]["set_level_raw"],
            reward_per_seed=p["reward_per_seed"], reward_median=p["reward_median"],
            reward_per_seed_ckpt_curve=p["reward_per_seed_ckpt_curve"]) for p in pts])
    return P, rows, lines


def mark(ax, x, y, L, ms=4.5, alpha=1.0, z=4):
    ax.plot([x], [y], L["marker"], color=L["color"], mfc=L["color"] if L["fill"] else "white", mec=L["color"],
            mew=1.0, ms=ms, alpha=alpha, zorder=z)


def panel_A(axes, rows):
    ys = np.arange(len(rows))[::-1].astype(float)
    ys[:N_OLD] += A_GAP                       # extra room between the Fig 3B rows and the pilot rows for the note
    ydiv = (ys[N_OLD - 1] + ys[N_OLD]) / 2
    allx = [v for r in rows for k in style.CORE for v in [r["measures"][k]["position"]]
            + r["measures"][k].get("per_network", []) + r["measures"][k].get("ci95", [])]
    xlim = (min(-0.3, min(allx) - 0.1), max(1.3, max(allx) + 0.1))
    for ax, k in zip(axes, style.CORE):
        xs = []
        for y, r in zip(ys, rows):
            v = r["measures"][k]
            xs.append(v["position"])
            if r["pilot"]:
                for x in v["per_network"]:
                    ax.plot([x], [y], "o", color=r["color"], mfc="white", mec=r["color"], mew=0.8, ms=3.2, zorder=3)
                ax.plot([v["position"]], [y], "o", color=r["color"], ms=4.5, zorder=4)
            else:
                fig3.hbar(ax, v["position"], *v["ci95"], y, r["color"])
        ax.plot(xs, ys, color=style.LIGHT, lw=0.8, zorder=0)
        ax.axhline(ydiv, color="0.55", lw=0.5, ls=(0, (2, 2)), zorder=0)
        ax.set_title(fig3.B_TITLE[k], fontsize=style.FONT)
        ax.tick_params(axis="y", length=0)
        style.position_axis(ax, "x")
        ax.set_xlim(*xlim)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([r["label"] for r in rows])
    for ax in axes[1:]:
        ax.tick_params(axis="y", labelleft=False)
    axes[0].set_ylim(ys[-1] - 0.6, ys[0] + 0.6)
    tr = matplotlib.transforms.blended_transform_factory(axes[0].transAxes, axes[0].transData)
    axes[0].text(-0.04, ydiv - 0.08, "pilot, equal settings, 2 networks each", transform=tr, ha="right", va="top",
                 fontsize=style.FONT - 1.5, color="0.4", style="italic")
    return xlim


REWARD_MIN = -2.5     # checkpoints whose median test reward is below this are not yet trained; omitted in B and C
C_YLIM = (-2.5, -1.9)


def _series(L, lines, key):
    """x (billions of env steps) and the median series, NaN where the checkpoint is not yet trained (breaks the line)."""
    pts = lines[L["cell"]]["points"]
    x = np.array([p["env_steps"] for p in pts]) / 1e9
    ok = np.array([p["reward_median"] >= REWARD_MIN for p in pts])
    y = np.array([p[key] for p in pts], float)
    return pts, x, np.where(ok, y, np.nan), ok


def panel_B(ax, lines):
    """DSA position against environment steps, trained checkpoints only."""
    for L in PILOT:
        pts, x, y, ok = _series(L, lines, "dsa_position")
        for p, keep in zip(pts, ok):
            if keep:
                for v in p["dsa_position_per_network"]:
                    mark(ax, p["env_steps"] / 1e9, v, L, ms=2.6, alpha=0.25, z=2)
        ax.plot(x, y, ls=L["ls"], color=L["color"], lw=1.2, zorder=3)
        for xi, yi in zip(x[ok], y[ok]):
            mark(ax, xi, yi, L)
    style.position_axis(ax, "y")
    ax.set_ylabel("DSA position")
    ax.tick_params(axis="x", labelbottom=False)


def panel_C(ax, lines):
    """Median test reward against environment steps, same checkpoints and x-axis as B."""
    for L in PILOT:
        pts, x, y, ok = _series(L, lines, "reward_median")
        ax.plot(x, y, ls=L["ls"], color=L["color"], lw=1.2, zorder=3)
        for xi, yi in zip(x[ok], y[ok]):
            mark(ax, xi, yi, L, ms=3.8)
    ax.set_ylim(*C_YLIM)
    ax.set_yticks([-2.5, -2.3, -2.1, -1.9])
    ax.set_ylabel("Test reward")
    ax.set_xlim(4, 50)
    ax.set_xticks([6, 12, 24, 36, 48])
    ax.set_xlabel("Environment steps (billions)")
    return [f"{lines[L['cell']]['label']} at {p['env_steps'] / 1e9:.0f}e9 ({p['reward_median']:.2f})"
            for L in PILOT for p in lines[L["cell"]]["points"] if p["reward_median"] < REWARD_MIN]


def main():
    style.apply()
    P, rows, lines = data()
    fig = plt.figure(figsize=(style.FULL_WIDTH, 7.4))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.35, 1.0], hspace=0.42)
    top = outer[0].subgridspec(1, 4, wspace=0.18)
    axA = [fig.add_subplot(top[0])]
    axA += [fig.add_subplot(top[i], sharey=axA[0]) for i in range(1, 4)]
    bot = outer[1].subgridspec(2, 1, height_ratios=[1.5, 1.0], hspace=0.25)
    axB = fig.add_subplot(bot[0])
    axC = fig.add_subplot(bot[1], sharex=axB)
    xlimA = panel_A(axA, rows)
    panel_B(axB, lines)
    off_C = panel_C(axC, lines)
    allv = [v for l in lines.values() for p in l["points"] if p["reward_median"] >= REWARD_MIN
            for v in [p["dsa_position"]] + p["dsa_position_per_network"]]
    axB.set_ylim(min(-0.1, min(allv) - 0.1), max(1.3, max(allv) + 0.1))
    axC.text(0.99, 0.04, f"checkpoints with median reward below {REWARD_MIN} omitted", transform=axC.transAxes,
             ha="right", va="bottom", fontsize=style.FONT - 2, color="0.4")
    h = [plt.Line2D([], [], ls=L["ls"], marker=L["marker"], color=L["color"], mfc=L["color"] if L["fill"] else "white",
                    mec=L["color"], ms=4.5, lw=1.1) for L in PILOT]
    fig.subplots_adjust(left=0.27, right=0.985, top=0.9, bottom=0.14)
    fig.legend(h, [L["label"].replace("\n", " ") for L in PILOT], loc="lower center", ncol=3,
               bbox_to_anchor=(0.62, 0.0), handlelength=2.6, columnspacing=1.2)
    for ax, letter, dy in ((axA[0], "A", 0.055), (axB, "B", 0.01), (axC, "C", 0.01)):
        bb = ax.get_position()
        fig.text(0.01 if ax is axA[0] else 0.12, bb.y1 + dy, letter,
                 fontsize=style.FONT + 2, fontweight="bold", ha="left", va="bottom")
    out = style.save(fig, "fig6")
    numbers = {
        "figure": "fig6", "script": REL(__file__), "preliminary": PRELIM,
        "task": "task 2 (random reaches after Codol et al.), project starting weights, GRU-64; pilot learners: "
                "exp_54, every setting held at the RL set's values, 48e9 environment steps, seeds 0 and 1",
        "position_rule": "raw pos = d_S / (d_S + d_R), d_S and d_R the median distances over pairs of different "
                         "seeds to the 16 plain supervised (codol-sl) and the 16 standard RL (codol) networks; "
                         "per network: the same rule restricted to that network's pairs",
        "plotted_scale": "(pos - pos_supervised_set) / (pos_RL_set - pos_supervised_set), reference sets' own "
                         "positions from results/motornet/codol/ladder_project.json (as Fig 3B)",
        "intervals": "rows 1-3: Fig 3B's 95 % bootstrap over 16 networks; pilot rows and panels B, C: none (2 networks)",
        "measure_keys": KEY, "ends_raw": P["ends_raw"], "check_fig3B_row": P["check_fig3B_row"],
        "panel_A_xlim": list(xlimA), "panel_C_ylim": list(C_YLIM), "panels_B_C_omitted_untrained": off_C, "panel_A": rows, "panel_B_C": lines, "source": REL(POS_JSON),
    }
    (HERE / "fig6_numbers.json").write_text(json.dumps(numbers, indent=1, default=float))
    print("wrote", out, HERE / "fig6_numbers.json")
    for r in rows:
        print(f"A {r['label'].replace(chr(10), ' ')[:40]:40s} " + " | ".join(
            f"{k}: {r['measures'][k]['position']:.2f}" + (
                f" ({', '.join(f'{x:.2f}' for x in r['measures'][k]['per_network'])})" if r["pilot"] else "")
            for k in style.CORE))
    for c, l in lines.items():
        print("B/C", c, [(round(p["env_steps"] / 1e9, 1), round(p["dsa_position"], 2),
                          [round(v, 2) for v in p["dsa_position_per_network"]], round(p["reward_median"], 3))
                         for p in l["points"]])


if __name__ == "__main__":
    main()
