"""Exp 36 summary figure: six key comparisons x six measures, on the recording arm and the heaviest test arm.

Reads only results/motornet/exp36/<name>.json (written by report/analyze_exp36.py) and writes
report/exp36_figs/summary.{png,pdf}.
  python report/exp36_summary_fig.py
"""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "motornet" / "exp36"
FIGS = ROOT / "report" / "exp36_figs"

# (JSON name, panel title), row by row
PANELS = [[("b", "Which body condition? Supervised networks"),
           ("a", "Which body condition? RL networks"),
           ("c_rl_sl", "Body condition of RL networks, read from a supervised model set")],
          [("d_base", "Which algorithm? Fixed body"),
           ("d_varbody", "Which algorithm? Varied bodies"),
           ("c_sl_rl", "Body condition of supervised networks, read from an RL model set")]]
# measure key -> readable label (copied from MEAS in report/analyze_exp36.py), top to bottom
MEASURES = {
    "kinematic + EMG perturbation response": "push response: hand movement + EMG",
    "feedback kernel (IV)": "sensory-to-EMG feedback filter (fit using pushes)",
    "InputDSA input response, with pushes": "neural response to sensory input (InputDSA), pushes",
    "trial-averaged kinematics and EMG": "average reach: hand movement + EMG",
    "representational geometry": "neural activity patterns (geometry)",
    "DSA": "neural dynamics (DSA)",
}
ARMS = [("same", "same arm as the model set (second recording)", "o", 0.13),
        ("inertia x2", "heaviest test arm (inertia ×2)", "o", -0.13)]  # key, legend, marker, y offset
COLOR = "#1f4e79"


def load(name):
    res = json.loads((RES / f"{name}.json").read_text())
    assert res.get("assigned_to") is None, f"{name}: scores are not 'assigned to the correct group'"
    return res


def main():
    matplotlib.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                                "pdf.fonttype": 42})
    meas = list(MEASURES)
    ns = set()
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharey=True, sharex=True)
    for row, panels in zip(axes, PANELS):
        for ax, (name, title) in zip(row, panels):
            res = load(name)
            ax.axvline(res["chance_pct"], color="0.5", ls="--", lw=0.8)
            for (arm, _, marker, dy), filled in zip(ARMS, (True, False)):
                for i, m in enumerate(meas):
                    s = res["scores"][arm][m]
                    ns.add(s["n"])
                    lo, hi = s["ci95_pct"]
                    y = len(meas) - 1 - i + dy
                    ax.plot([lo, hi], [y, y], color=COLOR, lw=1, solid_capstyle="butt")
                    ax.plot(s["pct"], y, marker, ms=4, color=COLOR, mec=COLOR, mew=1,
                            mfc=COLOR if filled else "white", zorder=3)
            ax.set_title("\n".join(textwrap.wrap(title, 38)), fontsize=8)
            ax.set_xlim(-3, 103); ax.set_xticks([0, 50, 100]); ax.set_ylim(-0.6, len(meas) - 0.4)
            ax.grid(axis="y", color="0.92", lw=0.6)
            ax.tick_params(axis="y", length=0)
    for ax in axes[:, 0]:
        ax.set_yticks(range(len(meas)), [MEASURES[m] for m in reversed(meas)])
    n_txt = "32 test networks per panel" if ns == {32} else f"n = {', '.join(map(str, sorted(ns)))} test networks"
    fig.suptitle(f"What tells the groups apart ({n_txt}; random chance 50 %)", fontsize=9)
    fig.supxlabel("% of test networks assigned to the correct group (bars: 95 % interval)", fontsize=8, y=0.045)
    handles = [Line2D([], [], color=COLOR, marker="o", ms=4, lw=1, mfc=c, label=lab)
               for (_, lab, _, _), c in zip(ARMS, (COLOR, "white"))]
    handles.append(Line2D([], [], color="0.5", ls="--", lw=0.8, label="random chance"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"summary.{ext}", dpi=200)
    print("n per score:", sorted(ns), "->", FIGS / "summary.png")


if __name__ == "__main__":
    main()
