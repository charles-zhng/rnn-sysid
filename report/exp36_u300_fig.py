"""Exp 36: the earlier, under-trained varied-body RL set (`varbody`) against the whole-episode recipe set
(`varbody-u300`, runs `varbody__s*_t4u300mb32_6e9`; the RL varied-body set of task 1 since 2026-11-25), side by side.
Reads only saved outputs:
  results/motornet/exp36/{a,d_varbody,c_sl_rl,c_rl_sl}{_first_rl_set,_u300}.json     (report/analyze_exp36.py)
  results/motornet/exp36_features/<run>.json                              (scripts/exp36_features.py)
Writes report/exp36_figs/u300_compare.{png,pdf}, report/exp36_figs/u300_features.{png,pdf} and
results/motornet/exp36/u300_compare_summary.json (every number in the figures, plus the heaviest arm).
  python report/exp36_u300_fig.py
"""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "motornet" / "exp36"
FEAT = ROOT / "results" / "motornet" / "exp36_features"
FIGS = ROOT / "report" / "exp36_figs"

COMPARISONS = [("a", "Which body condition? RL networks"),
               ("d_varbody", "Which algorithm? Varied bodies"),
               ("c_sl_rl", "Body condition of supervised networks, read from an RL model set"),
               ("c_rl_sl", "Body condition of RL networks, read from a supervised model set")]
MEASURES = {  # the six measures of report/exp36_summary_fig.py
    "kinematic + EMG perturbation response": "push response: hand movement + EMG",
    "feedback kernel (IV)": "sensory-to-EMG feedback filter (fit using pushes)",
    "InputDSA input response, with pushes": "neural response to sensory input (InputDSA), pushes",
    "trial-averaged kinematics and EMG": "average reach: hand movement + EMG",
    "representational geometry": "neural activity patterns (geometry)",
    "DSA": "neural dynamics (DSA)",
}
VERSIONS = [("_first_rl_set", "earlier RL varied-body set (under-trained)", "0.55", 0.15),
            ("_u300", "whole-episode RL varied-body set (the RL varied-body set)", "#CC79A7", -0.15)]
ARMS = ("same", "inertia x2")

SETS = [("varbody", "", "RL varied,\nearlier", "0.45"), ("varbody", "_t4u300mb32_6e9", "RL varied,\nwhole-episode", "#CC79A7"),
        ("varbody-sl", "", "supervised\nvaried", "#009E73")]
FEATURES = {  # key -> (title, y label, log scale)
    "prep_ratio": ("Preparatory activity relative to reach activity", "largest change before go / during reach", False),
    "final_n_slow": ("Slow recurrent modes, final hold", "eigenvalues of dF/dh with modulus > 0.9", False),
    "u_pre_go": ("Mean muscle command before go", "mean command, last 0.5 s before go", False),
    "cocontraction_pre_go": ("Co-contraction before go", "sum over pairs of min(flexor, extensor)", False),
    "effort": ("Total muscle effort", "sum of squared commands x time (s)", False),
    "push_pre_go_disp_cm": ("Push before go: hand displacement", "peak displacement (cm)", True),
    "w_change_recurrent": ("Recurrent weights moved from start", "Frobenius norm of change", False),
}


def comparison_numbers():
    out = {}
    for name, _ in COMPARISONS:
        for suf, *_ in VERSIONS:
            res = json.loads((RES / f"{name}{suf}.json").read_text())
            assert res.get("assigned_to") is None
            out[name + suf] = {arm: {m: {k: res["scores"][arm][m][k] for k in ("correct", "n", "pct", "ci95_pct")}
                                     for m in MEASURES} for arm in ARMS}
            out[name + suf]["chance_pct"] = res["chance_pct"]
    return out


def plot_comparisons(nums):
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), sharey=True)
    meas = list(MEASURES)
    for ax, (name, title) in zip(axes, COMPARISONS):
        ax.axvline(nums[name + "_u300"]["chance_pct"], color="0.5", ls="--", lw=0.8)
        for suf, _, col, dy in VERSIONS:
            for i, m in enumerate(meas):
                s = nums[name + suf]["same"][m]
                y = len(meas) - 1 - i + dy
                ax.plot(s["ci95_pct"], [y, y], color=col, lw=1.2, solid_capstyle="butt")
                ax.plot(s["pct"], y, "o", ms=4.5, color=col, zorder=3)
        ax.set_title("\n".join(textwrap.wrap(title, 34)), fontsize=8)
        ax.set_xlim(-3, 103); ax.set_xticks([0, 50, 100]); ax.set_ylim(-0.6, len(meas) - 0.4)
        ax.grid(axis="y", color="0.92", lw=0.6); ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(meas)), [MEASURES[m] for m in reversed(meas)])
    fig.suptitle("Earlier (under-trained) against whole-episode RL varied-body set, same arm as the model set "
                 "(32 test networks per score; random chance 50 %)", fontsize=9)
    fig.supxlabel("% of test networks assigned to the correct group (bars: 95 % interval)", fontsize=8, y=0.08)
    handles = [Line2D([], [], color=col, marker="o", ms=4.5, lw=1.2, label=lab) for _, lab, col, _ in VERSIONS]
    handles.append(Line2D([], [], color="0.5", ls="--", lw=0.8, label="random chance"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"u300_compare.{ext}", dpi=200)
    plt.close(fig)


def feature_values():
    vals = {}
    for reg, tag, *_ in SETS:
        rows = [json.loads((FEAT / f"2link_muscle_mn__gru64__{reg}__s{s}{tag}.json").read_text()) for s in range(16)]
        vals[reg + tag] = {k: np.array([r.get(k, np.nan) for r in rows], float) for k in FEATURES}
    out = {}
    sup = vals["varbody-sl"]
    for k in FEATURES:
        e = {}
        for reg, tag, *_ in SETS:
            v = vals[reg + tag][k]
            e[reg + tag] = dict(median=float(np.nanmedian(v)), min=float(np.nanmin(v)), max=float(np.nanmax(v)),
                                n=int(np.isfinite(v).sum()))
        for tag in ("", "_t4u300mb32_6e9"):
            d = vals["varbody" + tag][k] - sup[k]
            d = d[np.isfinite(d)]
            md = float(np.median(d))
            e[f"paired_rl{tag}_minus_sl"] = dict(median_diff=md, n=int(len(d)),
                                                 n_same_sign=int((np.sign(d) == np.sign(md)).sum()) if md else 0)
        out[k] = e
    return vals, out


def plot_features(vals):
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.6))
    rng = np.random.default_rng(0)
    for ax, (k, (title, ylab, logy)) in zip(axes.flat, FEATURES.items()):
        for i, (reg, tag, lab, col) in enumerate(SETS):
            v = vals[reg + tag][k]
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=9, color=col, alpha=0.8, lw=0)
            ax.plot([i - 0.28, i + 0.28], [np.nanmedian(v)] * 2, color="k", lw=1.5)
        ax.set_xticks(range(len(SETS)), [s[2] for s in SETS], fontsize=7)
        ax.set_title("\n".join(textwrap.wrap(title, 32)), fontsize=8)
        ax.set_ylabel("\n".join(textwrap.wrap(ylab, 34)), fontsize=7)
        if logy:
            ax.set_yscale("log")
        ax.spines[["top", "right"]].set_visible(False)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0, 0.5, "16 networks per set, nominal body;\none dot per network, bar = median.\n"
                       "Earlier RL set: 3e9 steps, unroll 64.\nWhole-episode RL set: 6e9 steps, unroll 300.",
                       fontsize=7.5, va="center")
    fig.suptitle("Features that differed between RL and supervised networks on varied bodies", fontsize=9)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"u300_features.{ext}", dpi=200)
    plt.close(fig)


def main():
    matplotlib.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                                "pdf.fonttype": 42})
    nums = comparison_numbers()
    plot_comparisons(nums)
    vals, feats = feature_values()
    plot_features(vals)
    (RES / "u300_compare_summary.json").write_text(json.dumps(dict(comparisons=nums, features=feats), indent=1))
    for name, _ in COMPARISONS:
        for arm in ARMS:
            print(f"{name:10s} {arm:11s} " + " | ".join(
                f"{MEASURES[m][:22]:22s} {nums[name + '_first_rl_set'][arm][m]['pct']:5.1f} -> {nums[name + '_u300'][arm][m]['pct']:5.1f}"
                for m in MEASURES))
    for k, e in feats.items():
        print(k, {s: round(v["median"], 4) for s, v in e.items() if "median" in v},
              {s: (round(v["median_diff"], 4), f"{v['n_same_sign']}/{v['n']}") for s, v in e.items() if "median_diff" in v})
    print("wrote", FIGS / "u300_compare.png", FIGS / "u300_features.png", RES / "u300_compare_summary.json")


if __name__ == "__main__":
    main()
