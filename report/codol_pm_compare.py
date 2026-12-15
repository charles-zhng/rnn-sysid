"""Task 2 on the point mass (exp_39) against the arm: distances (report/codol_compare.py, unchanged code), the
percent-correct rule (report/codol_percent.py / analyze_exp36.score, unchanged), and one figure that puts the arm and
the point mass side by side per measure.

Point-mass sets (16 seeds each): codolpm-sl (supervised, small held noise), codolpm-cn0.4-sl (supervised, per-step
noise 0.4), codolpm (RL). Arm numbers are read from results/motornet/codol/percent_project.json (project starting
weights; distances and percent from report/codol_compare.py job 63440532 and report/codol_percent.py).

Writes results/motornet/codol_pm/{compare_pointmass.json, distances_pointmass.npz, features_pointmass.csv,
percent_pointmass.json, arm_vs_pointmass.json} and report/exp39_figs/{codol_distances_pointmass,
codol_noise_dose_pointmass, arm_vs_pointmass}.{png,pdf}.
    python report/codol_pm_compare.py [--skip-distances]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "report"))
import codol_compare as cc     # noqa: E402
import codol_percent as cp     # noqa: E402
import analyze_exp36 as a36    # noqa: E402

RES = ROOT / "results/motornet/codol_pm"
FIGS = ROOT / "report/exp39_figs"
ARM = ROOT / "results/motornet/codol/percent_project.json"
TAG = "pointmass"
SL_TAG = ""          # run-name suffix of the supervised set (--sl-tag); outputs then get it as well
SEEDS = list(range(16))
LABELS = {"push": "push\nresponse", "fb_filter": "feedback\nfilter", "inputdsa_irf": "InputDSA\ninput response",
          "inputdsa_A": "InputDSA\ndynamics", "avg_reach": "average\nreach", "geometry": "activity patterns\n(CKA)",
          "DSA": "DSA"}
ARM_C, PM_C = "#0072B2", "#E69F00"


def run_compare():
    cc.RES, cc.SIG, cc.FIGS = RES, RES / "sig", FIGS
    cc.CKPT = ROOT / "checkpoints/motornet/2link_muscle_mn/codol_reach_pm"
    cc.cells = lambda init: {"sl": "codolpm-sl", "n0.4": "codolpm-cn0.4-sl", "rl": "codolpm"}
    cc.run_name = lambda cell, seed: f"2link_muscle_mn__gru64__{cell}__s{seed}" + (SL_TAG if cell == "codolpm-sl" else "")
    cc.fig_features = lambda *a, **k: None          # its caption states the arm's push and noise sizes
    title = "point mass, project" + (f" (supervised {SL_TAG})" if SL_TAG else "")
    fd, fdose = cc.fig_distances, cc.fig_dose
    cc.fig_distances = lambda D, sets, rt, init, path, note: fd(D, sets, rt, title, path, note)
    cc.fig_dose = lambda D, groups, rl_noise, init, path, ref: fdose(D, groups, rl_noise, title, path, ref)
    FIGS.mkdir(parents=True, exist_ok=True)
    cc.main_init(TAG)


def percent():
    npz = np.load(RES / f"distances_{TAG}.npz")
    comp = json.loads((RES / f"compare_{TAG}.json").read_text())
    assert all(comp["networks"][g] == SEEDS for g in ("sl", "rl", "n0.4")), comp["networks"]
    res = {"rl_vs_sl": {}, "noise_to_rl": {"0.4": {}}, "distances_median": {}}
    lab = ["rl"] * 16 + ["sl"] * 16
    for m in cp.T2:
        M = cp.matrices(npz, m)
        full = np.block([[M[("rl", "rl")], M[("rl", "sl")]], [M[("rl", "sl")].T, M[("sl", "sl")]]])
        r = a36.score(full, lab, lab, SEEDS * 2, SEEDS * 2)
        r["nearest"] = [f"{lab[j]}_s{(SEEDS * 2)[j]}" for j in r["nearest"]]
        res["rl_vs_sl"][m] = r
        Dn = np.concatenate([M[("n0.4", "rl")], M[("n0.4", "sl")]], 1)
        r = a36.score(Dn, ["sl"] * 16, lab, SEEDS, SEEDS * 2, assigned_to="rl")
        r["nearest"] = [f"{lab[j]}_s{(SEEDS * 2)[j]}" for j in r["nearest"]]
        res["noise_to_rl"]["0.4"][m] = r
        res["distances_median"][m] = {k: v["median"] for k, v in comp["summary"][m].items()}
    (RES / f"percent_{TAG}.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def table(pm, arm):
    keys = ("RL to RL", "supervised to supervised", "RL to supervised", "noise 0.4 to RL", "noise 0.4 to supervised")
    out = {}
    for body, d in (("arm", arm), ("point mass", pm)):
        out[body] = {}
        for m in cp.T2:
            r, n4 = d["rl_vs_sl"][m], d["noise_to_rl"]["0.4"][m]
            out[body][m] = {**{k: d["distances_median"][m].get(k) for k in keys},
                            "pct_correct": r["pct"], "ci95": r["ci95_pct"], "correct": r["correct"], "n": r["n"],
                            "noise0.4_pct_to_rl": n4["pct"], "noise0.4_ci95": n4["ci95_pct"]}
    (RES / f"arm_vs_pointmass{SL_TAG}.json").write_text(json.dumps(out, indent=1, default=float))
    for m in cp.T2:
        for body in out:
            o = out[body][m]
            print(f"{m:13s} {body:10s} RL-RL {o['RL to RL']:.4g} | SL-SL {o['supervised to supervised']:.4g} | "
                  f"RL-SL {o['RL to supervised']:.4g} | correct {o['correct']}/{o['n']} = {o['pct_correct']:.1f} % "
                  f"[{o['ci95'][0]:.1f}, {o['ci95'][1]:.1f}] | n0.4->RL {o['noise0.4_pct_to_rl']:.1f} % "
                  f"[{o['noise0.4_ci95'][0]:.1f}, {o['noise0.4_ci95'][1]:.1f}] | n0.4-RL "
                  f"{o['noise 0.4 to RL']:.4g}, n0.4-SL {o['noise 0.4 to supervised']:.4g}", flush=True)
    return out


def figure(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                                "pdf.fonttype": 42})
    ms = list(cp.T2)
    x = np.arange(len(ms))
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.6), sharex=True)
    ax = axes[0]
    for k, (body, col) in enumerate((("arm", ARM_C), ("point mass", PM_C))):
        p = np.array([out[body][m]["pct_correct"] for m in ms])
        lo = np.array([out[body][m]["ci95"][0] for m in ms])
        hi = np.array([out[body][m]["ci95"][1] for m in ms])
        ax.errorbar(x + (k - 0.5) * 0.25, p, yerr=[p - lo, hi - p], fmt="o", color=col, ms=7, lw=1.5, label=body)
    ax.axhline(50, color="0.5", ls="--", lw=1)
    ax.text(len(ms) - 0.45, 51.5, "random chance", ha="right", va="bottom", fontsize=8, color="0.4")
    ax.set_ylim(0, 105)
    ax.set_ylabel("% of the 32 networks assigned to\nthe correct learner (bars: 95 % interval)")
    ax.set_title("Nearest other network (same starting weights excluded) is of the same learner", fontsize=9.5)
    ax.legend(frameon=False, loc="lower left")
    ax = axes[1]
    for k, (body, col) in enumerate((("arm", ARM_C), ("point mass", PM_C))):
        dx = (k - 0.5) * 0.25
        rr = np.array([out[body][m]["RL to RL"] / out[body][m]["RL to supervised"] for m in ms])
        ss = np.array([out[body][m]["supervised to supervised"] / out[body][m]["RL to supervised"] for m in ms])
        ax.plot(x + dx, rr, "o", color=col, ms=7, label=f"{body}: RL to RL")
        ax.plot(x + dx, ss, "s", mfc="white", mec=col, mew=1.5, ms=6.5, label=f"{body}: supervised to supervised")
    ax.axhline(1, color="0.5", ls="--", lw=1)
    ax.text(len(ms) - 0.45, 1.02, "RL to supervised (= 1)", ha="right", va="bottom", fontsize=8, color="0.4")
    ax.set_ylim(0, max(1.6, ax.get_ylim()[1]))
    ax.set_ylabel("median distance within a learner\n÷ median distance RL to supervised")
    ax.set_title("Below 1: networks of one learner are closer to each other than to the other learner", fontsize=9.5)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    ax.set_xticks(x, [LABELS[m] for m in ms], fontsize=8.5)
    for a in axes:
        a.axvline(cp.N_PERTURBED - 0.5, color="0.85", lw=0.8)
    fig.suptitle("Task 2 (random reaches): RL vs supervised networks on the arm and on the point mass"
                 + (f" (point-mass supervised set {SL_TAG})" if SL_TAG else "") + "\n"
                 "16 RL + 16 supervised networks per body, project starting weights; first four measures use pushes "
                 "or force noise", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"arm_vs_pointmass{SL_TAG}.{ext}", dpi=200, bbox_inches="tight")
    print("wrote", FIGS / f"arm_vs_pointmass{SL_TAG}.png", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-distances", action="store_true", help="reuse distances_pointmass.npz")
    ap.add_argument("--sl-tag", default="", help="run-name suffix of the supervised set, e.g. _lr3e-4")
    a = ap.parse_args()
    global TAG, SL_TAG
    SL_TAG = a.sl_tag
    TAG = "pointmass" + SL_TAG
    if not a.skip_distances:
        run_compare()
    pm = percent()
    arm = json.loads(ARM.read_text())
    FIGS.mkdir(parents=True, exist_ok=True)
    figure(table(pm, arm))


if __name__ == "__main__":
    main()
