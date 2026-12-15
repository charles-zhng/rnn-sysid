"""exp_43: the exp_41 learner ladder with the two new rungs that separate the sampled gradient from the critic, on
task 2 (project starting weights, fixed pre-sigmoid action noise SD 0.2). Same rule as report/codol_ladder.py
(imported): position pos = d_S / (d_S + d_R) between the plain supervised set (`codol-sl`, 0) and the RL set (`codol`,
1), 95 % bootstrap over the rung's 16 networks, and nearest-RL count among 16 RL + 16 supervised networks; features
and training summary from codol_ladder.features_and_training.

New rungs (listed only if their 16 runs are measured):
  2L   codol-fs0.2-pglin     policy gradient from sampled returns-to-go, no learned critic; baseline = cross-fitted
                             linear regression of the return-to-go on state features, refit on every batch
  3L   codol-fs0.2-a2c-lam1  rung 3 with GAE lambda = 1 (critic as baseline within a 64-step window; still
                             bootstraps from the critic's value at the window boundary)
Checks: rungs 0, 3, 4 reproduce ladder_project.json (exp_41) positions and nearest counts (asserted).

Writes results/motornet/codol/ladder_nocritic_project.json, distances_ladder_nocritic_project.npz,
report/exp43_figs/ladder_nocritic_project.{png,pdf}.
    python report/codol_ladder_nocritic.py [--rungs 0:1:2L:3L:3:4] [--replot]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "report"))
import codol_ladder as cl  # noqa: E402  (puts report/, experiments/, scripts/ on the path)
from codol_ladder import a36, c2, cc, cp  # noqa: E402

cl.RUNGS.update({
    "2L": ("codol-fs0.2-pglin", "2L policy gradient, no learned critic (fitted linear baseline)"),
    "3L": ("codol-fs0.2-a2c-lam1", "3L + learned critic as baseline only (GAE lambda 1)"),
})
OUT = cl.RES / "ladder_nocritic_project.json"
FIGS = ROOT / "report/exp43_figs"
FIG_MEASURES = ("geometry", "DSA", "fb_filter")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rungs", default="0:1:2L:3L:3:4")
    ap.add_argument("--replot", action="store_true")
    a = ap.parse_args()
    if a.replot:
        return figure(json.loads(OUT.read_text()))
    rungs = a.rungs.replace(":", ",").split(",")
    npz = np.load(cl.RES / "distances_project.npz")
    ref41 = json.loads((cl.RES / "ladder_project.json").read_text())
    sigs = {g: [cc.load_signatures(cc.run_name(c, s)) for s in cl.SEEDS]
            for g, c in {**{r: cl.RUNGS[r][0] for r in rungs}, "rl": "codol", "sl": "codol-sl"}.items()}
    print("signatures loaded", flush=True)
    rng = np.random.default_rng(0)
    out = {"rungs": {r: {"cell": cl.RUNGS[r][0], "label": cl.RUNGS[r][1]} for r in rungs},
           "ends": {"supervised": "codol-sl", "RL": "codol"},
           "rule_position": "pos = d_S / (d_S + d_R), medians over pairs of different seeds; ci95 = bootstrap over "
                            "the rung's 16 networks (report/codol_ladder.py)",
           "rule_nearest": "nearest of 16 RL + 16 plain supervised, same seed excluded; Clopper-Pearson 95 %",
           "distances": {}, "position": {}, "position_ci95": {}, "percent_nearest_rl": {}}
    save = {}
    for m in cc.MEASURES:
        t0 = time.time()
        M = cp.matrices(npz, m)
        d = {"RL to RL": c2.stats(c2.vals(M[("rl", "rl")], True)),
             "supervised to supervised": c2.stats(c2.vals(M[("sl", "sl")], True)),
             "RL to supervised": c2.stats(c2.vals(M[("rl", "sl")], False))}
        pos = {"supervised": d["supervised to supervised"]["median"] / (d["supervised to supervised"]["median"]
                                                                       + d["RL to supervised"]["median"]),
               "RL": d["RL to supervised"]["median"] / (d["RL to supervised"]["median"] + d["RL to RL"]["median"])}
        ci, pct = {}, {}
        for r in rungs:
            Mr = c2.cross(sigs[r], sigs["rl"], m, False)
            Ms = c2.cross(sigs[r], sigs["sl"], m, False)
            Mw = c2.cross(sigs[r], sigs[r], m, True)
            save[f"{m}|{r}|rl"], save[f"{m}|{r}|sl"], save[f"{m}|{r}|{r}"] = Mr, Ms, Mw
            d[f"rung {r} to RL"] = c2.stats(c2.vals(Mr, False))
            d[f"rung {r} to supervised"] = c2.stats(c2.vals(Ms, False))
            d[f"rung {r} within"] = c2.stats(c2.vals(Mw, True))
            dS, dR = d[f"rung {r} to supervised"]["median"], d[f"rung {r} to RL"]["median"]
            pos[r] = dS / (dS + dR)
            ci[r] = cl.boot_position(Ms, Mr, rng)
            sc = a36.score(np.concatenate([Mr, Ms], 1), ["x"] * 16, ["rl"] * 16 + ["sl"] * 16, cl.SEEDS,
                           cl.SEEDS * 2, assigned_to="rl")
            pct[r] = dict(correct=sc["correct"], n=sc["n"], pct=sc["pct"], ci95_pct=sc["ci95_pct"])
            if r in ref41["position"][m]:           # existing rungs: same numbers as exp_41
                assert np.isclose(pos[r], ref41["position"][m][r], rtol=1e-9), (m, r, pos[r])
                assert pct[r]["correct"] == ref41["percent_nearest_rl"][m][r]["correct"], (m, r)
        out["distances"][m], out["position"][m] = d, pos
        out["position_ci95"][m], out["percent_nearest_rl"][m] = ci, pct
        print(f"{m:13s} ({time.time() - t0:.0f} s) " + " | ".join(
            f"rung {r}: pos {pos[r]:.2f} [{ci[r][0]:.2f}, {ci[r][1]:.2f}], nearest RL {pct[r]['correct']}/16"
            for r in rungs), flush=True)
    out["features"], out["training"] = cl.features_and_training(rungs)
    for k, v in out["features"].items():
        print("feature", k, {g: round(x["median"], 4) for g, x in v.items()}, flush=True)
    for g, v in out["training"].items():
        print("training", g, v, flush=True)
    OUT.write_text(json.dumps(out, indent=1, default=float))
    np.savez(cl.RES / "distances_ladder_nocritic_project.npz", **save)
    figure(out)


def figure(out):
    """One panel per measure that matters here (activity patterns, DSA, feedback filter): rungs top to bottom,
    position with the 95 % bootstrap bar, the two end sets as vertical lines; nearest-RL count as text."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                                "pdf.fonttype": 42})
    rungs = list(out["rungs"])
    new = {"2L", "3L"}
    fig, axes = plt.subplots(1, len(FIG_MEASURES), figsize=(11.0, 0.45 * len(rungs) + 1.8), sharey=True)
    y = np.arange(len(rungs))[::-1]
    for ax, m in zip(axes, FIG_MEASURES):
        ax.axvline(out["position"][m]["supervised"], color="#0072B2", lw=1.5, zorder=1)
        ax.axvline(out["position"][m]["RL"], color="#D55E00", lw=1.5, zorder=1)
        ax.axvline(0.5, color="0.85", lw=0.8, zorder=0)
        for yi, r in zip(y, rungs):
            c = "#009E73" if r in new else "0.25"
            lo, hi = out["position_ci95"][m][r]
            ax.plot([lo, hi], [yi, yi], color=c, lw=1.4, zorder=2)
            ax.plot(out["position"][m][r], yi, "o", color=c, ms=6, mec="white", mew=0.6, zorder=3)
            ax.text(1.02, yi, f"{out['percent_nearest_rl'][m][r]['correct']}/16", va="center", fontsize=7.5,
                    color=c, transform=ax.get_yaxis_transform())
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1], ["0\nsupervised", "0.5", "1\nRL"])
        ax.set_title(cp.T2[m].replace("\n", " "), fontsize=9)
    axes[0].set_yticks(y, [f"{out['rungs'][r]['label']}\n({out['rungs'][r]['cell']})" for r in rungs], fontsize=7.5)
    axes[0].set_ylim(-0.6, len(rungs) - 0.4)
    axes[1].set_xlabel("position between the learners, d(sup) / (d(sup) + d(RL)); bar = 95 % bootstrap over the "
                       "rung's 16 networks;\nvertical lines: supervised set (blue) and RL set (orange) themselves; "
                       "right of each panel: networks whose nearest neighbour is RL", fontsize=8)
    fig.suptitle("Task 2, action noise SD 0.2: does the change need a learned critic? (new rungs in green)",
                 fontsize=9.5)
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"ladder_nocritic_project.{ext}", dpi=200, bbox_inches="tight")
    print("wrote", FIGS / "ladder_nocritic_project.png", flush=True)


if __name__ == "__main__":
    main()
