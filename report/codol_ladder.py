"""exp_41: learner ladder on task 2 (project starting weights, fixed pre-sigmoid action noise SD 0.2): where each rung's
networks sit between the plain supervised set (`codol-sl`) and the standard RL set (`codol`).

Rungs (16 seeds each, same starting weights per seed; a rung is listed only if its 16 runs are measured):
  0    codol-cn0.2-sl       exact gradient of the supervised loss through the arm, noise SD 0.2
  1    codol-cn0.2-disc-sl  exact gradient through the arm of the discounted return (gamma 0.99)
  2    codol-fs0.2-pg       policy gradient from sampled returns-to-go, no critic, one step per batch
  3    codol-fs0.2-a2c      + learned critic and GAE (brax PPO with one epoch and one minibatch; ratio 1)
  3a   codol-fs0.2-e1noclip PPO settings (lr 3e-4) with 1 epoch x 16 minibatches and no clipping
  3b   codol-fs0.2-noclip   PPO settings with 4 epochs x 16 minibatches and no clipping
  4    codol-fs0.2          PPO

Measures and distances: report/codol_compare.py (signatures cached in results/motornet/codol/sig), pairs between
different seeds only. Endpoint pairs (RL-RL, supervised-supervised, RL-supervised) are read from distances_project.npz.
  position   pos = d_S / (d_S + d_R), d_S, d_R = median distance of the rung's networks to the 16 plain supervised and
             the 16 RL networks (report/codol_2x2.py's rule); 0 = at the supervised networks, 1 = at the RL networks.
             95 % interval: bootstrap over the rung's 16 networks (rows resampled, 2000 draws; the reference sets are
             held fixed, so the interval shows the spread over the rung's networks only)
  nearest    percent of the rung's 16 networks whose nearest network among 16 RL + 16 plain supervised is RL (same
             starting weights excluded; Clopper-Pearson 95 %), report/codol_percent.py's rule
Checks: rung 0 and rung 4 reproduce the positions and nearest counts saved in compare_2x2_project.json (asserted).

Writes results/motornet/codol/ladder_project.json, distances_ladder_project.npz, report/exp41_figs/ladder_project.{png,pdf}.
    python report/codol_ladder.py [--rungs 0,1,2,3,4] [--replot]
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
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_exp36 as a36  # noqa: E402
import codol_2x2 as c2  # noqa: E402
import codol_compare as cc  # noqa: E402
import codol_percent as cp  # noqa: E402

RES = ROOT / "results/motornet/codol"
FIGS = ROOT / "report/exp41_figs"
SEEDS = list(range(16))
RUNGS = {
    "0": ("codol-cn0.2-sl", "0  supervised loss, gradient through the arm"),
    "1": ("codol-cn0.2-disc-sl", "1  discounted return, gradient through the arm"),
    "2": ("codol-fs0.2-pg", "2  policy gradient from sampled returns, no critic"),
    "3": ("codol-fs0.2-a2c", "3  + learned critic (GAE), one step per batch"),
    "3a": ("codol-fs0.2-e1noclip", "3a PPO settings, 1 epoch x 16 minibatches, no clipping (lr 3e-4)"),
    "3b": ("codol-fs0.2-noclip", "3b PPO settings, 4 epochs x 16 minibatches, no clipping"),
    "4": ("codol-fs0.2", "4  PPO (4 epochs x 16 minibatches, clipped)"),
}
N_BOOT = 2000


def boot_position(Ms, Mr, rng):
    """95 % interval of median(Ms) / (median(Ms) + median(Mr)) with the rung's networks (rows) resampled."""
    out = []
    for _ in range(N_BOOT):
        rows = rng.integers(0, 16, 16)
        s, r = Ms[rows].ravel(), Mr[rows].ravel()
        s, r = np.median(s[np.isfinite(s)]), np.median(r[np.isfinite(r)])
        out.append(s / (s + r))
    return [float(x) for x in np.percentile(out, [2.5, 97.5])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rungs", default="0,1,2,3,4")
    ap.add_argument("--replot", action="store_true")
    a = ap.parse_args()
    if a.replot:
        return figure(json.loads((RES / "ladder_project.json").read_text()))
    rungs = a.rungs.replace(":", ",").split(",")   # ":" also separates (sbatch --export splits on commas)
    npz = np.load(RES / "distances_project.npz")
    comp = json.loads((RES / "compare_project.json").read_text())
    ref2 = json.loads((RES / "compare_2x2_project.json").read_text())
    sigs = {g: [cc.load_signatures(cc.run_name(c, s)) for s in SEEDS]
            for g, c in {**{r: RUNGS[r][0] for r in rungs}, "rl": "codol", "sl": "codol-sl"}.items()}
    print("signatures loaded", flush=True)
    rng = np.random.default_rng(0)
    out = {"rungs": {r: {"cell": RUNGS[r][0], "label": RUNGS[r][1]} for r in rungs},
           "ends": {"supervised": "codol-sl", "RL": "codol"},
           "rule_position": "pos = d_S / (d_S + d_R), medians over pairs of different seeds; ci95 = bootstrap over "
                            "the rung's 16 networks",
           "rule_nearest": "nearest of 16 RL + 16 plain supervised, same seed excluded; Clopper-Pearson 95 %",
           "distances": {}, "position": {}, "position_ci95": {}, "percent_nearest_rl": {}}
    save = {}
    for m in cc.MEASURES:
        t0 = time.time()
        M = cp.matrices(npz, m)
        d = {"RL to RL": c2.stats(c2.vals(M[("rl", "rl")], True)),
             "supervised to supervised": c2.stats(c2.vals(M[("sl", "sl")], True)),
             "RL to supervised": c2.stats(c2.vals(M[("rl", "sl")], False))}
        for lab, k in (("RL to RL", "RL to RL"), ("supervised to supervised", "supervised to supervised"),
                       ("RL to supervised", "RL to supervised")):
            assert np.isclose(d[k]["median"], comp["summary"][m][lab]["median"], rtol=1e-12)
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
            ci[r] = boot_position(Ms, Mr, rng)
            sc = a36.score(np.concatenate([Mr, Ms], 1), ["x"] * 16, ["rl"] * 16 + ["sl"] * 16, SEEDS, SEEDS * 2,
                           assigned_to="rl")
            pct[r] = dict(correct=sc["correct"], n=sc["n"], pct=sc["pct"], ci95_pct=sc["ci95_pct"])
        # checks against the two-by-two results: rung 0 = noise 0.2 supervised cell, rung 4 = RL fixed SD 0.2
        if "0" in rungs:
            assert np.isclose(pos["0"], ref2["position"][m]["noise 0.2"], rtol=1e-9), (m, pos["0"])
            assert pct["0"]["correct"] == ref2["percent_nearest_rl"][m]["n0.2"]["correct"]
        if "4" in rungs:
            assert np.isclose(pos["4"], ref2["position"][m]["fs"], rtol=1e-9), (m, pos["4"])
            assert pct["4"]["correct"] == ref2["percent_nearest_rl"][m]["fs"]["correct"]
        out["distances"][m], out["position"][m] = d, pos
        out["position_ci95"][m], out["percent_nearest_rl"][m] = ci, pct
        print(f"{m:13s} ({time.time() - t0:.0f} s) " + " | ".join(
            f"rung {r}: pos {pos[r]:.2f} [{ci[r][0]:.2f}, {ci[r][1]:.2f}], nearest RL {pct[r]['correct']}/16"
            for r in rungs), flush=True)
    out["features"], out["training"] = features_and_training(rungs)
    for k, v in out["features"].items():
        print("feature", k, {g: round(x["median"], 4) for g, x in v.items()}, flush=True)
    for g, v in out["training"].items():
        print("training", g, v, flush=True)
    (RES / "ladder_project.json").write_text(json.dumps(out, indent=1, default=float))
    np.savez(RES / "distances_ladder_project.npz", **save)
    figure(out)


FEATURES = {"cocontraction_pre_go": "co-contraction before the go cue (sum over pairs of min(flexor, extensor))",
            "hold_n_slow": "slow modes at the target hold (eigenvalues of dF/dh with modulus > 0.9)",
            "hold_B_norm": "sensory input gain at the target hold (norm of dF/ds, inputs at typical size)",
            "pr_move": "participation ratio of h during the reach (go to 400 ms after)"}
CK = ROOT / "checkpoints/motornet/2link_muscle_mn/codol_reach"


def features_and_training(rungs):
    """Medians over 16 networks of the solution features (scripts/codol_measure.py per-run JSON), for every rung and
    the two end sets; and per rung the test reward and plateau status from <run>/codol_eval.json."""
    groups = {**{r: RUNGS[r][0] for r in rungs}, "supervised (codol-sl)": "codol-sl", "RL (codol)": "codol"}
    feats = {}
    for k in FEATURES:
        feats[k] = {}
        for g, cell in groups.items():
            v = np.array([json.loads((RES / f"{cc.run_name(cell, s)}.json").read_text()).get(k, np.nan) for s in SEEDS],
                         float)
            feats[k][g] = dict(median=float(np.nanmedian(v)), q25=float(np.nanpercentile(v, 25)),
                               q75=float(np.nanpercentile(v, 75)), n=int(np.isfinite(v).sum()))
    train = {}
    for g, cell in groups.items():
        ev = [json.loads((CK / cc.run_name(cell, s) / "codol_eval.json").read_text()) for s in SEEDS]
        rw = np.array([e["episode_reward"] for e in ev])
        ck = np.array([e.get("plateau_ckpt_pct", np.nan) for e in ev])
        cv = np.array([e["plateau_pct"] for e in ev])
        en = np.array([e["ended"] for e in ev])
        train[g] = dict(cell=cell, reward_mean=float(rw.mean()), reward_min=float(rw.min()), reward_max=float(rw.max()),
                        ended_min=float(en.min()), n_all_ended=int((en >= 0.95).sum()),
                        n_plateau_ckpt=int((np.abs(ck) <= 2).sum()), plateau_ckpt_pct_range=[float(ck.min()), float(ck.max())],
                        n_plateau_curve=int((np.abs(cv) <= 2).sum()))
    return feats, train


def figure(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                                "pdf.fonttype": 42})
    rungs = list(out["rungs"])
    ms = list(cc.MEASURES)
    cmap = plt.get_cmap("viridis")
    cols = {r: cmap(0.05 + 0.85 * i / max(len(RUNGS) - 1, 1)) for i, r in enumerate(RUNGS)}
    marks = {"0": "s", "1": "D", "2": "v", "3": "^", "3a": "<", "3b": ">", "4": "o"}
    fig, ax = plt.subplots(figsize=(9.0, 7.0))
    y = np.arange(len(ms))[::-1]
    ax.axvline(0.5, color="0.8", lw=0.8, zorder=0)
    span = 0.6
    for yi, m in zip(y, ms):
        ax.axhline(yi - 0.45, color="0.93", lw=0.6, zorder=0)
        ax.plot(out["position"][m]["supervised"], yi, "|", color="#0072B2", ms=14, mew=2, zorder=2)
        ax.plot(out["position"][m]["RL"], yi, "|", color="#D55E00", ms=14, mew=2, zorder=2)
        for i, r in enumerate(rungs):
            dy = span / 2 - span * i / max(len(rungs) - 1, 1)
            lo, hi = out["position_ci95"][m][r]
            ax.plot([lo, hi], [yi + dy] * 2, color=cols[r], lw=1.2, zorder=2)
            ax.plot(out["position"][m][r], yi + dy, marks[r], color=cols[r], ms=7, mec="white", mew=0.6, zorder=3,
                    label=out["rungs"][r]["label"] + f"  ({out['rungs'][r]['cell']})")
    ax.plot([], [], "|", color="#0072B2", ms=10, mew=2, label="plain supervised set (codol-sl) itself")
    ax.plot([], [], "|", color="#D55E00", ms=10, mew=2, label="RL set (codol) itself")
    h, l = ax.get_legend_handles_labels()
    keep = {}
    for hh, ll in zip(h, l):
        keep.setdefault(ll, hh)
    ax.legend(keep.values(), keep.keys(), loc="upper center", bbox_to_anchor=(0.45, -0.13), frameon=False,
              fontsize=8, ncol=1)
    ax.set_yticks(y, [cp.T2[m].replace("\n", " ") for m in ms], fontsize=8)
    ax.set_ylim(-0.6, len(ms) - 0.4)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0\nat supervised", "0.25", "0.5\nequally far", "0.75", "1\nat RL"])
    ax.set_xlabel("position between the learners: d(supervised) / (d(supervised) + d(RL))\n"
                  "bar = 95 % bootstrap over the rung's 16 networks", fontsize=8)
    ax.set_title("Task 2, action noise SD 0.2: learners from supervised (top marker) to PPO (bottom marker)\n"
                 "16 networks per rung, project starting weights; pairs from the same starting weights excluded",
                 fontsize=9)
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"ladder_project.{ext}", dpi=200, bbox_inches="tight")
    print("wrote", FIGS / "ladder_project.png", flush=True)


if __name__ == "__main__":
    main()
