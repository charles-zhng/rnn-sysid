"""exp_45: unclipped PPO with small policy steps (learning rate divided by k) against the clipping series of exp_42, on
task 2 (project starting weights, fixed pre-sigmoid action noise SD 0.2).

Groups (16 seeds each):
  clipped    codol-fs0.2-clip1, -clip0.3, codol-fs0.2 (limit 0.1), codol-fs0.2-clip0.03-12e9, and the exp_44 cells
             trained to a plateau, codol-fs0.2-clip0.1-12e9 and codol-fs0.2-clip0.03-24e9
  unclipped  codol-fs0.2-noclip (standard lr), codol-fs0.2-noclip-lr<k> (lr schedule / k; new), codol-fs0.2-a2c
             (one gradient step per batch), codol-fs0.2-e1noclip (one epoch per batch)

Position, bootstrap interval, nearest-RL count, features and training table: the functions of report/codol_ladder.py;
policy change per batch: report/codol_clip_series.policy_change (both imported, neither changed). Groups are
registered in the imported modules' tables at run time. Checks: every group that is already in
clip_plateau_project.json or ladder_project.json reproduces its position and nearest count there (asserted).

Writes results/motornet/codol/small_step_project.json, distances_small_step_project.npz,
report/exp45_figs/small_step_project.{png,pdf}.
    python report/codol_small_step.py --lr 10:30 [--replot]
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "report"))
import codol_clip_series as ccs  # noqa: E402
import codol_ladder as cl  # noqa: E402

a36, c2, cc, cp = cl.a36, cl.c2, cl.cc, cl.cp
RES = cl.RES
FIGS = ROOT / "report/exp45_figs"
SEEDS = cl.SEEDS
FIXED = {  # key -> (cell, clipped, label, key in clip_plateau_project.json (exp_44), rung in ladder_project.json)
    "clip1": ("codol-fs0.2-clip1", True, "limit 1.0", "1", None),
    "clip0.3": ("codol-fs0.2-clip0.3", True, "limit 0.3", "0.3", None),
    "clip0.1": ("codol-fs0.2", True, "limit 0.1 (standard PPO)", "0.1", "4"),
    "clip0.03L": ("codol-fs0.2-clip0.03-12e9", True, "limit 0.03 (12e9 steps)", "0.03L", None),
    "clip0.1-12e9": ("codol-fs0.2-clip0.1-12e9", True, "limit 0.1 (12e9 steps)", "0.1-12e9", None),
    "clip0.03-24e9": ("codol-fs0.2-clip0.03-24e9", True, "limit 0.03 (24e9 steps)", "0.03-24e9", None),
    "noclip": ("codol-fs0.2-noclip", False, "no clipping", "none", "3b"),
    "e1noclip": ("codol-fs0.2-e1noclip", False, "no clipping, 1 epoch per batch", None, "3a"),
    "a2c": ("codol-fs0.2-a2c", False, "no clipping, 1 gradient step per batch", None, "3"),
}

# figure label layout: key -> (dx, dy points, ha, va); and shorter two-line labels where points crowd
LABEL_POS = {"clip0.1": (-7, 7, "right", "bottom"), "clip0.1-12e9": (7, 3, "left", "bottom"),
             "clip0.03-24e9": (-9, 0, "right", "center"), "clip0.03L": (-9, 0, "right", "center"),
             "noclip": (6, 6, "left", "bottom"), "e1noclip": (0, -10, "center", "top"),
             "a2c": (-30, -26, "left", "top"), "lr60-24e9": (0, 10, "center", "bottom"),
             "lr45-24e9": (0, -10, "center", "top")}
FIG_LABEL = {"clip0.1": "limit 0.1 (standard PPO)", "a2c": "no clipping,\n1 gradient step per batch",
             "lr60-24e9": "no clipping, learning rate / 60\n(24e9 steps)",
             "lr45-24e9": "no clipping, learning rate / 45\n(24e9 steps)"}


def groups_for(lrs):
    g = dict(FIXED)
    for tok in lrs:   # "30" -> 6e9-step cell; "30-12e9" -> the cell trained for 12e9 steps (schedules stretched)
        k, _, steps = tok.partition("-")
        g[f"lr{tok}"] = (f"codol-fs0.2-noclip-lr{tok}", False,
                         f"no clipping, learning rate / {k}" + (f" ({steps} steps)" if steps else ""), None, None)
    return g


def kl_over_training(pc):
    """Per run: 10th, 50th, 90th percentile and max of brax's kl_mean over log points 2-30; and the median over runs
    of each (the spread of the policy change during training, next to the across-run quartiles of its mean)."""
    curves = {}
    for k, v in pc.items():
        per = {}
        for run in v["kl_mean"]["runs"]:
            x = np.asarray(v["kl_mean"]["curves"][run][1:])
            per[run] = dict(p10=float(np.percentile(x, 10)), p50=float(np.median(x)), p90=float(np.percentile(x, 90)),
                            max=float(x.max()))
        curves[k] = dict(per_run=per, **{f"median_{q}": float(np.median([r[q] for r in per.values()]))
                                         for q in ("p10", "p50", "p90", "max")})
    return curves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", default="10:30", help="learning-rate divisors of the new cells, ':'-separated")
    ap.add_argument("--replot", action="store_true")
    a = ap.parse_args()
    if a.replot:
        return figure(json.loads((RES / "small_step_project.json").read_text()))
    G = groups_for([t for t in a.lr.replace(",", ":").split(":") if t])
    keys = list(G)
    for k, (cell, _, lab, _, _) in G.items():   # register in the imported modules' tables
        cl.RUNGS[k] = (cell, lab)
        ccs.SERIES.setdefault(k, (cell, None, lab))
    ccs.DIAG_TAG.update({"noclip": "_diag", "clip0.1": "_diag"})
    npz = np.load(RES / "distances_project.npz")
    clip = json.loads((RES / "clip_plateau_project.json").read_text())   # exp_42 cells + exp_44 plateau cells
    ladder = json.loads((RES / "ladder_project.json").read_text())
    sigs = {g: [cc.load_signatures(cc.run_name(c, s)) for s in SEEDS]
            for g, c in {**{k: G[k][0] for k in keys}, "rl": "codol", "sl": "codol-sl"}.items()}
    print("signatures loaded", flush=True)
    rng = np.random.default_rng(0)
    out = {"groups": {k: {"cell": G[k][0], "clipped": G[k][1], "label": G[k][2]} for k in keys},
           "ends": {"supervised": "codol-sl", "RL": "codol"},
           "rule_position": clip["rule_position"], "rule_nearest": clip["rule_nearest"],
           "position": {}, "position_ci95": {}, "percent_nearest_rl": {}}
    save = {}
    for m in cc.MEASURES:
        t0 = time.time()
        pos = {"supervised": clip["position"][m]["supervised"], "RL": clip["position"][m]["RL"]}
        ci, pct = {}, {}
        for k in keys:
            Mr = c2.cross(sigs[k], sigs["rl"], m, False)
            Ms = c2.cross(sigs[k], sigs["sl"], m, False)
            save[f"{m}|{k}|rl"], save[f"{m}|{k}|sl"] = Mr, Ms
            dS, dR = c2.stats(c2.vals(Ms, False))["median"], c2.stats(c2.vals(Mr, False))["median"]
            pos[k] = dS / (dS + dR)
            ci[k] = cl.boot_position(Ms, Mr, rng)
            sc = a36.score(np.concatenate([Mr, Ms], 1), ["x"] * 16, ["rl"] * 16 + ["sl"] * 16, SEEDS, SEEDS * 2,
                           assigned_to="rl")
            pct[k] = dict(correct=sc["correct"], n=sc["n"], pct=sc["pct"], ci95_pct=sc["ci95_pct"])
            ck, rung = G[k][3], G[k][4]
            if ck is not None:     # same cell as in exp_42 / exp_44: same position and nearest count
                assert np.isclose(pos[k], clip["position"][m][ck], rtol=1e-9), (m, k)
                assert pct[k]["correct"] == clip["percent_nearest_rl"][m][ck]["correct"], (m, k)
            if rung is not None and rung in ladder["position"][m]:
                assert np.isclose(pos[k], ladder["position"][m][rung], rtol=1e-9), (m, k)
                assert pct[k]["correct"] == ladder["percent_nearest_rl"][m][rung]["correct"], (m, k)
        out["position"][m], out["position_ci95"][m], out["percent_nearest_rl"][m] = pos, ci, pct
        print(f"{m:13s} ({time.time() - t0:.0f} s) " + " | ".join(
            f"{k}: {pos[k]:.2f} [{ci[k][0]:.2f}, {ci[k][1]:.2f}] {pct[k]['correct']}/16" for k in keys), flush=True)
    feats, train = cl.features_and_training(keys)
    out["features"], out["training"] = feats, train
    for f, v in feats.items():
        print("feature", f, {g: round(x["median"], 4) for g, x in v.items()}, flush=True)
    for g, v in train.items():
        print("training", g, v, flush=True)
    out["policy_change"] = ccs.policy_change(keys)
    for k in keys:   # full per-run curves of kl_mean (policy_change keeps only the median curve)
        pcm = out["policy_change"][k]["kl_mean"]
        pcm["curves"] = {}
        for run in pcm["runs"]:
            name = cc.run_name(G[k][0], int(run[1:].split("_")[0])) + ("_diag" if run.endswith("_diag") else "")
            hist = [r for r in pickle.loads((cl.CK / name / "metrics_history.pkl").read_bytes())
                    if "training/kl_mean" in r]
            pcm["curves"][run] = [float(r["training/kl_mean"]) for r in hist]
            assert np.isclose(np.mean(pcm["curves"][run][1:]), pcm["per_run"][run], rtol=1e-6), (k, run)
    out["kl_over_training"] = kl_over_training(out["policy_change"])
    for k, v in out["policy_change"].items():
        print("policy change", k, {m: (round(x["median"], 5), x["n"]) for m, x in v.items() if "median" in x},
              flush=True)
    (RES / "small_step_project.json").write_text(json.dumps(out, indent=1, default=float))
    np.savez(RES / "distances_small_step_project.npz", **save)
    figure(out)


def figure(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                                "pdf.fonttype": 42})
    m = "fb_filter"
    col = {True: "#D55E00", False: "#0072B2"}
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for yv, ls, lab in ((out["position"][m]["RL"], "--", "RL set (codol) itself"),
                        (out["position"][m]["supervised"], ":", "supervised set (codol-sl) itself")):
        ax.axhline(yv, color="0.4", ls=ls, lw=0.9)
        ax.text(1.02, yv, lab, transform=ax.get_yaxis_transform(), fontsize=7, va="center", color="0.3")
    for k, g in out["groups"].items():
        kl = out["policy_change"][k]["kl_mean"]
        x, y = kl["median"], out["position"][m][k]
        lo, hi = out["position_ci95"][m][k]
        c = col[g["clipped"]]
        ax.plot([x, x], [lo, hi], color=c, lw=1.3)
        ot = out["kl_over_training"][k]
        ax.plot([ot["median_p10"], ot["median_p90"]], [y, y], color=c, lw=0.9, alpha=0.45)
        ax.plot([kl["q25"], kl["q75"]], [y, y], color=c, lw=2.2, alpha=0.8)
        ax.plot(x, y, "o", color=c, ms=6, mec="white", mew=0.6)
        dx, dy, ha, va = LABEL_POS.get(k, (6, 4, "left", "bottom"))
        ax.annotate(FIG_LABEL.get(k, g["label"]), (x, y), textcoords="offset points", xytext=(dx, dy), ha=ha, va=va,
                    fontsize=7, color=c, linespacing=1.0, bbox=dict(fc="white", ec="none", pad=0.3, alpha=0.85))
    ax.plot([], [], "o", color=col[True], label="ratio clipping")
    ax.plot([], [], "o", color=col[False], label="no ratio clipping")
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.set_xlabel("policy change per batch (KL, behaviour vs current policy; mean over training after the first 5 %)\n"
                  "dot: median over runs; thick bar: quartiles over runs;\nthin bar: 10th-90th percentile over training "
                  "(median over runs)", fontsize=8)
    ax.set_ylabel("feedback filter position\n0 = at supervised set, 1 = at RL set")
    ax.set_title("Task 2, PPO at action noise SD 0.2, 16 networks per point\n"
                 "(vertical bar: 95 % bootstrap over the 16 networks)", fontsize=8.5)
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"small_step_project.{ext}", dpi=200, bbox_inches="tight")
    print("wrote", FIGS / "small_step_project.png", flush=True)


if __name__ == "__main__":
    main()
