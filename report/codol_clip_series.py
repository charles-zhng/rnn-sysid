"""exp_42: PPO clipping series on task 2 (project starting weights, fixed pre-sigmoid action noise SD 0.2): where each
cell's networks sit between the plain supervised set (`codol-sl`) and the RL set (`codol`), and how far the policy
moves per batch during training.

Cells (16 seeds each; recipe of `codol-fs0.2`, only clip_eps differs):
  none  codol-fs0.2-noclip   clip_eps 1e9 (exp_41 rung 3b)
  1     codol-fs0.2-clip1
  0.3   codol-fs0.2-clip0.3
  0.1   codol-fs0.2          (exp_41 rung 4)
  0.03  codol-fs0.2-clip0.03 (or 0.05 if 0.03 is not trainable; --cells)

Position, bootstrap interval, nearest-RL count and features: the rules and functions of report/codol_ladder.py
(imported; that file is not changed). Checks: `none` and `0.1` reproduce exp_41 rungs 3b and 4 in ladder_project.json
(positions and nearest counts, asserted).

Policy change per batch, from <run>/metrics_history.pkl (30 log points; each is brax's mean over every minibatch step
of the ~380 batches since the previous log point; summary = mean over log points 2-30, i.e. training after the
first 5 %, where observation-normalizer updates dominate the KL; the mean including it is also saved):
  kl_mean     brax's KL between the behaviour policy of a batch and the current policy (all runs)
  approx_kl, clip_frac, ratio_out_<e>   rnn_sysid.ppo_diag (runs trained with --log-policy-change: the new cells, and
              seeds 0-1 of the two existing cells retrained under the tag _diag)
Per cell: median and quartiles over seeds of the training mean, and the median curve over training.

Writes results/motornet/codol/<out>.json, distances_<out>.npz, <fig-dir>/<out>.{png,pdf}
(defaults: clip_series_project, report/exp42_figs).
    python report/codol_clip_series.py [--cells none:1:0.3:0.1:0.03L] [--replot]
exp_44 (limits 0.1 and 0.03 trained to a plateau; the exp_42 cells listed in --old are drawn open in a one-panel
feedback-filter figure):
    python report/codol_clip_series.py --cells none:1:0.3:0.1-24e9:0.03-48e9:0.1:0.03L --old 0.1:0.03L \
        --out clip_plateau_project --fig-dir report/exp44_figs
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
import codol_ladder as cl  # noqa: E402  (also puts report/, experiments/, scripts/ on sys.path)

a36, c2, cc, cp = cl.a36, cl.c2, cl.cc, cl.cp
RES = cl.RES
FIGS = ROOT / "report/exp42_figs"
SEEDS = cl.SEEDS
SERIES = {  # key -> (cell, clip_eps, label)
    "none": ("codol-fs0.2-noclip", 1e9, "no clipping"),
    "1": ("codol-fs0.2-clip1", 1.0, "clip 1.0"),
    "0.3": ("codol-fs0.2-clip0.3", 0.3, "clip 0.3"),
    "0.1": ("codol-fs0.2", 0.1, "clip 0.1 (PPO)"),
    "0.05": ("codol-fs0.2-clip0.05", 0.05, "clip 0.05"),
    "0.03": ("codol-fs0.2-clip0.03", 0.03, "clip 0.03"),
    "0.03L": ("codol-fs0.2-clip0.03-12e9", 0.03, "clip 0.03, 12e9 steps"),
    # exp_44: trained longer (lr and entropy schedules stretched over the run)
    "0.1-12e9": ("codol-fs0.2-clip0.1-12e9", 0.1, "clip 0.1, 12e9 steps"),
    "0.1-24e9": ("codol-fs0.2-clip0.1-24e9", 0.1, "clip 0.1, 24e9 steps"),
    "0.03-24e9": ("codol-fs0.2-clip0.03-24e9", 0.03, "clip 0.03, 24e9 steps"),
    "0.03-48e9": ("codol-fs0.2-clip0.03-48e9", 0.03, "clip 0.03, 48e9 steps"),
}
LADDER_RUNG = {"none": "3b", "0.1": "4"}
DIAG_TAG = {"none": "_diag", "0.1": "_diag"}       # existing cells: policy-change metrics from seeds 0-1 retrained
PC_KEYS = ["kl_mean", "approx_kl", "clip_frac", "ratio_out_0.03", "ratio_out_0.1", "ratio_out_0.3", "ratio_out_1"]
FIG_MEASURES = ("fb_filter", "geometry", "DSA")


def policy_change(keys):
    """Per cell: training-mean of each policy-change metric per seed (summary) and the median curve."""
    out = {}
    for k in keys:
        cell = SERIES[k][0]
        runs = {f"s{s}": cc.run_name(cell, s) for s in SEEDS}
        if k in DIAG_TAG:
            runs.update({f"s{s}{DIAG_TAG[k]}": cc.run_name(cell, s) + DIAG_TAG[k] for s in (0, 1)})
        per = {}
        for lab, run in runs.items():
            p = cl.CK / run / "metrics_history.pkl"
            if not p.exists():
                continue
            hist = [r for r in pickle.loads(p.read_bytes()) if "training/kl_mean" in r]
            per[lab] = {"step": [r["step"] for r in hist],
                        **{m: [r[f"training/{m}"] for r in hist] for m in PC_KEYS if f"training/{m}" in hist[0]}}
        summ = {}
        for m in PC_KEYS:
            # primary: mean over log points 2-30 (the first log point holds the first ~380 batches, where the
            # observation normalizer still moves the policy between collection and update: an A2C run with one
            # update per batch shows KL 0.36 there and about 3e-4 afterwards)
            # the cell's own seeds when they have the metric; otherwise (logged-only metrics of the two existing
            # cells) the _diag retrains
            own = {lab: v for lab, v in per.items() if m in v and not lab.endswith("_diag")}
            use = own or {lab: v for lab, v in per.items() if m in v}
            vals = {lab: float(np.mean(v[m][1:])) for lab, v in use.items()}
            if not vals:
                continue
            x = np.array(list(vals.values()))
            x_all = np.array([np.mean(per[lab][m]) for lab in vals])
            curves = np.array([per[lab][m] for lab in vals])
            summ[m] = dict(n=len(x), runs=sorted(vals), median=float(np.median(x)),
                           q25=float(np.percentile(x, 25)), q75=float(np.percentile(x, 75)),
                           median_incl_first=float(np.median(x_all)),
                           per_run=vals, step=per[next(iter(vals))]["step"],
                           median_curve=[float(v) for v in np.median(curves, 0)])
        diag = {lab: float(np.mean(v["kl_mean"][1:])) for lab, v in per.items() if lab.endswith("_diag")}
        if diag:   # check: the retrained seeds against the cell's own seeds 0-1 on brax's KL
            summ["kl_mean_check_diag_vs_own"] = {lab: [x, summ["kl_mean"]["per_run"].get(lab[:-5])]
                                                 for lab, x in diag.items()}
        out[k] = summ
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="none:1:0.3:0.1:0.03L")
    ap.add_argument("--replot", action="store_true")
    ap.add_argument("--out", default="clip_series_project", help="name of the JSON, npz and figure files")
    ap.add_argument("--fig-dir", default=str(FIGS.relative_to(ROOT)))
    ap.add_argument("--old", default="", help="cells (of --cells) drawn open in the one-panel plateau figure; "
                                              "empty: the two-panel exp_42 figure")
    a = ap.parse_args()
    fig_path = ROOT / a.fig_dir / a.out
    if a.replot:
        return draw(json.loads((RES / f"{a.out}.json").read_text()), fig_path)
    keys = a.cells.replace(",", ":").split(":")
    old = [k for k in a.old.replace(",", ":").split(":") if k]
    assert set(old) <= set(keys), (old, keys)
    for k in keys:   # lets codol_ladder.features_and_training look the cells up
        cl.RUNGS[f"clip {k}"] = (SERIES[k][0], SERIES[k][2])
    rungs = [f"clip {k}" for k in keys]
    npz = np.load(RES / "distances_project.npz")
    ladder = json.loads((RES / "ladder_project.json").read_text())
    sigs = {g: [cc.load_signatures(cc.run_name(c, s)) for s in SEEDS]
            for g, c in {**{k: SERIES[k][0] for k in keys}, "rl": "codol", "sl": "codol-sl"}.items()}
    print("signatures loaded", flush=True)
    rng = np.random.default_rng(0)
    out = {"cells": {k: {"cell": SERIES[k][0], "clip_eps": SERIES[k][1], "label": SERIES[k][2]} for k in keys},
           "ends": {"supervised": "codol-sl", "RL": "codol"},
           "rule_position": "pos = d_S / (d_S + d_R), medians over pairs of different seeds; ci95 = bootstrap over "
                            "the cell's 16 networks (report/codol_ladder.py)",
           "rule_nearest": "nearest of 16 RL + 16 plain supervised, same seed excluded; Clopper-Pearson 95 %",
           "old": old, "distances": {}, "position": {}, "position_ci95": {}, "percent_nearest_rl": {}}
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
        assert np.isclose(pos["supervised"], ladder["position"][m]["supervised"], rtol=1e-12)
        assert np.isclose(pos["RL"], ladder["position"][m]["RL"], rtol=1e-12)
        ci, pct = {}, {}
        for k in keys:
            Mr = c2.cross(sigs[k], sigs["rl"], m, False)
            Ms = c2.cross(sigs[k], sigs["sl"], m, False)
            Mw = c2.cross(sigs[k], sigs[k], m, True)
            save[f"{m}|{k}|rl"], save[f"{m}|{k}|sl"], save[f"{m}|{k}|{k}"] = Mr, Ms, Mw
            d[f"clip {k} to RL"] = c2.stats(c2.vals(Mr, False))
            d[f"clip {k} to supervised"] = c2.stats(c2.vals(Ms, False))
            d[f"clip {k} within"] = c2.stats(c2.vals(Mw, True))
            dS, dR = d[f"clip {k} to supervised"]["median"], d[f"clip {k} to RL"]["median"]
            pos[k] = dS / (dS + dR)
            ci[k] = cl.boot_position(Ms, Mr, rng)
            sc = a36.score(np.concatenate([Mr, Ms], 1), ["x"] * 16, ["rl"] * 16 + ["sl"] * 16, SEEDS, SEEDS * 2,
                           assigned_to="rl")
            pct[k] = dict(correct=sc["correct"], n=sc["n"], pct=sc["pct"], ci95_pct=sc["ci95_pct"])
            if k in LADDER_RUNG:   # same cell as an exp_41 rung: same position and nearest count
                r = LADDER_RUNG[k]
                assert np.isclose(pos[k], ladder["position"][m][r], rtol=1e-9), (m, k, pos[k])
                assert pct[k]["correct"] == ladder["percent_nearest_rl"][m][r]["correct"], (m, k)
        out["distances"][m], out["position"][m] = d, pos
        out["position_ci95"][m], out["percent_nearest_rl"][m] = ci, pct
        print(f"{m:13s} ({time.time() - t0:.0f} s) " + " | ".join(
            f"clip {k}: pos {pos[k]:.2f} [{ci[k][0]:.2f}, {ci[k][1]:.2f}], nearest RL {pct[k]['correct']}/16"
            for k in keys), flush=True)
    feats, train = cl.features_and_training(rungs)
    rename = lambda dd: {(g[5:] if g.startswith("clip ") else g): v for g, v in dd.items()}  # noqa: E731
    out["features"] = {f: rename(v) for f, v in feats.items()}
    out["training"] = rename(train)
    for f, v in out["features"].items():
        print("feature", f, {g: round(x["median"], 4) for g, x in v.items()}, flush=True)
    for g, v in out["training"].items():
        print("training", g, v, flush=True)
    out["policy_change"] = policy_change(keys)
    # information only: the 6e9-step pilots that did not reach the reward criterion (seeds 0-1)
    out["policy_change_not_trainable_pilots"] = policy_change([k for k in ("0.03", "0.05") if k not in keys])
    for k, v in out["policy_change"].items():
        print("policy change", k, {m: (round(x["median"], 5), x["n"]) if "median" in x else x for m, x in v.items()}, flush=True)
    (RES / f"{a.out}.json").write_text(json.dumps(out, indent=1, default=float))
    np.savez(RES / f"distances_{a.out}.npz", **save)
    draw(out, fig_path)


def draw(out, path):
    return figure_plateau(out, path) if out.get("old") else figure(out, path)


def figure_plateau(out, path):
    """One panel: feedback-filter position against the clipping limit; cells in out["old"] open, the rest filled;
    bars = 95 % bootstrap interval; dashed lines = where the supervised and RL sets themselves fall."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                                "pdf.fonttype": 42})
    m = "fb_filter"
    keys, old = list(out["cells"]), set(out["old"])
    eps = {k: out["cells"][k]["clip_eps"] for k in keys}
    finite = sorted({e for e in eps.values() if e < 1e8})
    ticks = finite + [finite[-1] * 3.0]          # "no clipping" drawn one step beyond the largest limit
    x = {k: (eps[k] if eps[k] < 1e8 else ticks[-1]) * (1.18 if k in old else 1.0) for k in keys}
    pos, ci, near = out["position"][m], out["position_ci95"][m], out["percent_nearest_rl"][m]
    tr = out["training"]
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for lab, y, ls in (("RL set (codol) itself", pos["RL"], "--"),
                       ("supervised set (codol-sl) itself", pos["supervised"], ":")):
        ax.axhline(y, color="0.45", ls=ls, lw=0.9, label=lab)
    new = sorted((k for k in keys if k not in old), key=lambda k: x[k])
    ax.plot([x[k] for k in new], [pos[k] for k in new], "-", color="#CC79A7", lw=1.0, zorder=1)
    for k in keys:
        is_old = k in old
        ax.vlines(x[k], *ci[k], color="#CC79A7", lw=1.2, zorder=2)
        ax.plot(x[k], pos[k], "o", ms=6, mew=1.4, color="#CC79A7", mfc="white" if is_old else "#CC79A7", zorder=3)
        ax.annotate(f"{near[k]['correct']}\n{tr[k]['n_plateau_ckpt']}", (x[k], pos[k]), textcoords="offset points",
                    xytext=(5, -12) if is_old else (-5, 2), ha="left" if is_old else "right", fontsize=6,
                    color="0.3", linespacing=0.9)
    lab = lambda ks: "; ".join(out["cells"][k]["label"].replace("clip ", "") for k in ks)  # noqa: E731
    ax.plot([], [], "o", color="#CC79A7", ms=6, label=f"filled: {lab(new)} (6e9 steps where not stated)")
    ax.plot([], [], "o", color="#CC79A7", mfc="white", mew=1.4, ms=6,
            label=f"open, exp_42: {lab([k for k in keys if k in old])}")
    ax.set_xscale("log")
    ax.set_xticks(ticks, [f"{t:g}" for t in finite] + ["none"])
    ax.minorticks_off()
    ax.set_xlim(finite[0] / 1.6, ticks[-1] * 1.6)
    ax.set_ylim(0, 1)
    ax.set_xlabel("PPO ratio clipping limit (clip_eps)")
    ax.set_ylabel("feedback filter position\n(0 = supervised set, 1 = RL set)")
    ax.set_title("Feedback filter vs PPO clipping limit (bar: 95 % bootstrap over 16 networks;\nnumbers: networks of "
                 "16 nearest an RL network / passing the 2 % plateau rule)", fontsize=7.5)
    ax.legend(fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path.with_suffix(".png"), flush=True)


def figure(out, path=FIGS / "clip_series_project"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                                "pdf.fonttype": 42})
    keys = list(out["cells"])
    finite = sorted(out["cells"][k]["clip_eps"] for k in keys if out["cells"][k]["clip_eps"] < 1e8)
    x_none = finite[-1] * 3.0                   # "no clipping" drawn one step beyond the largest limit
    xs = {k: (out["cells"][k]["clip_eps"] if out["cells"][k]["clip_eps"] < 1e8 else x_none) for k in keys}
    order = sorted(keys, key=lambda k: xs[k])
    xv = np.array([xs[k] for k in order])
    ticklabels = [("none" if xs[k] == x_none else f"{xs[k]:g}" + ("\n(12e9 steps)" if k.endswith("L") else ""))
                  for k in order]
    cols = {"fb_filter": "#CC79A7", "geometry": "#009E73", "DSA": "#0072B2"}
    names = {"fb_filter": "feedback filter", "geometry": "activity patterns", "DSA": "DSA"}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.0, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
    for j, m in enumerate(FIG_MEASURES):
        c = cols[m]
        dx = 1.0 + 0.04 * (j - 1)                  # small horizontal offsets so the bars do not overlap
        y = [out["position"][m][k] for k in order]
        lo = [out["position_ci95"][m][k][0] for k in order]
        hi = [out["position_ci95"][m][k][1] for k in order]
        ax.plot(xv * dx, y, "-o", color=c, ms=5, lw=1.4, label=names[m])
        ax.vlines(xv * dx, lo, hi, color=c, lw=1.2)
        ax.axhline(out["position"][m]["RL"], color=c, ls="--", lw=0.8, alpha=0.8)
        ax.axhline(out["position"][m]["supervised"], color=c, ls=":", lw=0.9, alpha=0.8)
        for k, xx, yy in zip(order, xv * dx, y):
            ax.annotate(f"{out['percent_nearest_rl'][m][k]['correct']}", (xx, yy), textcoords="offset points",
                        xytext=(5, -3), fontsize=6.5, color=c)
    ax.plot([], [], "k--", lw=0.8, label="RL set (codol) itself")
    ax.plot([], [], "k:", lw=0.9, label="supervised set (codol-sl) itself")
    ax.set_xscale("log")
    ax.set_xticks(list(xv), ticklabels)
    ax.minorticks_off()
    ax.set_xlabel("PPO ratio clipping limit (clip_eps)")
    ax.set_ylabel("position between the learners\n0 = at supervised set, 1 = at RL set")
    ax.set_ylim(0, 1)
    ax.set_title("Position (bar: 95 % bootstrap over 16 networks;\nnumber: networks of 16 whose nearest is RL)",
                 fontsize=8.5)
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    pc = out["policy_change"]
    for m, c, lab in (("kl_mean", "k", "KL, behaviour vs current policy (brax, all seeds)"),
                      ("approx_kl", "#E69F00", "approx. KL from ratios (logged runs)")):
        ks = [k for k in order if m in pc.get(k, {})]
        if not ks:
            continue
        x = np.array([xs[k] for k in ks]) * (1.03 if m == "approx_kl" else 1.0)
        med = [pc[k][m]["median"] for k in ks]
        bx.plot(x, med, "-o", color=c, ms=5, lw=1.4, label=lab)
        bx.vlines(x, [pc[k][m]["q25"] for k in ks], [pc[k][m]["q75"] for k in ks], color=c, lw=1.2)
        for k, xx, yy in zip(ks, x, med):
            bx.annotate(f"n={pc[k][m]['n']}", (xx, yy), textcoords="offset points", xytext=(5, 2), fontsize=6,
                        color=c)
    bx.set_xscale("log")
    bx.set_yscale("log")
    bx.set_xticks(list(xv), ticklabels)
    bx.minorticks_off()
    bx.set_xlabel("PPO ratio clipping limit (clip_eps)")
    bx.set_ylabel("policy change per batch\n(mean over the batch's updates and over training after the first 5 %)")
    bx.set_title("Policy change per batch (median, bar: quartiles over runs)", fontsize=8.5)
    bx.legend(fontsize=7, frameon=False, loc="upper left")
    fig.suptitle("Task 2, PPO at fixed action noise SD 0.2: only the ratio clipping limit differs", fontsize=9.5)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    print("wrote", path.with_suffix(".png"), flush=True)


if __name__ == "__main__":
    main()
