"""Task 2, project starting weights: the two-by-two design (gradient through the arm or from sampled returns, crossed
with low noise or RL's noise; exp_36 plan step 3, hypotheses A and B of docs/rl_vs_sl_plan.md).

Cells (16 seeds each, same starting weights per seed):
  sl       codol-sl              supervised, small held command noise (paper's)      gradient through arm, low noise
  rlsched  codol-rlsched-sl      supervised under RL's measured noise schedule        gradient through arm, RL noise
  fs       codol-fs<X>           PPO with sampling SD fixed at X (pre-sigmoid)        sampled returns, low noise
  rl       codol                 PPO, learned noise                                  sampled returns, RL noise
  n0.2/0.4/0.7  codol-cn<X>-sl   supervised under constant pre-sigmoid noise (shown for reference)

Distances: report/codol_compare.py signatures and distance functions (cached signatures in results/motornet/codol/sig);
pairs between different seeds only. Existing pairs (RL, supervised, noise X) are read from distances_project.npz;
pairs involving the new cells are computed here. Percent nearest RL: report/codol_percent.py's rule (each network
of a cell is assigned to the learner of its nearest network among 16 RL + 16 plain supervised, same-seed
networks excluded; 95 % Clopper-Pearson).

Position between the two learners, per measure: pos = d_S / (d_S + d_R), with d_S, d_R the median distance of the
cell's networks to the plain supervised and to the RL networks (for the supervised cell itself d_S is its within-set
median, for RL d_R likewise). 0 = at the supervised networks, 1 = at the RL networks, 0.5 = equally far.

Writes results/motornet/codol/compare_2x2_project.json, distances_2x2_project.npz, report/exp36_figs/codol_2x2_project.{png,pdf}.
    python report/codol_2x2.py --fs 0.1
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
import codol_compare as cc  # noqa: E402
import codol_percent as cp  # noqa: E402

RES = ROOT / "results/motornet/codol"
FIGS = ROOT / "report/exp36_figs"
SEEDS = list(range(16))
LEVELS = (0.2, 0.4, 0.7)


def cross(sig_a, sig_b, m, same):
    """16 x 16 distances (NaN on the diagonal); same=True fills a symmetric within-set matrix."""
    M = np.full((16, 16), np.nan)
    for i in SEEDS:
        for j in SEEDS:
            if i == j or (same and j < i) or sig_a[i] is None or sig_b[j] is None:
                continue
            M[i, j] = cc.distance(m, sig_a[i], sig_b[j])
            if same:
                M[j, i] = M[i, j]
    return M


def vals(M, same):
    v = M[np.triu_indices(16, 1)] if same else M[np.isfinite(M)]
    return v[np.isfinite(v)]


def stats(v):
    q1, md, q3 = np.percentile(v, [25, 50, 75])
    return dict(q25=float(q1), median=float(md), q75=float(q3), n_pairs=int(v.size))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fs", default="none", help="fixed SD of the RL low-noise cell, e.g. 0.1 (cell codol-fs0.1); "
                    "none: supervised RL-noise cell only")
    ap.add_argument("--tag", default="", help="suffix of the output file names (e.g. _fs0.3)")
    ap.add_argument("--fs-seeds", default="0-15", help="seeds of the fs cell that exist (e.g. 0-3 for the pilot)")
    ap.add_argument("--replot", action="store_true", help="redraw the figure from the saved JSON only")
    a = ap.parse_args()
    if a.replot:
        out = json.loads((RES / f"compare_2x2_project{a.tag}.json").read_text())
        return figure(out, a.fs, len(out["fs_seeds"]) or 16, a.tag)
    new = {"rlsched": "codol-rlsched-sl"}
    if a.fs != "none":
        new["fs"] = f"codol-fs{a.fs}"
    lo, _, hi = a.fs_seeds.partition("-")
    fs_seeds = list(range(int(lo), int(hi or lo) + 1))
    npz = np.load(RES / "distances_project.npz")
    comp = json.loads((RES / "compare_project.json").read_text())
    sigs = {}
    for g, c in {**new, "rl": "codol", "sl": "codol-sl"}.items():
        sigs[g] = [cc.load_signatures(cc.run_name(c, s)) if (g != "fs" or s in fs_seeds) else None for s in SEEDS]
        print("signatures", g, flush=True)
    out = {"fs_seeds": fs_seeds if "fs" in new else [], "cells": {**new, "rl": "codol", "sl": "codol-sl", **{f"n{lv}": f"codol-cn{lv}-sl" for lv in LEVELS}},
           "rule_position": "pos = d_S / (d_S + d_R), medians over pairs of different seeds",
           "distances": {}, "position": {}, "percent_nearest_rl": {}}
    save = {}
    for m in cc.MEASURES:
        t0 = time.time()
        M = cp.matrices(npz, m)                      # existing: (rl,rl), (sl,sl), (rl,sl), (n*,rl), (n*,sl)
        for g in new:
            M[(g, "rl")] = cross(sigs[g], sigs["rl"], m, False)
            M[(g, "sl")] = cross(sigs[g], sigs["sl"], m, False)
            M[(g, g)] = cross(sigs[g], sigs[g], m, True)
        pairs = [(g, r) for g in new for r in ("rl", "sl", g)]
        if "fs" in new:
            M[("rlsched", "fs")] = cross(sigs["rlsched"], sigs["fs"], m, False)
            pairs.append(("rlsched", "fs"))
        for k in pairs:
            save[f"{m}|{k[0]}|{k[1]}"] = M[k]
        # check: existing medians as saved by codol_compare
        for lab, k in [("RL to RL", ("rl", "rl")), ("supervised to supervised", ("sl", "sl")),
                       ("RL to supervised", ("rl", "sl"))]:
            assert np.isclose(np.median(vals(M[k], k[0] == k[1])), comp["summary"][m][lab]["median"], rtol=1e-12)
        d = {}
        d["RL to RL"] = stats(vals(M[("rl", "rl")], True))
        d["supervised to supervised"] = stats(vals(M[("sl", "sl")], True))
        d["RL to supervised"] = stats(vals(M[("rl", "sl")], False))
        for lv in LEVELS:
            d[f"noise {lv} to RL"] = stats(vals(M[(f"n{lv}", "rl")], False))
            d[f"noise {lv} to supervised"] = stats(vals(M[(f"n{lv}", "sl")], False))
        for g in new:
            d[f"{g} to RL"] = stats(vals(M[(g, "rl")], False))
            d[f"{g} to supervised"] = stats(vals(M[(g, "sl")], False))
            d[f"{g} to {g}"] = stats(vals(M[(g, g)], True))
        if "fs" in new:
            d["rlsched to fs"] = stats(vals(M[("rlsched", "fs")], False))
        out["distances"][m] = d
        pos = {"sl": d["supervised to supervised"]["median"] / (d["supervised to supervised"]["median"]
                                                                 + d["RL to supervised"]["median"]),
               "rl": d["RL to supervised"]["median"] / (d["RL to supervised"]["median"] + d["RL to RL"]["median"])}
        for g in list(new) + [f"noise {lv}" for lv in LEVELS]:
            dS, dR = d[f"{g} to supervised"]["median"], d[f"{g} to RL"]["median"]
            pos[g] = dS / (dS + dR)
        out["position"][m] = pos
        lab = ["rl"] * 16 + ["sl"] * 16
        pct = {}
        for g in list(new) + [f"n{lv}" for lv in LEVELS]:
            Dn = np.concatenate([M[(g, "rl")], M[(g, "sl")]], 1)
            r = a36.score(Dn, ["sl"] * 16, lab, SEEDS, SEEDS * 2, assigned_to="rl")
            if g == "fs" and len(fs_seeds) < 16:   # only the seeds that exist
                keep = np.array(fs_seeds)
                r = a36.score(Dn[keep], ["sl"] * len(keep), lab, fs_seeds, SEEDS * 2, assigned_to="rl")
            pct[g] = dict(correct=r["correct"], n=r["n"], pct=r["pct"], ci95_pct=r["ci95_pct"])
        out["percent_nearest_rl"][m] = pct
        print(f"{m:13s} ({time.time() - t0:.0f} s) RL-RL {d['RL to RL']['median']:.4g} sup-sup "
              f"{d['supervised to supervised']['median']:.4g} RL-sup {d['RL to supervised']['median']:.4g} | "
              + " | ".join(f"{g}: to RL {d[f'{g} to RL']['median']:.4g}, to sup {d[f'{g} to supervised']['median']:.4g}, "
                           f"within {d[f'{g} to {g}']['median']:.4g}, nearest RL {pct[g]['correct']}/{pct[g]['n']}"
                           for g in new), flush=True)
    (RES / f"compare_2x2_project{a.tag}.json").write_text(json.dumps(out, indent=1, default=float))
    np.savez(RES / f"distances_2x2_project{a.tag}.npz", **save)
    figure(out, a.fs, len(fs_seeds), a.tag)


def figure(out, fs, n_fs=16, tag=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                                "pdf.fonttype": 42})
    # Okabe-Ito hues (colour-blind safe), each with its own marker shape
    cellsty = [("sl", "supervised, low noise", "#0072B2", "s", 0.24),
               ("rlsched", "supervised, RL's noise schedule", "#CC79A7", "D", 0.08),
               ("fs", f"RL, low fixed noise (SD {fs})" + (f", {n_fs} networks" if n_fs < 16 else ""), "#009E73", "^", -0.08),
               ("rl", "RL, learned noise", "#D55E00", "o", -0.24)]
    ms = list(cc.MEASURES)
    labels = [cp.T2[m].replace("\n", " ") for m in ms]
    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    y = np.arange(len(ms))[::-1]
    ax.axvline(0.5, color="0.8", lw=0.8, zorder=0)
    for yi, m in zip(y, ms):
        ax.axhline(yi, color="0.93", lw=0.6, zorder=0)
        for lv in LEVELS:
            ax.plot(out["position"][m][f"noise {lv}"], yi + 0.08, "|", color="0.55", ms=9, mew=1.2, zorder=1)
        for g, lab, col, mk, dy in cellsty:
            if g not in out["position"][m]:
                continue
            ax.plot(out["position"][m][g], yi + dy, mk, color=col, ms=8, mec="white", mew=0.8, zorder=3, label=lab)
    ax.plot([], [], "|", color="0.55", ms=9, mew=1.2, label="supervised, constant noise 0.2 / 0.4 / 0.7")
    h, l = ax.get_legend_handles_labels()
    keep = {}
    for hh, ll in zip(h, l):
        keep.setdefault(ll, hh)
    ax.legend(keep.values(), keep.keys(), loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=8)
    ax.set_yticks(y, labels, fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0\nat supervised", "0.25", "0.5\nequally far", "0.75", "1\nat RL"])
    ax.set_xlabel("position between the learners:  d(supervised) / (d(supervised) + d(RL))\n"
                  "(median distances of a cell's networks to the 16 plain supervised and the 16 RL networks)", fontsize=8)
    ax.set_title("Task 2, project starting weights: where each cell of gradient type × noise sits\n"
                 "between the supervised and the RL networks (16 networks per cell" + (f", {n_fs} in the RL low-noise cell" if n_fs < 16 else "") + "; pairs from the same "
                 "starting weights excluded)", fontsize=9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"codol_2x2_project{tag}.{ext}", dpi=200, bbox_inches="tight")
    print("wrote", FIGS / f"codol_2x2_project{tag}.png", flush=True)


if __name__ == "__main__":
    main()
