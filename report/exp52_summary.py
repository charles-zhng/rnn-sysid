"""exp_52 summary: the two regularized groups (Sussillo et al. 2015 regularizers on both learners; 4 seeds each) between
the supervised set `codol-sl` (0) and the RL set `codol` (1), their features and training checks, and whether the two
regularized groups still separate from each other.

Distances: report/codol_compare.py signatures and distances (cc.distance), pairs between different seeds only.
  position (raw)     set level: median d(group, codol-sl) / (that + median d(group, codol)), medians over all pairs of
                     different seeds against the 16 networks of each reference set (codol_ladder.py's rule); per
                     network: pos_i = median_j d(i, sup_j) / (median_j d(i, sup_j) + median_j d(i, RL_j)), j != i
  position (rescaled) (pos - pos_sup) / (pos_RL - pos_sup), pos_sup / pos_RL = the reference sets' own positions
                     (codol_ladder.py: d(sl,sl) / (d(sl,sl) + d(rl,sl)) and d(rl,sl) / (d(rl,sl) + d(rl,rl)), from
                     distances_project.npz)
  ci95               bootstrap over the group's networks (rows resampled, 2000 draws, rng seed 0 per group and measure);
                     the reference sets are held fixed
  separation         each of the 2n networks (n per learner) is assigned to the learner of its nearest other network,
                     excluding the network of the other learner trained from the same starting weights
                     (analyze_exp36.score, as Figure 1B / codol_percent.py); percent assigned to its own learner,
                     Clopper-Pearson 95 %. Regularized pair and unregularized pair (codol / codol-sl) on the same seeds.
  within / between   pair distances / median between-learner distance; median and quartiles over pairs (Figure 1B rule)
Features: hold_n_slow, hold_B_norm, cocontraction_pre_go (results/motornet/codol/<run>.json) and episode_reward
(<run>/codol_eval.json), median and quartiles; linear position (x - median codol-sl) / (median codol - median codol-sl).
Training: ended fraction (>= 0.95 = all trials end), checkpoint plateau (|80 % -> final| <= 2 %), test reward (pass
range about -2.0 to -2.25), for the final groups and every pilot cell given.
Checks (asserted): reference set positions reproduce ladder_nocritic_project.json; the 16 + 16 unregularized assignment
counts reproduce percent_project.json; the 16 + 16 within/between medians reproduce Figure 1B's fig1_numbers.json.

    python report/exp52_summary.py --rl CELL --sl CELL --seeds 0-3 [--pilot cell:seeds,...] [--out path.json]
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
import codol_ladder as cl  # noqa: E402

a36, c2, cc, cp = cl.a36, cl.c2, cl.cc, cl.cp
REF_SEEDS = list(range(16))
DIST = ("fb_filter", "inputdsa_irf", "push", "geometry", "DSA")
FIG1_KEY = {"fb_filter": "filter", "inputdsa_irf": "inputdsa", "push": "push", "geometry": "activity", "DSA": "dsa"}
SCALARS = ("hold_n_slow", "hold_B_norm", "cocontraction_pre_go", "episode_reward")
N_BOOT = 2000
PASS_REWARD = (-2.25, -2.0)


def parse_seeds(text):
    out = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def q(v):
    v = np.asarray(v, float)
    return dict(median=float(np.nanmedian(v)), q25=float(np.nanpercentile(v, 25)), q75=float(np.nanpercentile(v, 75)),
                n=int(np.isfinite(v).sum()), values=[float(x) for x in v])


# ---------------------------------------------------------------------------------------------- pure functions
def cross(sa, sb, seeds_a, seeds_b, m, same=False):
    """distance matrix rows = sa, cols = sb; NaN where the seeds are equal (and, with same, mirrored)."""
    M = np.full((len(sa), len(sb)), np.nan)
    for i, a in enumerate(seeds_a):
        for j, b in enumerate(seeds_b):
            if a == b or (same and j < i):
                continue
            M[i, j] = cc.distance(m, sa[i], sb[j])
            if same:
                M[j, i] = M[i, j]
    return M


def set_position(Ms, Mr):
    s, r = np.median(Ms[np.isfinite(Ms)]), np.median(Mr[np.isfinite(Mr)])
    return float(s / (s + r))


def boot_position(Ms, Mr, rng, n_boot=N_BOOT):
    n, out = len(Ms), []
    for _ in range(n_boot):
        rows = rng.integers(0, n, n)
        out.append(set_position(Ms[rows], Mr[rows]))
    return [float(x) for x in np.percentile(out, [2.5, 97.5])]


def per_network_position(Ms, Mr):
    dS, dR = np.nanmedian(Ms, 1), np.nanmedian(Mr, 1)
    return dS / (dS + dR)


def rescale(x, p_sup, p_rl):
    return (np.asarray(x, float) - p_sup) / (p_rl - p_sup)


def separation(W_rl, W_sl, X, seeds):
    """Assignment of the 2n networks [rl..., sl...] to the learner of the nearest other network (same seed excluded).
    W_rl, W_sl: n x n within matrices; X: n x n rl (rows) to sl (cols)."""
    full = np.block([[W_rl, X], [X.T, W_sl]])
    n = len(seeds)
    lab = ["rl"] * n + ["sl"] * n
    r = a36.score(full, lab, lab, list(seeds) * 2, list(seeds) * 2)
    r["test"] = [f"{g}_s{s}" for g, s in zip(lab, list(seeds) * 2)]
    r["nearest"] = [f"{lab[j]}_s{(list(seeds) * 2)[j]}" if j >= 0 else None for j in r["nearest"]]
    return r


def within_between(W_rl, W_sl, X):
    """Figure 1B: pair distances / median between-learner distance (pairs of different seeds; within: i < j)."""
    iu = np.triu_indices(len(W_rl), 1)
    rr, ss, rs = W_rl[iu], W_sl[iu], X[np.isfinite(X)]
    rr, ss = rr[np.isfinite(rr)], ss[np.isfinite(ss)]
    ref = float(np.median(rs))
    out = {lab: dict(zip(("q25", "median", "q75"), (np.percentile(v, [25, 50, 75]) / ref).tolist()), n_pairs=int(len(v)))
           for lab, v in (("RL to RL", rr), ("supervised to supervised", ss), ("RL to supervised", rs))}
    out["median between, raw units"] = ref
    out["ratio within RL / between"] = float(np.median(rr) / ref)
    out["ratio within supervised / between"] = float(np.median(ss) / ref)
    return out


# ---------------------------------------------------------------------------------------------- data
def training(cell, seeds):
    ev = [json.loads((cl.CK / cc.run_name(cell, s) / "codol_eval.json").read_text()) for s in seeds]
    rw = np.array([e["episode_reward"] for e in ev])
    ck = np.array([e.get("plateau_ckpt_pct", np.nan) for e in ev])
    en = np.array([e["ended"] for e in ev])
    ok = (en >= 0.95) & (np.abs(ck) <= 2) & (rw >= PASS_REWARD[0]) & (rw <= PASS_REWARD[1])
    return dict(cell=cell, seeds=list(seeds), reward=rw.tolist(), reward_mean=float(rw.mean()), ended=en.tolist(),
                plateau_ckpt_pct=ck.tolist(), n_all_ended=int((en >= 0.95).sum()),
                n_plateau_ckpt=int((np.abs(ck) <= 2).sum()),
                n_reward_in_range=int(((rw >= PASS_REWARD[0]) & (rw <= PASS_REWARD[1])).sum()),
                n_pass=int(ok.sum()), all_pass=bool(ok.all()))


def summarize(rl, sl, seeds, pilots, out_path):
    groups = {"rl_reg": rl, "sl_reg": sl}
    out = {"description": __doc__, "exp": "52", "groups": groups, "seeds": seeds,
           "ends": {"supervised": "codol-sl", "RL": "codol"},
           "distance_measures": {m: cc.MEASURES[m][0].replace("\n", " ") for m in DIST},
           "reference_positions": {}, "position": {}, "separation": {}, "within_between": {}, "scalars": {},
           "scalar_end_medians": {}, "training": {}, "pilot_training": {}, "checks": []}
    npz = np.load(cl.RES / "distances_project.npz")
    sigs = {c: [cc.load_signatures(cc.run_name(c, s)) for s in seeds] for c in groups.values()}
    ref = {c: [cc.load_signatures(cc.run_name(c, s)) for s in REF_SEEDS] for c in ("codol-sl", "codol")}
    print("signatures loaded", flush=True)
    saved_pos = json.loads((cl.RES / "ladder_nocritic_project.json").read_text())["position"]
    saved_pct = json.loads((cl.RES / "percent_project.json").read_text())["rl_vs_sl"]
    saved_wb = json.loads((ROOT / "report/paper_figs/fig1_numbers.json").read_text())["B"]["distances"]
    idx = [REF_SEEDS.index(s) for s in seeds]
    save = {}
    for m in DIST:
        t0 = time.time()
        M = cp.matrices(npz, m)
        dss = np.median(c2.vals(M[("sl", "sl")], True))
        drs = np.median(c2.vals(M[("rl", "sl")], False))
        drr = np.median(c2.vals(M[("rl", "rl")], True))
        p_sup, p_rl = float(dss / (dss + drs)), float(drs / (drs + drr))
        for k, v in (("supervised", p_sup), ("RL", p_rl)):
            assert np.isclose(v, saved_pos[m][k], rtol=1e-9), (m, k, v, saved_pos[m][k])
            out["checks"].append(dict(source="ladder_nocritic_project.json", what=f"{k} set position", measure=m,
                                      saved=saved_pos[m][k], here=v))
        out["reference_positions"][m] = {"codol-sl": p_sup, "codol": p_rl}
        out["position"][m] = {}
        mats = {}
        for g, c in groups.items():
            Ms = cross(sigs[c], ref["codol-sl"], seeds, REF_SEEDS, m)
            Mr = cross(sigs[c], ref["codol"], seeds, REF_SEEDS, m)
            save[f"{m}|{c}|sl"], save[f"{m}|{c}|rl"] = Ms, Mr
            pos = set_position(Ms, Mr)
            ci = boot_position(Ms, Mr, np.random.default_rng(0))
            pn = per_network_position(Ms, Mr)
            out["position"][m][g] = dict(
                cell=c, set_level=pos, set_level_ci95=ci, rescaled=float(rescale(pos, p_sup, p_rl)),
                rescaled_ci95=[float(x) for x in rescale(ci, p_sup, p_rl)],
                per_network=q(pn), per_network_rescaled=q(rescale(pn, p_sup, p_rl)))
        # separation: regularized pair (this experiment's seeds) and unregularized pair on the same seeds
        W_rl = cross(sigs[rl], sigs[rl], seeds, seeds, m, same=True)
        W_sl = cross(sigs[sl], sigs[sl], seeds, seeds, m, same=True)
        X = cross(sigs[rl], sigs[sl], seeds, seeds, m)
        save[f"{m}|{rl}|{rl}"], save[f"{m}|{sl}|{sl}"], save[f"{m}|{rl}|{sl}"] = W_rl, W_sl, X
        U_rl, U_sl, UX = (M[("rl", "rl")][np.ix_(idx, idx)], M[("sl", "sl")][np.ix_(idx, idx)],
                          M[("rl", "sl")][np.ix_(idx, idx)])
        full16 = separation(M[("rl", "rl")], M[("sl", "sl")], M[("rl", "sl")], REF_SEEDS)
        assert full16["correct"] == saved_pct[m]["correct"] and full16["n"] == saved_pct[m]["n"], (m, full16["correct"])
        out["checks"].append(dict(source="percent_project.json", what="16 + 16 assigned to own learner", measure=m,
                                  saved=saved_pct[m]["correct"], here=full16["correct"]))
        wb16 = within_between(M[("rl", "rl")], M[("sl", "sl")], M[("rl", "sl")])
        for lab in ("RL to RL", "supervised to supervised", "RL to supervised"):
            sv = saved_wb[FIG1_KEY[m]][lab]["median"]
            assert np.isclose(wb16[lab]["median"], sv, rtol=1e-9), (m, lab, wb16[lab]["median"], sv)
        out["checks"].append(dict(source="fig1_numbers.json B", what="within/between medians (16 + 16)", measure=m,
                                  saved=[saved_wb[FIG1_KEY[m]][k]["median"] for k in ("RL to RL", "supervised to supervised")],
                                  here=[wb16[k]["median"] for k in ("RL to RL", "supervised to supervised")]))
        keep = lambda r: {k: r[k] for k in ("correct", "n", "pct", "ci95_pct", "test", "nearest") if k in r}
        out["separation"][m] = {"regularized": keep(separation(W_rl, W_sl, X, seeds)),
                                "unregularized_same_seeds": keep(separation(U_rl, U_sl, UX, seeds)),
                                "unregularized_16": keep(full16)}
        out["within_between"][m] = {"regularized": within_between(W_rl, W_sl, X),
                                    "unregularized_same_seeds": within_between(U_rl, U_sl, UX),
                                    "unregularized_16": wb16}
        s = out["separation"][m]
        print(f"{m:13s} ({time.time() - t0:.0f} s) ref {p_sup:.3f}/{p_rl:.3f} | " + " | ".join(
            f"{g}: {e['set_level']:.3f} resc {e['rescaled']:.2f} [{e['rescaled_ci95'][0]:.2f}, {e['rescaled_ci95'][1]:.2f}]"
            for g, e in out["position"][m].items())
            + f" | own learner reg {s['regularized']['correct']}/{s['regularized']['n']}, unreg same seeds "
              f"{s['unregularized_same_seeds']['correct']}/{s['unregularized_same_seeds']['n']}", flush=True)
    for f in SCALARS:
        raw = {}
        for g, c in {**groups, "codol-sl": "codol-sl", "codol": "codol"}.items():
            ss = seeds if g in groups else REF_SEEDS
            if f == "episode_reward":
                raw[g] = [json.loads((cl.CK / cc.run_name(c, s) / "codol_eval.json").read_text())[f] for s in ss]
            else:
                raw[g] = [json.loads((cl.RES / f"{cc.run_name(c, s)}.json").read_text())[f] for s in ss]
        msl, mrl = float(np.median(raw["codol-sl"])), float(np.median(raw["codol"]))
        out["scalar_end_medians"][f] = {"codol-sl": msl, "codol": mrl}
        out["scalars"][f] = {g: dict(raw=q(v), linear_position=q(rescale(v, msl, mrl))) for g, v in raw.items()}
        print(f"{f:22s} " + " | ".join(f"{g}: {v['raw']['median']:.4g} [{v['raw']['q25']:.4g}, {v['raw']['q75']:.4g}]"
                                       for g, v in out["scalars"][f].items()), flush=True)
    for g, c in {**groups, "codol-sl": "codol-sl", "codol": "codol"}.items():
        out["training"][g] = training(c, seeds if g in groups else REF_SEEDS)
        print("training", g, {k: v for k, v in out["training"][g].items() if k.startswith("n_") or k in ("reward_mean", "all_pass")}, flush=True)
    for c, ss in pilots:
        out["pilot_training"][c] = training(c, ss)
        print("pilot", c, out["pilot_training"][c]["reward"], out["pilot_training"][c]["all_pass"], flush=True)
    rv = ROOT / "results/motornet/exp52/reg_values.json"     # scripts/exp52_reg_values.py
    if rv.exists():
        d = json.loads(rv.read_text())
        out["regularizer_values"] = {
            "what": "per network (params_final): R_L2, R_FR = mean(h^2), exact R_J = mean ||dF/dh||_F^2 on 64 fixed test "
                    "reaches (scripts/exp52_reg_values.py); median and quartiles over the cell's seeds",
            "cells": {c: {k: q([v[k] for v in d[c].values()]) for k in ("weight_l2", "firing_rate", "jacobian")}
                      for c in d}}
    print(f"checks: {len(out['checks'])} saved values reproduced", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    npz_path = out_path.with_name(out_path.stem + "_distances.npz")
    out["distances_npz"] = str(npz_path)
    out_path.write_text(json.dumps(out, indent=1, default=float))
    np.savez(npz_path, **save)
    print("wrote", out_path, npz_path, flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rl", required=True, help="regularized RL cell")
    ap.add_argument("--sl", required=True, help="regularized supervised cell")
    ap.add_argument("--seeds", default="0-3")
    ap.add_argument("--pilot", default="", help="pilot cells for the training table, 'cell:0-1;cell:0-1'")
    ap.add_argument("--out", default=str(ROOT / "results/motornet/exp52/summary.json"))
    a = ap.parse_args()
    pilots = [(p.split(":")[0], parse_seeds(p.split(":")[1])) for p in a.pilot.split(";") if p]
    summarize(a.rl, a.sl, parse_seeds(a.seeds), pilots, Path(a.out))


if __name__ == "__main__":
    main()
