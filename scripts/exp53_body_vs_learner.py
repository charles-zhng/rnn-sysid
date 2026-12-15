"""Experiment 53, body vs learner: 48 task 2 GRU-64 networks, each recorded on its own training arm.
Groups (8 each): SL x1 (codol-sl s0-7), RL x1 (codol s0-7), SL x1.5, RL x1.5, SL x2, RL x2 (codol-m<s>[-sl] s100-107).
Saved signatures only (results/motornet/codol/sig/, results/motornet/exp53/scale<s>/sig/); distances = codol_compare.distance
(feedback filter on force-noise recording 0 on both sides). Same-seed pairs excluded (codol_compare convention; the
starting weights shared across cells are checked and reported); a variant without the exclusion is also reported.

  A       each SL x1.5 / x2 network: candidates SL x1 + RL x1 + RL x1.5 + RL x2; correct if nearest is SL x1
  mirror  each RL x1.5 / x2 network: candidates RL x1 + SL x1 + SL x1.5 + SL x2; correct if nearest is RL x1
  B       pooled leave-one-out over all 48; correct if the nearest other network has the same learner
  medians 6 x 6 median between-group distances
Also checks library-vs-new distances against results/motornet/exp53/summary.json.
    python scripts/exp53_body_vs_learner.py    -> results/motornet/exp53/body_vs_learner.json
"""
from __future__ import annotations

import json
import pickle
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for sub in ("scripts", "report", "experiments"):
    sys.path.insert(0, str(ROOT / sub))
OUT = ROOT / "results/motornet/exp53"
LIB_SIG = ROOT / "results/motornet/codol/sig"
CKPT = ROOT / "checkpoints/motornet/2link_muscle_mn/codol_reach"
CORE = {"filter": "fb_filter", "push": "push", "activity": "geometry", "dsa": "DSA"}
GROUPS = [  # name, learner, arm, cell, seeds, signature folder
    ("SL x1", "sl", "1", "codol-sl", range(8), LIB_SIG),
    ("RL x1", "rl", "1", "codol", range(8), LIB_SIG),
    ("SL x1.5", "sl", "1.5", "codol-m1.5-sl", range(100, 108), OUT / "scale1.5/sig"),
    ("RL x1.5", "rl", "1.5", "codol-m1.5", range(100, 108), OUT / "scale1.5/sig"),
    ("SL x2", "sl", "2", "codol-m2-sl", range(100, 108), OUT / "scale2/sig"),
    ("RL x2", "rl", "2", "codol-m2", range(100, 108), OUT / "scale2/sig"),
]
GN = [g[0] for g in GROUPS]


def run_name(cell, seed):
    return f"2link_muscle_mn__gru64__{cell}__s{seed}"


def init_check(nets):
    """Max |difference| of params_init between networks of the same seed (do same seeds share starting weights?)."""
    import exp36_features as f36
    by_seed = {}
    for g, _, _, run, seed in nets:
        by_seed.setdefault(seed, []).append((g, run))
    out = {}
    for seed, lst in by_seed.items():
        flats = {g: f36.flat_params(pickle.load(open(CKPT / run / "params_init.pkl", "rb"))[1]) for g, run in lst}
        ref_g = lst[0][0]
        ref = flats[ref_g]
        out[f"s{seed}"] = {f"{g} vs {ref_g}": float(max(np.abs(f[k] - ref[k]).max() for k in ref
                                                       if k in f and f[k].shape == ref[k].shape))
                           for g, f in flats.items() if g != ref_g}
    return out


def nearest_idx(D, i, cand, mask):
    c = [j for j in cand if j != i and mask[i, j]]
    return c[int(np.argmin(D[i, c]))]


def main():
    import codol_compare as cc
    import analyze_exp36 as a36
    print(json.dumps(dict(stage="exp53 body_vs_learner", host=platform.node(), python=platform.python_version())),
          flush=True)
    nets = [(g, lr, arm, run_name(cell, s), s) for g, lr, arm, cell, seeds, _ in GROUPS for s in seeds]
    folder = {g: d for g, _, _, _, _, d in GROUPS}
    sigs = [dict(np.load(folder[g] / f"{run}.npz")) for g, _, _, run, _ in nets]
    lab = np.array([n[0] for n in nets])
    lrn = np.array([n[1] for n in nets])
    seed = np.array([n[4] for n in nets])
    N = len(nets)
    idx = {g: np.where(lab == g)[0] for g in GN}
    excl = np.where(seed[:, None] != seed[None, :], True, False)          # allowed pairs (same seed excluded)
    allp = ~np.eye(N, dtype=bool)
    res = {"rule": __doc__, "groups": {g: [nets[i][3] for i in idx[g]] for g in GN}, "core_keys": CORE,
           "init_check_same_seed_max_abs_diff": init_check(nets), "measures": {}}
    print("init check:", json.dumps(res["init_check_same_seed_max_abs_diff"]), flush=True)

    # reproduction check against exp53's saved new-vs-library distances
    summ = json.loads((OUT / "summary.json").read_text())
    lib_runs = [run_name(c, k) for c in ("codol", "codol-sl") for k in range(16)]
    pos = {n[3]: i for i, n in enumerate(nets)}
    D_all = {}
    for fk, m in CORE.items():
        t0 = time.time()
        D = np.full((N, N), np.nan)
        for i in range(N):
            for j in range(i + 1, N):
                D[i, j] = D[j, i] = cc.distance(m, sigs[i], sigs[j], 0, 0)
        D_all[fk] = D
        diffs = []
        for s in ("1.5", "2"):
            sc = summ["arms"][s][fk]
            Ds = np.array(sc["distance_matrix"])
            for a, ra in enumerate(sc["networks"]):
                for b, rb in enumerate(lib_runs):
                    if rb in pos:
                        diffs.append(abs(Ds[a, b] - D[pos[ra], pos[rb]]))
        print(f"{fk}: distances {time.time() - t0:.1f} s; reproduction vs summary.json: {len(diffs)} pairs, "
              f"max |diff| {max(diffs):.2e}", flush=True)
        res["measures"][fk] = {"reproduction_vs_summary": {"n_pairs": len(diffs), "max_abs_diff": float(max(diffs))}}

    def cp(k, n):
        return [100 * x for x in a36.clopper_pearson(k, n)]

    def test(D, mask, tests, cands, target):
        rows, out = [], {}
        cidx = np.concatenate([idx[g] for g in cands])
        for tg in tests:
            k = 0
            per = []
            for i in idx[tg]:
                j = nearest_idx(D, i, cidx, mask)
                rl_c = np.concatenate([idx[g] for g in cands if g != target])   # the other learner's groups
                jo = nearest_idx(D, i, rl_c, mask)
                own = [g for g in cands if g != target and GROUPS[GN.index(g)][2] == nets[i][2]][0]
                ok = lab[j] == target
                k += ok
                md = lambda g: float(np.median([D[i, x] for x in idx[g] if mask[i, x]]))
                per.append({"run": nets[i][3], "nearest": nets[j][3], "nearest_group": str(lab[j]),
                            "nearest_dist": float(D[i, j]), "correct": bool(ok),
                            "nearest_other_learner": nets[jo][3], "nearest_other_learner_group": str(lab[jo]),
                            "nearest_other_learner_dist": float(D[i, jo]),
                            "median_to": {g: md(g) for g in cands}, "own_arm_other_learner_group": own})
            pair_med = {g: float(np.median([D[i, x] for i in idx[tg] for x in idx[g] if mask[i, x]])) for g in cands}
            out[tg] = {"correct": int(k), "n": len(idx[tg]), "pct": 100 * k / len(idx[tg]),
                       "ci95_pct": cp(int(k), len(idx[tg])),
                       "nearest_group_counts": {g: sum(p["nearest_group"] == g for p in per) for g in cands},
                       "nearest_other_learner_group_counts": {g: sum(p["nearest_other_learner_group"] == g
                                                                     for p in per) for g in cands if g != target},
                       "n_median_to_target_lt_median_to_own_arm_other_learner":
                           sum(p["median_to"][target] < p["median_to"][p["own_arm_other_learner_group"]] for p in per),
                       "median_over_networks_of_median_to": {g: float(np.median([p["median_to"][g] for p in per]))
                                                             for g in cands},
                       "group_level_pooled_pair_median": pair_med, "per_network": per}
        return out

    def loo(D, mask):
        out = {}
        for g in GN:
            per = []
            for i in idx[g]:
                j = nearest_idx(D, i, range(N), mask)
                per.append({"run": nets[i][3], "nearest": nets[j][3], "nearest_group": str(lab[j]),
                            "correct": bool(lrn[j] == lrn[i])})
            k = sum(p["correct"] for p in per)
            out[g] = {"correct": k, "n": len(per), "pct": 100 * k / len(per), "ci95_pct": cp(k, len(per)),
                      "nearest_group_counts": {h: sum(p["nearest_group"] == h for p in per) for h in GN},
                      "per_network": per}
        k = sum(out[g]["correct"] for g in GN)
        out["all"] = {"correct": k, "n": N, "pct": 100 * k / N, "ci95_pct": cp(k, N)}
        return out

    def medians(D, mask):
        M = {}
        for ga in GN:
            M[ga] = {}
            for gb in GN:
                v = [D[i, j] for i in idx[ga] for j in idx[gb] if i != j and mask[i, j] and (ga != gb or i < j)]
                M[ga][gb] = float(np.median(v))
        return M

    SLt, RLt = ["SL x1.5", "SL x2"], ["RL x1.5", "RL x2"]
    for fk in CORE:
        D = D_all[fk]
        r = res["measures"][fk]
        for tag, mask in (("same_seed_excluded", excl), ("same_seed_included", allp)):
            r[tag] = {"A": test(D, mask, SLt, ["SL x1", "RL x1", "RL x1.5", "RL x2"], "SL x1"),
                      "mirror": test(D, mask, RLt, ["RL x1", "SL x1", "SL x1.5", "SL x2"], "RL x1"),
                      "B": loo(D, mask), "medians_6x6": medians(D, mask)}
        r["distance_matrix"] = D.tolist()
        e = r["same_seed_excluded"]
        print(f"\n=== {fk}", flush=True)
        for t, tg in (("A", SLt), ("mirror", RLt)):
            for g in tg:
                x = e[t][g]
                print(f"{t:6s} {g:8s} {x['correct']}/8 {x['pct']:.0f} % CI [{x['ci95_pct'][0]:.0f}, "
                      f"{x['ci95_pct'][1]:.0f}] nearest {x['nearest_group_counts']} | nearest other-learner "
                      f"{x['nearest_other_learner_group_counts']} | group medians "
                      f"{ {k: round(v, 3) for k, v in x['group_level_pooled_pair_median'].items()} } | incl.-seed: "
                      f"{r['same_seed_included'][t][g]['correct']}/8", flush=True)
        print("B " + " | ".join(f"{g} {e['B'][g]['correct']}/8 {e['B'][g]['nearest_group_counts']}" for g in GN)
              + f" | all {e['B']['all']['correct']}/48 (incl.-seed {r['same_seed_included']['B']['all']['correct']}/48)",
              flush=True)
        print("medians 6x6 (rows/cols " + ", ".join(GN) + ")", flush=True)
        for ga in GN:
            print(f"  {ga:8s} " + " ".join(f"{e['medians_6x6'][ga][gb]:.3f}" for gb in GN), flush=True)
    (OUT / "body_vs_learner.json").write_text(json.dumps(res, indent=1, default=float))
    print("wrote", OUT / "body_vs_learner.json", flush=True)


if __name__ == "__main__":
    main()
