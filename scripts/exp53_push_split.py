"""Experiment 53, push response split: is the SL x2 push failure in the hand movement or the commands?
Same 48 saved signatures, groups, tests (A, mirror, pooled leave-one-out B), same-seed exclusion and Clopper-Pearson CIs
as scripts/exp53_body_vs_learner.py. The "push" signature is 2*8*8 per-push chunks of [dh (RESP x 2), du (RESP x 6)];
  push       full vector (check: reproduces body_vs_learner.json)
  push_hand  the dh parts only
  push_cmd   the du parts only
Distance: experiments/exp5_discrimination.d_euclid (as for push).
    python scripts/exp53_push_split.py    -> results/motornet/exp53/push_split.json
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for sub in ("scripts", "report", "experiments"):
    sys.path.insert(0, str(ROOT / sub))
import exp53_body_vs_learner as bvl  # noqa: E402
from exp53_body_vs_learner import GROUPS, GN, OUT, nearest_idx, run_name  # noqa: E402

N_PUSH, DH, DU = 2 * 8 * 8, 2, 6


def split_push(v, resp):
    """Split a push signature into hand (dh) and command (du) parts; check that re-interleaving gives v back."""
    c = v.reshape(N_PUSH, (DH + DU) * resp)
    hand, cmd = c[:, :DH * resp], c[:, DH * resp:]
    back = np.concatenate([hand, cmd], axis=1).ravel()
    assert back.shape == v.shape and np.array_equal(back, v), "re-interleave mismatch"
    return hand.ravel(), cmd.ravel()


def main():
    import codol_measure as cm
    import exp5_discrimination as e5
    import analyze_exp36 as a36
    print(json.dumps(dict(stage="exp53 push_split", host=platform.node(), python=platform.python_version(),
                          RESP=cm.RESP)), flush=True)
    nets = [(g, lr, arm, run_name(cell, s), s) for g, lr, arm, cell, seeds, _ in GROUPS for s in seeds]
    folder = {g: d for g, _, _, _, _, d in GROUPS}
    sigs = []
    for g, _, _, run, _ in nets:
        v = np.load(folder[g] / f"{run}.npz")["push"]
        assert v.size == N_PUSH * (DH + DU) * cm.RESP, (run, v.shape)
        h, u = split_push(v, cm.RESP)
        sigs.append({"push": v, "push_hand": h, "push_cmd": u})
    lab = np.array([n[0] for n in nets])
    lrn = np.array([n[1] for n in nets])
    seed = np.array([n[4] for n in nets])
    N = len(nets)
    idx = {g: np.where(lab == g)[0] for g in GN}
    excl = seed[:, None] != seed[None, :]
    res = {"rule": __doc__, "groups": {g: [nets[i][3] for i in idx[g]] for g in GN},
           "split_check": {"n_networks": N, "reinterleave_exact": True,
                           "push_len": int(sigs[0]["push"].size), "hand_len": int(sigs[0]["push_hand"].size),
                           "cmd_len": int(sigs[0]["push_cmd"].size)},
           "measures": {}}

    def cp(k, n):
        return [100 * x for x in a36.clopper_pearson(k, n)]

    def test(D, tests, cands, target):
        out = {}
        cidx = np.concatenate([idx[g] for g in cands])
        for tg in tests:
            per = []
            for i in idx[tg]:
                j = nearest_idx(D, i, cidx, excl)
                per.append({"run": nets[i][3], "nearest": nets[j][3], "nearest_group": str(lab[j]),
                            "nearest_dist": float(D[i, j]), "correct": bool(lab[j] == target)})
            k = sum(p["correct"] for p in per)
            out[tg] = {"correct": k, "n": len(per), "pct": 100 * k / len(per), "ci95_pct": cp(k, len(per)),
                       "nearest_group_counts": {g: sum(p["nearest_group"] == g for p in per) for g in cands},
                       "group_level_pooled_pair_median": {
                           g: float(np.median([D[i, x] for i in idx[tg] for x in idx[g] if excl[i, x]]))
                           for g in cands},
                       "per_network": per}
        return out

    def loo(D):
        out = {}
        for g in GN:
            per = []
            for i in idx[g]:
                j = nearest_idx(D, i, range(N), excl)
                per.append({"run": nets[i][3], "nearest": nets[j][3], "nearest_group": str(lab[j]),
                            "correct": bool(lrn[j] == lrn[i])})
            k = sum(p["correct"] for p in per)
            out[g] = {"correct": k, "n": len(per), "pct": 100 * k / len(per), "ci95_pct": cp(k, len(per)),
                      "nearest_group_counts": {h: sum(p["nearest_group"] == h for p in per) for h in GN},
                      "per_network": per}
        k = sum(out[g]["correct"] for g in GN)
        out["all"] = {"correct": k, "n": N, "pct": 100 * k / N, "ci95_pct": cp(k, N)}
        return out

    def medians(D):
        return {ga: {gb: float(np.median([D[i, j] for i in idx[ga] for j in idx[gb]
                                          if i != j and excl[i, j] and (ga != gb or i < j)])) for gb in GN}
                for ga in GN}

    # reference: body_vs_learner.json push distance matrix
    ref = json.loads((OUT / "body_vs_learner.json").read_text())["measures"]["push"]
    D_ref = np.array(ref["distance_matrix"])
    SLt, RLt = ["SL x1.5", "SL x2"], ["RL x1.5", "RL x2"]
    for m in ("push", "push_hand", "push_cmd"):
        t0 = time.time()
        D = np.full((N, N), np.nan)
        for i in range(N):
            for j in range(i + 1, N):
                D[i, j] = D[j, i] = e5.d_euclid(sigs[i][m], sigs[j][m])
        r = {"A": test(D, SLt, ["SL x1", "RL x1", "RL x1.5", "RL x2"], "SL x1"),
             "mirror": test(D, RLt, ["RL x1", "SL x1", "SL x1.5", "SL x2"], "RL x1"),
             "B": loo(D), "medians_6x6": medians(D), "distance_matrix": D.tolist()}
        if m == "push":
            off = ~np.eye(N, dtype=bool)
            md = float(np.max(np.abs(D[off] - D_ref[off])))
            e_ref = ref["same_seed_excluded"]
            counts_ok = (all(r["A"][g]["correct"] == e_ref["A"][g]["correct"] for g in SLt)
                         and all(r["mirror"][g]["correct"] == e_ref["mirror"][g]["correct"] for g in RLt)
                         and r["B"]["all"]["correct"] == e_ref["B"]["all"]["correct"])
            res["reproduction_vs_body_vs_learner"] = {"max_abs_diff_distance": md, "counts_match": bool(counts_ok)}
            print(f"push reproduction vs body_vs_learner.json: max |diff| {md:.2e}, counts match {counts_ok}",
                  flush=True)
        res["measures"][m] = r
        print(f"\n=== {m} ({time.time() - t0:.1f} s)", flush=True)
        for t, tg in (("A", SLt), ("mirror", RLt)):
            for g in tg:
                x = r[t][g]
                print(f"{t:6s} {g:8s} {x['correct']}/8 CI [{x['ci95_pct'][0]:.0f}, {x['ci95_pct'][1]:.0f}] "
                      f"nearest {x['nearest_group_counts']} | group medians "
                      f"{ {k: round(v, 3) for k, v in x['group_level_pooled_pair_median'].items()} }", flush=True)
        b = r["B"]
        print("B " + " | ".join(f"{g} {b[g]['correct']}/8" for g in GN)
              + f" | all {b['all']['correct']}/48 CI [{b['all']['ci95_pct'][0]:.0f}, {b['all']['ci95_pct'][1]:.0f}]",
              flush=True)
        print("medians 6x6 (rows/cols " + ", ".join(GN) + ")", flush=True)
        for ga in GN:
            print(f"  {ga:8s} " + " ".join(f"{r['medians_6x6'][ga][gb]:.3f}" for gb in GN), flush=True)
    assert bvl.OUT == OUT
    (OUT / "push_split.json").write_text(json.dumps(res, indent=1, default=float))
    print("wrote", OUT / "push_split.json", flush=True)


if __name__ == "__main__":
    main()
