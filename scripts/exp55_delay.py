"""Experiment 55: task 2 networks trained with a sensory delay (d = 3 or 6 control steps = 30 / 60 ms; the whole
observation from d steps ago), each evaluated and recorded with its own delay, scored with Figure 2's four measurements
(unchanged: report/codol_compare.py::compute_signatures, feedback filter on force-noise recording 0). Exploratory.

Groups (8 each; same seed = same starting weights, so same-seed pairs are excluded everywhere):
  SL 0 ms, RL 0 ms     codol-sl, codol seeds 0-7 (the networks experiment 53 used as "x1"; saved signatures in
                       results/motornet/codol/sig, read only)
  SL/RL 30 ms, 60 ms   codol-d3-sl, codol-d3, codol-d6-sl, codol-d6 seeds 100-107

Stages:
  check            training check per network from <run_dir>/codol_eval.json (scripts/codol_pilot_eval.py +
                   scripts/codol_plateau_ckpt.py, run with the network's own delay via mn_env.load_checkpoint)
  measure --delay  scripts/codol_measure.py::network for the 16 networks of that delay -> results/motornet/exp55/d<d>/
  analyze          signatures (cached in d<d>/sig/), 48 x 48 distances per measurement, and
     test1         per delay, the 16 delayed networks: nearest other network, correct if same learner (Figure 2A's rule);
                   also for the 16 no-delay networks, and Figure 2A's 32-network numbers (percent_project.json)
     A             each SL 30 / 60 ms network: candidates SL 0 + RL 0 + RL 30 + RL 60; correct if nearest is SL 0
     mirror        each RL 30 / 60 ms network: candidates RL 0 + SL 0 + SL 30 + SL 60; correct if nearest is RL 0
     B             pooled leave-one-out over all 48; correct if the nearest other network has the same learner
     push split    A, mirror, B for the hand (push_hand) and command (push_cmd) parts of the push response
                   (scripts/exp53_push_split.py::split_push; distance exp5 d_euclid, as push)
   -> results/motornet/exp55/summary.json
    python scripts/exp55_delay.py measure --delay 3
    python scripts/exp55_delay.py analyze
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for sub in ("scripts", "report", "experiments"):
    sys.path.insert(0, str(ROOT / sub))
OUT = ROOT / "results/motornet/exp55"
LIB_SIG = ROOT / "results/motornet/codol/sig"
CKPT = ROOT / "checkpoints/motornet/2link_muscle_mn/codol_reach"
F_PERCENT = ROOT / "results/motornet/codol/percent_project.json"
F_EXP53 = ROOT / "results/motornet/exp53/body_vs_learner.json"
DELAYS = (3, 6)                 # per round: ROUNDS[...]['delays'] (default 3, 6)
SEEDS = list(range(100, 108))
CORE = {"filter": "fb_filter", "push": "push", "activity": "geometry", "dsa": "DSA"}
SPLIT = ("push_hand", "push_cmd")


# Rounds (--round): which cells form the six groups and where recordings / summary go. "r1" = the first run (defaults,
# results/motornet/exp55/summary.json). A no-delay group from the library (codol-sl / codol seeds 0-7) reads the saved
# signatures in results/motornet/codol/sig; any other no-delay group is recorded under <rec>/d0 (measure --delay 0).
ROUNDS = {
    "r1": dict(rec="results/motornet/exp55", summary="summary.json",
               sl={3: "codol-d3-sl", 6: "codol-d6-sl"}, rl={3: "codol-d3", 6: "codol-d6"},
               sl0=("codol-sl", list(range(8))), rl0=("codol", list(range(8)))),
    # round 2 (exp_55 second run): RL with the entropy schedule x 4 (0.02 -> 0.004; chosen in the pilot); supervised
    # 30 ms = the Figure 2 recipe (round 1's codol-d3-sl), supervised 60 ms trained 60k updates; test 2 against the
    # Figure 2 no-delay networks and against no-delay networks trained with the round-2 recipes (seeds 100-107)
    "r2_fig2nd": dict(rec="results/motornet/exp55/r2", summary="summary_vs_fig2_nodelay.json",
                      sl={3: "codol-d3-sl", 6: "codol-d6-u60k-sl"}, rl={3: "codol-d3-ent4x", 6: "codol-d6-ent4x"},
                      sl0=("codol-sl", list(range(8))), rl0=("codol", list(range(8)))),
    "r2_newnd": dict(rec="results/motornet/exp55/r2", summary="summary_vs_new_nodelay.json",
                     sl={3: "codol-d3-sl", 6: "codol-d6-u60k-sl"}, rl={3: "codol-d3-ent4x", 6: "codol-d6-ent4x"},
                     sl0=("codol-u60k-sl", list(range(100, 108))), rl0=("codol-ent4x", list(range(100, 108)))),
    # round 4 (exp_55, 2026-12-14): 60 ms dropped; delays 10 ms (d = 1: codol-d1-ent4x, codol-d1-sl, the round-2 RL
    # recipe and the Figure 2 supervised recipe at 15k) and 30 ms (round 2's cells; recordings in r2/d3 reused).
    # Test 2 against both no-delay sets, as round 2.
    "r4_fig2nd": dict(rec="results/motornet/exp55/r2", summary="summary_d10_30_vs_fig2_nodelay.json", delays=(1, 3),
                      sl={1: "codol-d1-sl", 3: "codol-d3-sl"}, rl={1: "codol-d1-ent4x", 3: "codol-d3-ent4x"},
                      sl0=("codol-sl", list(range(8))), rl0=("codol", list(range(8)))),
    "r4_newnd": dict(rec="results/motornet/exp55/r2", summary="summary_d10_30_vs_new_nodelay.json", delays=(1, 3),
                     sl={1: "codol-d1-sl", 3: "codol-d3-sl"}, rl={1: "codol-d1-ent4x", 3: "codol-d3-ent4x"},
                     sl0=("codol-u60k-sl", list(range(100, 108))), rl0=("codol-ent4x", list(range(100, 108)))),
    # round 5 (exp_55, 2026-12-14): as round 4 but supervised 10 ms trained 60k updates (codol-d1-u60k-sl, the
    # codol-u60k-sl recipe with delay 1), to try for performance-matched learners at 10 ms
    "r5_fig2nd": dict(rec="results/motornet/exp55/r2", summary="summary_r5_d10u60k_30_vs_fig2_nodelay.json",
                      delays=(1, 3), sl={1: "codol-d1-u60k-sl", 3: "codol-d3-sl"},
                      rl={1: "codol-d1-ent4x", 3: "codol-d3-ent4x"},
                      sl0=("codol-sl", list(range(8))), rl0=("codol", list(range(8)))),
    "r5_newnd": dict(rec="results/motornet/exp55/r2", summary="summary_r5_d10u60k_30_vs_new_nodelay.json",
                     delays=(1, 3), sl={1: "codol-d1-u60k-sl", 3: "codol-d3-sl"},
                     rl={1: "codol-d1-ent4x", 3: "codol-d3-ent4x"},
                     sl0=("codol-u60k-sl", list(range(100, 108))), rl0=("codol-ent4x", list(range(100, 108)))),
}
CFG = ROUNDS["r1"]


def cells(d):
    if d == 0:
        return {lr: CFG[lr + "0"][0] for lr in ("sl", "rl") if not is_library(lr)}
    return {"sl": CFG["sl"][d], "rl": CFG["rl"][d]}


def is_library(lr):
    return tuple(CFG[lr + "0"]) == (("codol-sl", list(range(8))) if lr == "sl" else ("codol", list(range(8))))


def gname(learner, d):
    return f"{learner.upper()} {10 * d} ms"


def build_groups():   # name, learner, delay (steps), cell, seeds, signature folder
    g0 = [(gname(lr, 0), lr, 0, CFG[lr + "0"][0], list(CFG[lr + "0"][1]),
           LIB_SIG if is_library(lr) else OUT / "d0" / "sig") for lr in ("sl", "rl")]
    return g0 + [(gname(lr, d), lr, d, cells(d)[lr], SEEDS, OUT / f"d{d}" / "sig") for d in DELAYS for lr in ("sl", "rl")]


def configure(name):
    global CFG, OUT, GROUPS, GN, DELAYS
    CFG = ROUNDS[name]
    OUT = ROOT / CFG["rec"]
    DELAYS = tuple(CFG.get("delays", (3, 6)))
    GROUPS = build_groups()
    GN = [g[0] for g in GROUPS]


GROUPS = build_groups()
GN = [g[0] for g in GROUPS]


def run_name(cell, seed):
    return f"2link_muscle_mn__gru64__{cell}__s{seed}"


def delay_dir(d):
    return OUT / f"d{d}"


# ------------------------------------------------------------------------------------------------ check / measure
def training_check():
    """Per group: % of the 256 fixed test reaches completed, test reward (mean summed reward per reach), 80 %
    checkpoint -> final change, from codol_eval.json (no-delay groups: seeds 0-7 and the full 16-network sets)."""
    out = {}
    rows_all = [(g, cell, seeds) for g, _, _, cell, seeds, _ in GROUPS]
    rows_all += [("SL 0 ms (all 16)", "codol-sl", list(range(16))), ("RL 0 ms (all 16)", "codol", list(range(16)))]
    for g, cell, seeds in rows_all:
        rows = {}
        for seed in seeds:
            p = CKPT / run_name(cell, seed) / "codol_eval.json"
            rows[f"s{seed}"] = json.loads(p.read_text()) if p.exists() else None
            if rows[f"s{seed}"]:
                rows[f"s{seed}"] = {k: rows[f"s{seed}"].get(k) for k in
                                    ("ended", "episode_reward", "ckpt80_episode_reward", "plateau_ckpt_pct",
                                     "t_enter_ms", "final_dist_cm", "plateau_pct")}
        ok = [r for r in rows.values() if r]
        pl = [r["plateau_ckpt_pct"] for r in ok if r.get("plateau_ckpt_pct") is not None]
        c = {"cell": cell, "n": len(rows), "n_evaluated": len(ok),
             "reward_median": float(np.median([r["episode_reward"] for r in ok])) if ok else None,
             "reward_range": [float(min(r["episode_reward"] for r in ok)),
                              float(max(r["episode_reward"] for r in ok))] if ok else None,
             "pct_reaches_completed_mean": 100 * float(np.mean([r["ended"] for r in ok])) if ok else None,
             "pct_reaches_completed_min": 100 * float(min(r["ended"] for r in ok)) if ok else None,
             "all_reaches_completed": sum(r["ended"] == 1.0 for r in ok),
             "plateau_ckpt_pct_median": float(np.median(pl)) if pl else None,
             "plateau_ckpt_pct_range": [float(min(pl)), float(max(pl))] if pl else None,
             "plateau_within_2pct": sum(abs(x) <= 2 for x in pl),
             "t_enter_ms_median": float(np.median([r["t_enter_ms"] for r in ok])) if ok else None,
             "final_dist_cm_median": float(np.median([r["final_dist_cm"] for r in ok])) if ok else None,
             "per_network": rows}
        out[g] = c
        print(f"{g:17s} {cell:12s} evaluated {c['n_evaluated']}/{c['n']} | reward median {c['reward_median']} "
              f"range {c['reward_range']} | reaches {c['pct_reaches_completed_mean']} % (min "
              f"{c['pct_reaches_completed_min']}) | 80->end {c['plateau_ckpt_pct_median']} {c['plateau_ckpt_pct_range']}"
              f" (within 2 %: {c['plateau_within_2pct']}) | t_enter {c['t_enter_ms_median']} ms", flush=True)
    return out


def measure(d, learners=("sl", "rl")):
    """Record the networks of this round at delay d (learners: which groups; default both)."""
    import jax
    import codol_measure as cm
    from rnn_sysid import mn_env
    out = delay_dir(d)
    out.mkdir(parents=True, exist_ok=True)
    print(json.dumps(dict(stage="exp55 measure", delay_steps=d, out=str(out), jax=jax.__version__,
                          devices=[str(x) for x in jax.devices()],
                          matmul_precision=str(jax.config.jax_default_matmul_precision),
                          host=platform.node(), slurm_job=os.environ.get("SLURM_JOB_ID"))), flush=True)
    forces, base, _ = cm.build_trials()
    runners, t0 = {}, time.time()
    for g, cell in cells(d).items():
        if g not in learners:
            continue
        for seed in (CFG[g + "0"][1] if d == 0 else SEEDS):
            env = mn_env.load_checkpoint(CKPT / run_name(cell, seed))[2]
            assert getattr(env, "delay", 0) == d, (run_name(cell, seed), getattr(env, "delay", 0))
            r = cm.network(cell, seed, runners, forces, base, out)
            r.update(delay_steps=d)
            (out / f"{r['run']}.json").write_text(json.dumps(r, indent=1))
            print(f"[d={d}] {r['run']}: {r['time_s']:.1f} s | ended {r['ended']:.3f} reward {r['episode_reward']:.4f}"
                  f" (eval {r['eval_episode_reward']:.4f}, diff {r['eval_reward_diff']:.1e}) | repeat "
                  f"{r['repeat_max_abs']:.1e} | push start {r['push_start_disp_cm']:.3f} cm hold "
                  f"{r['push_hold_disp_cm']:.3f} cm | co ended {r['co_ended']:.2f}", flush=True)
    print(f"[d={d}] done in {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------------------------------------ analysis
def signature(folder, d, run):
    import codol_compare as cc
    if folder == LIB_SIG:
        return dict(np.load(folder / f"{run}.npz"))
    src, dst = delay_dir(d) / f"{run}.npz", folder / f"{run}.npz"
    if dst.exists() and dst.stat().st_mtime > src.stat().st_mtime:
        return dict(np.load(dst))
    sig = cc.compute_signatures(np.load(src))
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dst, **sig)
    return sig


def nearest_idx(D, i, cand, mask):
    c = [j for j in cand if j != i and mask[i, j]]
    return c[int(np.argmin(D[i, c]))]


# Delay alignment (cross-delay tests only). The filter and push signatures are taken against the true plant state, so a
# network that reads the state d steps late has its sensory-driven command response shifted d steps later. Aligned
# distance for a pair (delays da, db): filter kernel lags da.. vs db.. on the common window K_CTRL - max(da, db); push
# command part shifted the same way (window RESP - max(da, db)); push hand part not shifted (it starts with the passive,
# undelayed mechanics of the arm), full window. Both distances are exp5 d_euclid, as for the unaligned measures.
ALIGNED = ("filter_aligned", "push_aligned", "push_cmd_aligned")
N_PUSH, DH, DU = 2 * 8 * 8, 2, 6


def aligned_distance(m, a, b, da, db):
    import exp5_discrimination as e5
    import codol_measure as cm
    if m == "filter_aligned":
        fa, fb = a["fb_filter|0"], b["fb_filter|0"]
        L = fa.shape[0] - max(da, db)
        return e5.d_euclid(fa[da:da + L], fb[db:db + L])
    R = cm.RESP
    L = R - max(da, db)
    ca = a["push"].reshape(N_PUSH, (DH + DU) * R)
    cb = b["push"].reshape(N_PUSH, (DH + DU) * R)
    ua, ub = ca[:, DH * R:].reshape(N_PUSH, R, DU), cb[:, DH * R:].reshape(N_PUSH, R, DU)
    ua, ub = ua[:, da:da + L], ub[:, db:db + L]
    if m == "push_cmd_aligned":
        return e5.d_euclid(ua, ub)
    if m == "push_aligned":
        return e5.d_euclid(np.concatenate([ca[:, :DH * R].ravel(), ua.ravel()]),
                           np.concatenate([cb[:, :DH * R].ravel(), ub.ravel()]))
    raise KeyError(m)


def recording_json(d, run):
    """Recording features: the round's own recordings, or the library recording (results/motornet/codol)."""
    p = delay_dir(d) / f"{run}.json"
    if not p.exists():
        p = ROOT / "results/motornet/codol" / f"{run}.json"
    return json.loads(p.read_text())


def performance_matching():
    """Per delay and learner: median [range] of test reward (codol_eval.json, 256 test reaches), hold co-contraction,
    hold activation and peak speed (recording JSON). Matched if |reward median diff| <= 0.1, co-contraction ratio
    <= 1.5 and peak-speed difference <= 5 % (of the smaller median)."""
    out = {}
    for _, lr, d, cell, seeds, _ in GROUPS:
        rows = []
        for s in seeds:
            run = run_name(cell, s)
            ev = json.loads((CKPT / run / "codol_eval.json").read_text())
            rj = recording_json(d, run)
            rows.append(dict(reward=ev["episode_reward"], cocontraction_hold=rj["cocontraction_hold"],
                             u_hold=rj["u_hold"], peak_speed_cm_s=rj["peak_speed_cm_s"]))
        out.setdefault(f"{10 * d} ms", {})[lr] = {"cell": cell, **{
            k: {"median": float(np.median([r[k] for r in rows])), "range": [float(min(r[k] for r in rows)),
                                                                          float(max(r[k] for r in rows))]}
            for k in rows[0]}}
    for dk, v in out.items():
        sl, rl = v["sl"], v["rl"]
        dr = abs(sl["reward"]["median"] - rl["reward"]["median"])
        cc = max(sl["cocontraction_hold"]["median"], rl["cocontraction_hold"]["median"]) / min(
            sl["cocontraction_hold"]["median"], rl["cocontraction_hold"]["median"])
        ps = abs(sl["peak_speed_cm_s"]["median"] - rl["peak_speed_cm_s"]["median"]) / min(
            sl["peak_speed_cm_s"]["median"], rl["peak_speed_cm_s"]["median"])
        v["reward_diff"], v["cocontraction_ratio"], v["peak_speed_diff_pct"] = dr, cc, 100 * ps
        v["matched"] = bool(dr <= 0.1 and cc <= 1.5 and ps <= 0.05)
        print(f"match {dk}: reward SL {sl['reward']['median']:.3f} RL {rl['reward']['median']:.3f} (diff {dr:.3f}) | "
              f"cocontraction SL {sl['cocontraction_hold']['median']:.4f} RL {rl['cocontraction_hold']['median']:.4f} "
              f"(x{cc:.2f}) | u_hold SL {sl['u_hold']['median']:.4f} RL {rl['u_hold']['median']:.4f} | peak speed SL "
              f"{sl['peak_speed_cm_s']['median']:.0f} RL {rl['peak_speed_cm_s']['median']:.0f} ({100 * ps:.1f} %) -> "
              f"{'matched' if v['matched'] else 'NOT matched'}", flush=True)
    return out


def new_vs_fig2_nodelay(sigs_new, runs_new, lrn_new):
    """Each new no-delay network (round's own SL 0 / RL 0 groups): nearest among the Figure 2 no-delay networks
    (codol-sl, codol seeds 0-7; saved library signatures), correct if same learner."""
    import codol_compare as cc
    import analyze_exp36 as a36
    import exp5_discrimination as e5
    import codol_measure as cm
    from exp53_push_split import split_push
    lib = [(lr, run_name(c, s)) for lr, c in (("sl", "codol-sl"), ("rl", "codol")) for s in range(8)]
    lsig = [dict(np.load(LIB_SIG / f"{r}.npz")) for _, r in lib]
    for x in lsig:
        x["push_hand"], x["push_cmd"] = split_push(x["push"], cm.RESP)
    out = {}
    for fk in list(CORE) + list(SPLIT):
        m = CORE.get(fk, fk)
        per, by = [], {"sl": 0, "rl": 0}
        for a, run, lr in zip(sigs_new, runs_new, lrn_new):
            dd = [e5.d_euclid(a[m], b[m]) if m in SPLIT else cc.distance(m, a, b, 0, 0) for b in lsig]
            j = int(np.argmin(dd))
            ok = lib[j][0] == lr
            by[lr] += ok
            per.append({"run": run, "nearest": lib[j][1], "nearest_dist": float(dd[j]), "correct": bool(ok)})
        k, n = sum(p["correct"] for p in per), len(per)
        out[fk] = {"correct": k, "n": n, "pct": 100 * k / n,
                   "ci95_pct": [100 * x for x in a36.clopper_pearson(k, n)],
                   "sl_correct": by["sl"], "rl_correct": by["rl"], "per_network": per}
        print(f"new no-delay vs Fig 2 no-delay {fk:9s} {k}/{n} (SL {by['sl']}/8, RL {by['rl']}/8) CI "
              f"[{out[fk]['ci95_pct'][0]:.0f}, {out[fk]['ci95_pct'][1]:.0f}]", flush=True)
    return out


def analyze():
    import codol_compare as cc
    import analyze_exp36 as a36
    import exp5_discrimination as e5
    from exp53_push_split import split_push
    import codol_measure as cm
    print(json.dumps(dict(stage="exp55 analyze", host=platform.node(), python=platform.python_version())), flush=True)
    nets = [(g, lr, d, run_name(cell, s), s) for g, lr, d, cell, seeds, _ in GROUPS for s in seeds]
    folder = {g[0]: (g[5], g[2]) for g in GROUPS}
    t0 = time.time()
    sigs = [signature(folder[g][0], folder[g][1], run) for g, _, _, run, _ in nets]
    for s in sigs:
        s["push_hand"], s["push_cmd"] = split_push(s["push"], cm.RESP)
    print(f"signatures {time.time() - t0:.0f} s", flush=True)
    lab = np.array([n[0] for n in nets])
    lrn = np.array([n[1] for n in nets])
    seed = np.array([n[4] for n in nets])
    N = len(nets)
    idx = {g: np.where(lab == g)[0] for g in GN}
    mask = seed[:, None] != seed[None, :]                       # allowed pairs: different starting weights

    def cp(k, n):
        return [100 * x for x in a36.clopper_pearson(k, n)]

    def dist(m, a, b):
        return e5.d_euclid(a[m], b[m]) if m in SPLIT else cc.distance(m, a, b, 0, 0)

    def loo(D, groups):
        """Leave-one-out among the networks of `groups` (candidates = the same networks)."""
        pool = np.concatenate([idx[g] for g in groups])
        out, k_all = {}, 0
        for g in groups:
            per = []
            for i in idx[g]:
                j = nearest_idx(D, i, pool, mask)
                per.append({"run": nets[i][3], "nearest": nets[j][3], "nearest_group": str(lab[j]),
                            "nearest_dist": float(D[i, j]), "correct": bool(lrn[j] == lrn[i])})
            k = sum(p["correct"] for p in per)
            k_all += k
            out[g] = {"correct": k, "n": len(per), "pct": 100 * k / len(per), "ci95_pct": cp(k, len(per)),
                      "nearest_group_counts": {h: sum(p["nearest_group"] == h for p in per) for h in groups},
                      "per_network": per}
        n = sum(len(idx[g]) for g in groups)
        out["all"] = {"correct": k_all, "n": n, "pct": 100 * k_all / n, "ci95_pct": cp(k_all, n)}
        return out

    def test(D, tests, cands, target):
        out = {}
        cidx = np.concatenate([idx[g] for g in cands])
        for tg in tests:
            per = []
            for i in idx[tg]:
                j = nearest_idx(D, i, cidx, mask)
                md = {g: float(np.median([D[i, x] for x in idx[g] if mask[i, x]])) for g in cands}
                per.append({"run": nets[i][3], "nearest": nets[j][3], "nearest_group": str(lab[j]),
                            "nearest_dist": float(D[i, j]), "correct": bool(lab[j] == target), "median_to": md})
            k = sum(p["correct"] for p in per)
            out[tg] = {"correct": k, "n": len(per), "pct": 100 * k / len(per), "ci95_pct": cp(k, len(per)),
                       "nearest_group_counts": {g: sum(p["nearest_group"] == g for p in per) for g in cands},
                       "group_level_pooled_pair_median": {
                           g: float(np.median([D[i, x] for i in idx[tg] for x in idx[g] if mask[i, x]]))
                           for g in cands},
                       "per_network": per}
        return out

    def medians(D):
        return {ga: {gb: float(np.median([D[i, j] for i in idx[ga] for j in idx[gb]
                                          if i != j and mask[i, j] and (ga != gb or i < j)])) for gb in GN}
                for ga in GN}

    ref53 = json.loads(F_EXP53.read_text())
    runs53 = [r for g in ref53["groups"].values() for r in g]
    fig2a = json.loads(F_PERCENT.read_text())["rl_vs_sl"]
    res = {"rule": __doc__, "groups": {g: [nets[i][3] for i in idx[g]] for g in GN}, "core_keys": CORE,
           "training_check": training_check(), "measures": {}}
    SLt, RLt = [gname("sl", d) for d in DELAYS], [gname("rl", d) for d in DELAYS]
    for fk in list(CORE) + list(SPLIT):
        m = CORE.get(fk, fk)
        t0 = time.time()
        D = np.full((N, N), np.nan)
        for i in range(N):
            for j in range(i + 1, N):
                D[i, j] = D[j, i] = dist(m, sigs[i], sigs[j])
        r = {"distance_matrix": D.tolist()}
        # reproduction: the no-delay 16 x 16 block equals experiment 53's SL x1 / RL x1 block
        if fk in CORE and is_library("sl") and is_library("rl"):
            D53 = np.array(ref53["measures"][fk]["distance_matrix"])
            i0 = np.concatenate([idx["SL 0 ms"], idx["RL 0 ms"]])
            j0 = [runs53.index(nets[i][3]) for i in i0]
            blk, blk53 = D[np.ix_(i0, i0)], D53[np.ix_(j0, j0)]
            off = ~np.eye(len(i0), dtype=bool)
            r["reproduction_vs_exp53_max_abs_diff"] = float(np.max(np.abs(blk[off] - blk53[off])))
        r["test1"] = {f"{10 * d} ms": loo(D, [gname("sl", d), gname("rl", d)]) for d in (0,) + DELAYS}
        if fk in CORE:
            f = fig2a[CORE[fk]]
            r["test1"]["0 ms figure 2A (32 networks, seeds 0-15)"] = {k: f[k] for k in ("correct", "n", "pct",
                                                                                         "ci95_pct")}
        r["A"] = test(D, SLt, ["SL 0 ms", "RL 0 ms"] + RLt, "SL 0 ms")
        r["mirror"] = test(D, RLt, ["RL 0 ms", "SL 0 ms"] + SLt, "RL 0 ms")
        r["B"] = loo(D, GN)
        r["medians_6x6"] = medians(D)
        res["measures"][fk] = r
        print(f"\n=== {fk} ({m}; {time.time() - t0:.1f} s)" + (
            f" reproduction vs exp53 max |diff| {r['reproduction_vs_exp53_max_abs_diff']:.2e}" if "reproduction_vs_exp53_max_abs_diff" in r else ""),
            flush=True)
        for key, t in r["test1"].items():
            x = t["all"] if "all" in t else t
            extra = (" | " + " ".join(f"{g} {t[g]['correct']}/{t[g]['n']}" for g in t if g != "all")) if "all" in t else ""
            print(f"test1 {key:42s} {x['correct']}/{x['n']} {x['pct']:.0f} % CI [{x['ci95_pct'][0]:.0f}, "
                  f"{x['ci95_pct'][1]:.0f}]{extra}", flush=True)
        for t, tg in (("A", SLt), ("mirror", RLt)):
            for g in tg:
                x = r[t][g]
                print(f"{t:6s} {g:9s} {x['correct']}/{x['n']} {x['pct']:.0f} % CI [{x['ci95_pct'][0]:.0f}, "
                      f"{x['ci95_pct'][1]:.0f}] nearest {x['nearest_group_counts']} | group medians "
                      f"{ {k: round(v, 3) for k, v in x['group_level_pooled_pair_median'].items()} }", flush=True)
        b = r["B"]
        print("B " + " | ".join(f"{g} {b[g]['correct']}/8" for g in GN) + f" | all {b['all']['correct']}/{N} CI "
              f"[{b['all']['ci95_pct'][0]:.0f}, {b['all']['ci95_pct'][1]:.0f}]", flush=True)
        print("medians 6x6 (rows/cols " + ", ".join(GN) + ")", flush=True)
        for ga in GN:
            print(f"  {ga:9s} " + " ".join(f"{r['medians_6x6'][ga][gb]:.3f}" for gb in GN), flush=True)
    # delay-aligned filter / push (cross-delay tests A, mirror, pooled B only; test 1 stays unaligned)
    dl = np.array([n[2] for n in nets])
    f0 = np.array(sigs[0]["fb_filter|0"])
    res["filter_first_lags_rms_by_delay"] = {   # sanity: a delayed network's kernel should be ~0 for lags < d
        f"{10 * d} ms": [float(np.sqrt(np.mean(np.stack([sigs[i]["fb_filter|0"][k] for i in range(N)
                                                         if dl[i] == d]) ** 2))) for k in range(f0.shape[0])]
        for d in sorted(set(dl.tolist()))}
    for d, v in res["filter_first_lags_rms_by_delay"].items():
        print(f"filter kernel RMS per lag, {d}: " + " ".join(f"{x:.3g}" for x in v), flush=True)
    for fk in ALIGNED:
        D = np.full((N, N), np.nan)
        for i in range(N):
            for j in range(i + 1, N):
                D[i, j] = D[j, i] = aligned_distance(fk, sigs[i], sigs[j], int(dl[i]), int(dl[j]))
        r = {"distance_matrix": D.tolist(), "A": test(D, SLt, ["SL 0 ms", "RL 0 ms"] + RLt, "SL 0 ms"),
             "mirror": test(D, RLt, ["RL 0 ms", "SL 0 ms"] + SLt, "RL 0 ms"), "B": loo(D, GN),
             "medians_6x6": medians(D)}
        res["measures"][fk] = r
        print(f"\n=== {fk} (delay-aligned; cross-delay tests only)", flush=True)
        for t, tg in (("A", SLt), ("mirror", RLt)):
            for g in tg:
                x = r[t][g]
                print(f"{t:6s} {g:9s} {x['correct']}/{x['n']} {x['pct']:.0f} % CI [{x['ci95_pct'][0]:.0f}, "
                      f"{x['ci95_pct'][1]:.0f}] nearest {x['nearest_group_counts']}", flush=True)
        b = r["B"]
        print("B " + " | ".join(f"{g} {b[g]['correct']}/8" for g in GN) + f" | all {b['all']['correct']}/{N} CI "
              f"[{b['all']['ci95_pct'][0]:.0f}, {b['all']['ci95_pct'][1]:.0f}]", flush=True)
    res["alignment_rule"] = ("filter: lags d_a.. vs d_b.. on the common window K_CTRL - max(d_a, d_b); push command "
                             "part shifted the same way (window RESP - max); push hand part unshifted, full window; "
                             "applied to every pair in A, mirror, B (also same-delay pairs, which are then truncated)")
    res["performance_matching"] = performance_matching()
    if not (is_library("sl") and is_library("rl")):
        new0 = [i for i in range(N) if dl[i] == 0]
        res["new_nodelay_vs_fig2_nodelay"] = new_vs_fig2_nodelay([sigs[i] for i in new0], [nets[i][3] for i in new0],
                                                                 [str(lrn[i]) for i in new0])
    # per-network recording features of the delayed networks
    keep = ("ended", "episode_reward", "eval_episode_reward", "eval_reward_diff", "repeat_max_abs", "t_enter_ms",
            "final_dist_cm", "push_start_disp_cm", "push_hold_disp_cm", "co_ended", "delay_steps")
    res["per_network_recording"] = {
        nets[i][3]: {k: json.loads((delay_dir(nets[i][2]) / f"{nets[i][3]}.json").read_text()).get(k) for k in keep}
        for i in range(N) if folder[nets[i][0]][0] != LIB_SIG}
    res["round"] = {k: v for k, v in CFG.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / CFG["summary"]).write_text(json.dumps(res, indent=1, default=float))
    print("wrote", OUT / CFG["summary"], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("check", "measure", "analyze"))
    ap.add_argument("--delay", type=int)
    ap.add_argument("--round", default="r1", choices=sorted(ROUNDS))
    ap.add_argument("--learners", default="sl,rl", help="measure: record only these groups (e.g. sl)")
    a = ap.parse_args()
    configure(a.round)
    if a.stage == "measure":
        assert a.delay in DELAYS or (a.delay == 0 and cells(0)), a.delay
        measure(a.delay, tuple(a.learners.split(",")))
    elif a.stage == "check":
        training_check()
    else:
        analyze()


if __name__ == "__main__":
    main()
