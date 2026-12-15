"""Experiment 56: Figure 2's task 2 tests (A: RL vs supervised on the training arm; B: experiment 53's heavier-arm test)
redone with performance-matched networks: RL `codol-ent4x` (Figure 2 RL recipe, entropy schedule x4) and supervised
`codol-u60k-sl` (Figure 2 supervised recipe, 60k updates), and on the x1.5 / x2 arms `codol-m<s>-ent4x` /
`codol-m<s>-u60k-sl`. Exploratory. Saved recordings / signatures are read, never overwritten; new recordings and
signatures go to results/motornet/exp56/x<s>/.

Rules (unchanged from Figure 2): signatures report/codol_compare.py::compute_signatures, distances codol_compare.distance
(feedback filter on force-noise recording 0); every network is assigned to the learner of its nearest network,
excluding networks trained from the same starting weights (same seed); Clopper-Pearson 95 %.
  A       leave-one-out among the networks of one SL set and one RL set (x1); correct if the nearest has the same learner
  B       experiment 53: SL x1.5 / x2 test networks, candidates SL x1 + RL x1 + RL x1.5 + RL x2, correct if nearest is
          SL x1 (test "A"); mirror for RL (test "mirror"); pooled leave-one-out over all 48 (test "pooled")
  perf    test reward, % reaches completed, 80 % ckpt -> end (codol_eval.json, 256 test reaches) and hold
          co-contraction, hold activation, peak speed (recording JSON) per group; matched if reward medians within
          0.1, co-contraction ratio <= 1.5, peak speed within 5 % (of the smaller median)

    python scripts/exp56_fig2_retrained.py measure --cell codol-ent4x --seeds 108-115 --scale 1
    python scripts/exp56_fig2_retrained.py analyze          -> results/motornet/exp56/summary.json
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for sub in ("scripts", "report", "experiments"):
    sys.path.insert(0, str(ROOT / sub))
RES = ROOT / "results/motornet"
OUT = RES / "exp56"
CKPT = ROOT / "checkpoints/motornet/2link_muscle_mn/codol_reach"
CORE = {"filter": "fb_filter", "push": "push", "activity": "geometry", "dsa": "DSA"}
# read-only folders with existing recordings (<run>.json / .npz) and signatures (sig/<run>.npz)
READ_ONLY = [RES / "codol", RES / "exp55/r2/d0", RES / "exp53/scale1.5", RES / "exp53/scale2"]
F_PERCENT = RES / "codol/percent_project.json"
F_EXP53 = RES / "exp53/body_vs_learner.json"

S0_7, S0_15, N100, N108 = list(range(8)), list(range(16)), list(range(100, 108)), list(range(108, 116))
FIG2_RL, FIG2_SL, NEW_RL, NEW_SL = "codol", "codol-sl", "codol-ent4x", "codol-u60k-sl"


def heavy(s, learner, new):
    return f"codol-m{s}" + (("-ent4x" if learner == "rl" else "-u60k-sl") if new else ("" if learner == "rl" else "-sl"))


def run_name(cell, seed):
    return f"2link_muscle_mn__gru64__{cell}__s{seed}"


def own_dir(scale):
    return OUT / f"x{scale:g}"


def locate(run):
    """Folder holding this run's recording (the read-only folders first, then exp56)."""
    for d in READ_ONLY + [OUT / "x1", OUT / "x1.5", OUT / "x2"]:
        if (d / f"{run}.json").exists():
            return d
    return None


def available(cell, seeds):
    return all(locate(run_name(cell, s)) is not None for s in seeds)


# ------------------------------------------------------------------------------------------------ measure
def measure(cell, seeds, scale):
    import jax
    import codol_measure as cm
    from rnn_sysid import mn_codol, mn_env
    out = own_dir(scale)
    out.mkdir(parents=True, exist_ok=True)
    want = mn_codol.CodolReachEnv(arm=mn_codol.scaled_arm(scale) if scale != 1 else None).arm
    print(json.dumps(dict(stage="exp56 measure", cell=cell, seeds=seeds, scale=scale, out=str(out),
                          jax=jax.__version__, devices=[str(d) for d in jax.devices()],
                          matmul_precision=str(jax.config.jax_default_matmul_precision),
                          host=platform.node(), slurm_job=os.environ.get("SLURM_JOB_ID"))), flush=True)
    forces, base, _ = cm.build_trials()
    runners, t0 = {}, time.time()
    for seed in seeds:
        env = mn_env.load_checkpoint(CKPT / run_name(cell, seed))[2]
        assert env.arm == want and getattr(env, "delay", 0) == 0, (run_name(cell, seed), env.arm)
        r = cm.network(cell, seed, runners, forces, base, out)
        r.update(arm_scale=scale, arm_m1=want.m1, arm_m2=want.m2, arm_i1=want.i1, arm_i2=want.i2)
        (out / f"{r['run']}.json").write_text(json.dumps(r, indent=1))
        print(f"[x{scale:g}] {r['run']}: {r['time_s']:.1f} s | ended {r['ended']:.3f} reward {r['episode_reward']:.4f}"
              f" (eval {r['eval_episode_reward']:.4f}, diff {r['eval_reward_diff']:.1e}) | repeat "
              f"{r['repeat_max_abs']:.1e} | cocontraction_hold {r['cocontraction_hold']:.4f}", flush=True)
    print(f"done in {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------------------------------------ analysis helpers
_SIG = {}


def signature(run):
    """Saved signature (folder/sig/<run>.npz); for exp56 recordings computed once and cached there."""
    if run in _SIG:
        return _SIG[run]
    d = locate(run)
    p = d / "sig" / f"{run}.npz"
    if not p.exists():
        assert str(d).startswith(str(OUT)), f"no saved signature for {run} in read-only {d}"
        import codol_compare as cc
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(p, **cc.compute_signatures(np.load(d / f"{run}.npz")))
    _SIG[run] = dict(np.load(p))
    return _SIG[run]


def cp(k, n):
    import analyze_exp36 as a36
    return [100 * x for x in a36.clopper_pearson(k, n)]


def distance_matrices(nets):
    import codol_compare as cc
    sigs = [signature(n["run"]) for n in nets]
    out = {}
    for fk, m in CORE.items():
        D = np.full((len(nets), len(nets)), np.nan)
        for i in range(len(nets)):
            for j in range(i + 1, len(nets)):
                D[i, j] = D[j, i] = cc.distance(m, sigs[i], sigs[j], 0, 0)
        out[fk] = D
    return out


def build(groups):
    """groups: [(name, learner, cell, seeds)] -> list of network dicts."""
    return [dict(group=g, learner=lr, cell=c, seed=s, run=run_name(c, s)) for g, lr, c, ss in groups for s in ss]


def nearest(D, i, cand, seeds):
    c = [j for j in cand if j != i and seeds[j] != seeds[i]]
    return c[int(np.argmin(D[i, c]))]


def loo(D, nets, members=None):
    """Leave-one-out among `members` (default all): correct if the nearest has the same learner."""
    members = list(range(len(nets))) if members is None else members
    seeds = [n["seed"] for n in nets]
    per, by = [], {}
    for i in members:
        j = nearest(D, i, members, seeds)
        ok = nets[j]["learner"] == nets[i]["learner"]
        per.append(dict(run=nets[i]["run"], group=nets[i]["group"], nearest=nets[j]["run"],
                        nearest_group=nets[j]["group"], correct=bool(ok)))
    for g in dict.fromkeys(nets[i]["group"] for i in members):
        p = [x for x in per if x["group"] == g]
        k = sum(x["correct"] for x in p)
        by[g] = dict(correct=k, n=len(p), pct=100 * k / len(p), ci95_pct=cp(k, len(p)),
                     nearest_group_counts=dict(sorted({h: sum(x["nearest_group"] == h for x in p)
                                                       for h in {x["nearest_group"] for x in p}}.items())))
    k = sum(x["correct"] for x in per)
    return dict(correct=k, n=len(per), pct=100 * k / len(per), ci95_pct=cp(k, len(per)), by_group=by, per_network=per)


def test_b(D, nets, tests, cands, target):
    seeds = [n["seed"] for n in nets]
    idx = {g: [i for i, n in enumerate(nets) if n["group"] == g] for g in {n["group"] for n in nets}}
    cidx = [i for g in cands for i in idx[g]]
    out = {}
    for tg in tests:
        per = []
        for i in idx[tg]:
            j = nearest(D, i, cidx, seeds)
            per.append(dict(run=nets[i]["run"], nearest=nets[j]["run"], nearest_group=nets[j]["group"],
                            correct=nets[j]["group"] == target))
        k = sum(p["correct"] for p in per)
        out[tg] = dict(correct=k, n=len(per), pct=100 * k / len(per), ci95_pct=cp(k, len(per)),
                       nearest_group_counts={g: sum(p["nearest_group"] == g for p in per) for g in cands},
                       per_network=per)
    return out


def init_check(nets):
    """Max |difference| of params_init between networks of the same seed (same seed = same starting weights?)."""
    import exp36_features as f36
    by_seed = {}
    for n in nets:
        by_seed.setdefault(n["seed"], []).append(n)
    out = {}
    for seed, lst in by_seed.items():
        if len(lst) < 2:
            continue
        flats = [f36.flat_params(pickle.load(open(CKPT / n["run"] / "params_init.pkl", "rb"))[1]) for n in lst]
        ref = flats[0]
        out[f"s{seed}"] = {f"{n['cell']} vs {lst[0]['cell']}": float(max(
            np.abs(f[k] - ref[k]).max() for k in ref if k in f and f[k].shape == ref[k].shape))
            for n, f in zip(lst[1:], flats[1:])}
    return out


# ------------------------------------------------------------------------------------------------ the tests
def fig2a_sets():
    sets = {"Figure 2 (codol / codol-sl, seeds 0-15)": (FIG2_SL, FIG2_RL, S0_15),
            "Figure 2, seeds 0-7": (FIG2_SL, FIG2_RL, S0_7),
            "retrained (codol-u60k-sl / codol-ent4x, seeds 100-107)": (NEW_SL, NEW_RL, N100)}
    if available(NEW_SL, N108) and available(NEW_RL, N108):
        sets["retrained, seeds 100-115"] = (NEW_SL, NEW_RL, N100 + N108)
        sets["retrained, seeds 108-115 only"] = (NEW_SL, NEW_RL, N108)
    return sets


def fig2a():
    ref = json.loads(F_PERCENT.read_text())["rl_vs_sl"]
    out = {}
    for name, (sl, rl, seeds) in fig2a_sets().items():
        nets = build([("SL x1", "sl", sl, seeds), ("RL x1", "rl", rl, seeds)])
        Ds = distance_matrices(nets)
        out[name] = {"cells": {"sl": sl, "rl": rl}, "seeds": seeds, "measures": {}}
        for fk, D in Ds.items():
            r = loo(D, nets)
            out[name]["measures"][fk] = r
            line = f"2A {name[:44]:44s} {fk:8s} {r['correct']}/{r['n']} {r['pct']:.1f} % CI " \
                   f"[{r['ci95_pct'][0]:.0f}, {r['ci95_pct'][1]:.0f}] | " + " ".join(
                       f"{g} {v['correct']}/{v['n']}" for g, v in r["by_group"].items())
            if seeds == S0_15:   # reproduction of Figure 2A (percent_project.json)
                rr = ref[CORE[fk]]
                assert (rr["correct"], rr["n"]) == (r["correct"], r["n"]), (fk, rr["correct"], r["correct"])
                line += f" | = percent_project.json {rr['correct']}/{rr['n']}"
            print(line, flush=True)
    return out


def fig2b_variants():
    v = {"original (Figure 2B)": dict(x1=(FIG2_SL, FIG2_RL, S0_7), new_heavy=False),
         "x1 retrained, x1.5 / x2 original": dict(x1=(NEW_SL, NEW_RL, N100), new_heavy=False)}
    if all(available(heavy(s, lr, True), N100) for s in ("1.5", "2") for lr in ("sl", "rl")):
        v["all groups retrained"] = dict(x1=(NEW_SL, NEW_RL, N100), new_heavy=True)
    return v


def fig2b():
    ref = json.loads(F_EXP53.read_text())["measures"]
    out = {}
    SLt, RLt = ["SL x1.5", "SL x2"], ["RL x1.5", "RL x2"]
    for name, v in fig2b_variants().items():
        sl, rl, s1 = v["x1"]
        groups = [("SL x1", "sl", sl, s1), ("RL x1", "rl", rl, s1)] + [
            (f"{lr.upper()} x{s}", lr, heavy(s, lr, v["new_heavy"]), N100) for s in ("1.5", "2") for lr in ("sl", "rl")]
        nets = build(groups)
        Ds = distance_matrices(nets)
        res = {"groups": {g: [c, ss] for g, _, c, ss in groups}, "init_check_same_seed_max_abs_diff": init_check(nets),
               "measures": {}}
        for fk, D in Ds.items():
            r = {"A": test_b(D, nets, SLt, ["SL x1", "RL x1", "RL x1.5", "RL x2"], "SL x1"),
                 "mirror": test_b(D, nets, RLt, ["RL x1", "SL x1", "SL x1.5", "SL x2"], "RL x1"),
                 "pooled": loo(D, nets)}
            k = sum(r[t][g]["correct"] for t, gs in (("A", SLt), ("mirror", RLt)) for g in gs)
            r["both_directions"] = dict(correct=k, n=32, pct=100 * k / 32, ci95_pct=cp(k, 32))
            if name.startswith("original"):  # reproduction of experiment 53
                e = ref[fk]["same_seed_excluded"]
                for t, gs in (("A", SLt), ("mirror", RLt)):
                    for g in gs:
                        assert e[t][g]["correct"] == r[t][g]["correct"], (fk, t, g)
                assert e["B"]["all"]["correct"] == r["pooled"]["correct"], fk
            res["measures"][fk] = r
            print(f"2B {name[:34]:34s} {fk:8s} " + " | ".join(
                f"{g} {r[t][g]['correct']}/8 {r[t][g]['nearest_group_counts']}" for t, gs in (("A", SLt), ("mirror", RLt))
                for g in gs) + f" | both {k}/32 | pooled {r['pooled']['correct']}/48"
                + (" | = exp53" if name.startswith("original") else ""), flush=True)
        out[name] = res
    return out


def performance():
    groups = [("SL x1 Figure 2 s0-7", FIG2_SL, S0_7), ("RL x1 Figure 2 s0-7", FIG2_RL, S0_7),
              ("SL x1 Figure 2 s0-15", FIG2_SL, S0_15), ("RL x1 Figure 2 s0-15", FIG2_RL, S0_15),
              ("SL x1 retrained s100-107", NEW_SL, N100), ("RL x1 retrained s100-107", NEW_RL, N100),
              ("SL x1 retrained s108-115", NEW_SL, N108), ("RL x1 retrained s108-115", NEW_RL, N108),
              ("SL x1 retrained s100-115", NEW_SL, N100 + N108), ("RL x1 retrained s100-115", NEW_RL, N100 + N108)]
    for s in ("1.5", "2"):
        for new in (False, True):
            for lr in ("sl", "rl"):
                groups.append((f"{lr.upper()} x{s} {'retrained' if new else 'Figure 2'}", heavy(s, lr, new), N100))
    out = {}
    keys = ("reward", "pct_reaches_completed", "plateau_ckpt_pct", "cocontraction_hold", "u_hold", "peak_speed_cm_s")
    for g, cell, seeds in groups:
        rows = []
        for s in seeds:
            run = run_name(cell, s)
            pe, d = CKPT / run / "codol_eval.json", locate(run)
            if not pe.exists() or d is None:
                break
            ev, rj = json.loads(pe.read_text()), json.loads((d / f"{run}.json").read_text())
            rows.append(dict(reward=ev["episode_reward"], pct_reaches_completed=100 * ev["ended"],
                             plateau_ckpt_pct=ev.get("plateau_ckpt_pct", np.nan),
                             cocontraction_hold=rj["cocontraction_hold"], u_hold=rj["u_hold"],
                             peak_speed_cm_s=rj["peak_speed_cm_s"], rec_reward_diff=rj["episode_reward"] -
                             ev["episode_reward"]))
        if len(rows) < len(seeds):
            continue
        out[g] = {"cell": cell, "seeds": seeds, "n": len(rows),
                  **{k: {"median": float(np.median([r[k] for r in rows])),
                         "range": [float(min(r[k] for r in rows)), float(max(r[k] for r in rows))]} for k in keys},
                  "pct_reaches_completed_mean": float(np.mean([r["pct_reaches_completed"] for r in rows])),
                  "max_abs_recording_vs_eval_reward": float(max(abs(r["rec_reward_diff"]) for r in rows))}
        o = out[g]
        print(f"perf {g:28s} reward {o['reward']['median']:.3f} [{o['reward']['range'][0]:.2f}, "
              f"{o['reward']['range'][1]:.2f}] | reaches {o['pct_reaches_completed_mean']:.1f} % (min "
              f"{o['pct_reaches_completed']['range'][0]:.1f}) | 80->end {o['plateau_ckpt_pct']['median']:+.1f} % "
              f"[{o['plateau_ckpt_pct']['range'][0]:+.1f}, {o['plateau_ckpt_pct']['range'][1]:+.1f}] | cocon "
              f"{o['cocontraction_hold']['median']:.4f} | u_hold {o['u_hold']['median']:.4f} | peak "
              f"{o['peak_speed_cm_s']['median']:.0f} | rec-eval {o['max_abs_recording_vs_eval_reward']:.1e}", flush=True)
    match = {}
    for g in out:
        if g.startswith("SL "):
            h = "RL " + g[3:]
            if h not in out:
                continue
            a, b = out[g], out[h]
            dr = abs(a["reward"]["median"] - b["reward"]["median"])
            c = [a["cocontraction_hold"]["median"], b["cocontraction_hold"]["median"]]
            p = [a["peak_speed_cm_s"]["median"], b["peak_speed_cm_s"]["median"]]
            cc_, ps = max(c) / min(c), 100 * abs(p[0] - p[1]) / min(p)
            match[g[3:]] = dict(reward_diff=dr, cocontraction_ratio_sl_over_rl=c[0] / c[1], peak_speed_diff_pct=ps,
                                matched=bool(dr <= 0.1 and cc_ <= 1.5 and ps <= 5))
            print(f"match {g[3:]:24s} reward diff {dr:.3f} | cocontraction SL/RL x{c[0] / c[1]:.2f} | peak speed "
                  f"{ps:.1f} % -> {'matched' if match[g[3:]]['matched'] else 'NOT matched'}", flush=True)
    return dict(groups=out, matching=match)


def analyze():
    print(json.dumps(dict(stage="exp56 analyze", host=platform.node(), python=platform.python_version())), flush=True)
    t0 = time.time()
    res = {"rule": __doc__, "performance": performance()}
    res["fig2a"] = fig2a()
    res["fig2b"] = fig2b()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    print(f"wrote {OUT / 'summary.json'} ({time.time() - t0:.0f} s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("measure", "analyze", "perf"))
    ap.add_argument("--cell")
    ap.add_argument("--seeds", default="100-107")
    ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args()
    if a.stage == "measure":
        lo, hi = map(int, a.seeds.split("-"))
        measure(a.cell, list(range(lo, hi + 1)), a.scale)
    elif a.stage == "perf":
        performance()
    else:
        analyze()


if __name__ == "__main__":
    main()
