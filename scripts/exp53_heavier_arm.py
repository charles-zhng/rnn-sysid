"""Experiment 53: task 2 networks TRAINED on a heavier arm (x1.5, x2: both link masses and inertias, mn_codol.scaled_arm),
recorded on their own training arm, and scored against the x1 model set (library `codol` 16 RL + `codol-sl` 16
supervised, saved x1 signatures in results/motornet/codol/sig/, read only). Exploratory.

New cells (seeds 100-107): RL `codol-m<s>`, supervised `codol-m<s>-sl` (exactly the library recipes + --arm-scale s).

Stages (thin wrapper; recording, signature and distance code imported unchanged):
  check               training check per network on its own arm, read from <run_dir>/codol_eval.json
                      (scripts/codol_pilot_eval.py + scripts/codol_plateau_ckpt.py; mn_env.load_checkpoint loads a
                      run with study.arm_scale on that arm)
  measure --scale S   scripts/codol_measure.py::network for the 16 new networks of arm S, on arm S
                      -> results/motornet/exp53/scale<S>/<run>.{npz,json}
  analyze             report/codol_compare.py::compute_signatures (cached in scale<S>/sig/); per arm and measurement:
                      nearest of the 32 library networks (no seed is shared, so nothing is excluded), correct if same
                      learner; 95 % Clopper-Pearson; median distances to the library RL and supervised sets;
                      experiment 48's test-time-swap scores for the same arms -> results/motornet/exp53/summary.json
Noise-based measure (feedback filter): force-noise recording 0 on both sides, as experiment 48 and codol_percent.py.

    python scripts/exp53_heavier_arm.py measure --scale 1.5
    python scripts/exp53_heavier_arm.py analyze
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
OUT = ROOT / "results/motornet/exp53"
LIB_SIG = ROOT / "results/motornet/codol/sig"
CKPT = ROOT / "checkpoints/motornet/2link_muscle_mn/codol_reach"
EXP48 = ROOT / "results/motornet/exp48/scores.json"
SCALES = (1.5, 2.0)
SEEDS = list(range(100, 108))
LIB = {"rl": "codol", "sl": "codol-sl"}
LIB_SEEDS = list(range(16))
# figure key -> codol_compare signature key (the four measurements of the writeup)
CORE = {"filter": "fb_filter", "push": "push", "activity": "geometry", "dsa": "DSA"}


def cells(s):
    return {"rl": f"codol-m{s:g}", "sl": f"codol-m{s:g}-sl"}


def scale_dir(s):
    return OUT / f"scale{s:g}"


def run_name(cell, seed):
    return f"2link_muscle_mn__gru64__{cell}__s{seed}"


def measure(s):
    import jax
    import codol_measure as cm
    from rnn_sysid import mn_codol, mn_env
    out = scale_dir(s)
    out.mkdir(parents=True, exist_ok=True)
    want = mn_codol.CodolReachEnv(arm=mn_codol.scaled_arm(s)).arm
    print(json.dumps(dict(stage="exp53 measure", scale=s, arm=dict(m1=want.m1, m2=want.m2, i1=want.i1, i2=want.i2),
                          out=str(out), jax=jax.__version__, devices=[str(d) for d in jax.devices()],
                          matmul_precision=str(jax.config.jax_default_matmul_precision),
                          host=platform.node(), slurm_job=os.environ.get("SLURM_JOB_ID"))), flush=True)
    forces, base, _ = cm.build_trials()
    runners, t0 = {}, time.time()
    for g, cell in cells(s).items():
        for seed in SEEDS:
            # the run must load on its own training arm (config study.arm_scale)
            arm = mn_env.load_checkpoint(CKPT / run_name(cell, seed))[2].arm
            assert arm == want, (run_name(cell, seed), arm)
            r = cm.network(cell, seed, runners, forces, base, out)
            r.update(arm_scale=s, arm_m1=arm.m1, arm_m2=arm.m2, arm_i1=arm.i1, arm_i2=arm.i2)
            (out / f"{r['run']}.json").write_text(json.dumps(r, indent=1))
            print(f"[s={s:g}] {r['run']}: {r['time_s']:.1f} s | ended {r['ended']:.3f} reward {r['episode_reward']:.4f}"
                  f" (eval {r['eval_episode_reward']:.4f}, diff {r['eval_reward_diff']:.1e}) | repeat "
                  f"{r['repeat_max_abs']:.1e} | push start {r['push_start_disp_cm']:.3f} cm hold "
                  f"{r['push_hold_disp_cm']:.3f} cm | co ended {r['co_ended']:.2f}", flush=True)
    print(f"[s={s:g}] done in {time.time() - t0:.0f} s", flush=True)


def training_check():
    """Per network: fraction of the 256 fixed test reaches that end, test reward, 80 % checkpoint -> final change."""
    out = {}
    groups = {"x1 library": dict(LIB), **{f"x{s:g}": cells(s) for s in SCALES}}
    for arm, cs in groups.items():
        out[arm] = {}
        for g, cell in cs.items():
            rows = {}
            for seed in (LIB_SEEDS if arm == "x1 library" else SEEDS):
                p = CKPT / run_name(cell, seed) / "codol_eval.json"
                if not p.exists():
                    rows[f"s{seed}"] = None
                    continue
                e = json.loads(p.read_text())
                rows[f"s{seed}"] = {k: e.get(k) for k in ("ended", "episode_reward", "ckpt80_episode_reward",
                                                          "plateau_ckpt_pct", "t_enter_ms", "final_dist_cm")}
            ok = [r for r in rows.values() if r]
            out[arm][cell] = {
                "n": len(rows), "n_evaluated": len(ok),
                "all_trials_end": sum(r["ended"] == 1.0 for r in ok),
                "end_ge_95pct": sum(r["ended"] >= 0.95 for r in ok),
                "plateau_within_2pct": sum(r.get("plateau_ckpt_pct") is not None and abs(r["plateau_ckpt_pct"]) <= 2
                                           for r in ok),
                "pass_strict": sum(r["ended"] == 1.0 and r.get("plateau_ckpt_pct") is not None
                                   and abs(r["plateau_ckpt_pct"]) <= 2 for r in ok),
                "pct_reaches_completed_mean": 100 * float(np.mean([r["ended"] for r in ok])) if ok else None,
                "pct_reaches_completed_min": 100 * float(np.min([r["ended"] for r in ok])) if ok else None,
                "reward_median": float(np.median([r["episode_reward"] for r in ok])) if ok else None,
                "reward_range": [float(np.min([r["episode_reward"] for r in ok])),
                                 float(np.max([r["episode_reward"] for r in ok]))] if ok else None,
                "plateau_pct_range": [float(np.min([r["plateau_ckpt_pct"] for r in ok])),
                                      float(np.max([r["plateau_ckpt_pct"] for r in ok]))]
                if ok and all(r.get("plateau_ckpt_pct") is not None for r in ok) else None,
                "per_network": rows}
            c = out[arm][cell]
            print(f"{arm:11s} {cell:15s} evaluated {c['n_evaluated']}/{c['n']} | all trials end {c['all_trials_end']} "
                  f"| >=95 % {c['end_ge_95pct']} | plateau {c['plateau_within_2pct']} | pass {c['pass_strict']} | "
                  f"reaches {c['pct_reaches_completed_mean']} % (min {c['pct_reaches_completed_min']}) | reward "
                  f"{c['reward_median']} {c['reward_range']} | 80->end {c['plateau_pct_range']} %", flush=True)
    return out


def test_signature(s, run):
    import codol_compare as cc
    src, dst = scale_dir(s) / f"{run}.npz", scale_dir(s) / "sig" / f"{run}.npz"
    if dst.exists() and dst.stat().st_mtime > src.stat().st_mtime:
        return dict(np.load(dst))
    sig = cc.compute_signatures(np.load(src))
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dst, **sig)
    return sig


def analyze():
    import codol_compare as cc
    import analyze_exp36 as a36
    lib_nets = [(g, k) for g in LIB for k in LIB_SEEDS]
    lib_runs = [run_name(LIB[g], k) for g, k in lib_nets]
    lib_lab = np.array([g for g, _ in lib_nets])
    cand = {r: dict(np.load(LIB_SIG / f"{r}.npz")) for r in lib_runs}
    ex48 = json.loads(EXP48.read_text())["arms"]
    res = {"rule": "test = network trained AND recorded on arm s (seeds 100-107); candidates = the 32 library networks "
                   "(codol, codol-sl, seeds 0-15) recorded on the x1 arm (results/motornet/codol/sig); nearest "
                   "candidate (no shared seeds, nothing excluded); correct = same learner; 95 % Clopper-Pearson; "
                   "chance 50 %; feedback filter: force-noise recording 0 on both sides",
           "core_keys": CORE, "training_check": training_check(), "arms": {}, "exp48_swap": {},
           "median_distances": {}, "library_x1_reference_medians": {}}
    # reference: medians between library groups on x1 (same-seed pairs excluded)
    for fk, m in CORE.items():
        D = np.array([[cc.distance(m, cand[a], cand[b], 0, 0) if i != j and i % 16 != j % 16 else np.nan
                       for j, b in enumerate(lib_runs)] for i, a in enumerate(lib_runs)])
        res["library_x1_reference_medians"][fk] = {
            f"{ga}->{gb}": float(np.nanmedian(D[np.ix_(lib_lab == ga, lib_lab == gb)])) for ga in LIB for gb in LIB}
    for s in SCALES:
        key = f"{s:g}"
        cs = cells(s)
        nets = [(g, k) for g in cs for k in SEEDS]
        runs = [run_name(cs[g], k) for g, k in nets]
        lab = [g for g, _ in nets]
        t0 = time.time()
        tst = {r: test_signature(s, r) for r in runs}
        print(f"[s={key}] signatures {time.time() - t0:.0f} s", flush=True)
        res["arms"][key], res["median_distances"][key] = {}, {}
        res["exp48_swap"][key] = {}
        for fk, m in CORE.items():
            D = np.array([[cc.distance(m, tst[a], cand[b], 0, 0) for b in lib_runs] for a in runs])
            sc = a36.score(D, lab, list(lib_lab), [k for _, k in nets], [k for _, k in lib_nets])
            j = np.array(sc["nearest"])
            sc["nearest"] = [lib_runs[i] for i in j]
            sc["nearest_label"] = [str(lib_lab[i]) for i in j]
            sc["confusion"] = {f"{t}->{a}": int(sum(1 for i in range(len(runs)) if lab[i] == t and lib_lab[j[i]] == a))
                               for t in LIB for a in LIB}
            for g in LIB:
                k = sc["confusion"][f"{g}->{g}"]
                n = sum(1 for x in lab if x == g)
                sc[f"{g}_correct"], sc[f"{g}_n"] = k, n
                sc[f"{g}_pct"], sc[f"{g}_ci95_pct"] = 100 * k / n, [100 * x for x in a36.clopper_pearson(k, n)]
            sc["networks"] = runs
            sc["distance_matrix"] = D.tolist()
            res["arms"][key][fk] = sc
            res["median_distances"][key][fk] = {
                f"new {g} -> library {gl}": float(np.median(D[np.array(lab) == g][:, lib_lab == gl]))
                for g in LIB for gl in LIB}
            e = ex48[key][fk]
            res["exp48_swap"][key][fk] = {"correct": e["correct"], "n": e["n"], "pct": e["pct"],
                                          "ci95_pct": e["ci95_pct"], "confusion": e["confusion"],
                                          "rl_pct": 100 * e["confusion"]["rl->rl"] / 16,
                                          "sl_pct": 100 * e["confusion"]["sl->sl"] / 16}
            print(f"[s={key}] {fk:9s} ({m}) {sc['correct']}/{sc['n']} {sc['pct']:.1f} % CI [{sc['ci95_pct'][0]:.0f}, "
                  f"{sc['ci95_pct'][1]:.0f}] | RL {sc['rl_correct']}/8 SL {sc['sl_correct']}/8 | confusion "
                  f"{sc['confusion']} | exp48 swap {e['correct']}/{e['n']} {e['pct']:.1f} % | medians "
                  f"{ {k: round(v, 4) for k, v in res['median_distances'][key][fk].items()} }", flush=True)
        feats = {r: json.loads((scale_dir(s) / f"{r}.json").read_text()) for r in runs}
        keep = ("ended", "episode_reward", "eval_episode_reward", "eval_reward_diff", "repeat_max_abs", "t_enter_ms",
                "final_dist_cm", "push_start_disp_cm", "push_hold_disp_cm", "co_ended", "arm_m1", "arm_i1")
        res.setdefault("per_network", {})[key] = {r: {k: feats[r].get(k) for k in keep} for r in runs}
    print("library x1 reference medians:", json.dumps(res["library_x1_reference_medians"]), flush=True)
    (OUT / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    print("wrote", OUT / "summary.json", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("check", "measure", "analyze"))
    ap.add_argument("--scale", type=float)
    a = ap.parse_args()
    if a.stage == "measure":
        assert a.scale in SCALES, a.scale
        measure(a.scale)
    elif a.stage == "check":
        training_check()
    else:
        analyze()


if __name__ == "__main__":
    main()
