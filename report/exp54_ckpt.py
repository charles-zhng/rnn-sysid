"""exp_54 (PRELIMINARY, 2 seeds per cell): data for Fig 6 (report/paper_figs/fig6_equal_settings.py).

Stage gpu: record the pilot networks at checkpoints about every 6e9 env steps (TARGETS; the saved checkpoint nearest
each target, the same steps for both seeds; the final networks are the existing recordings in
results/motornet/exp54/measure). Same pipeline as report/codol_ladder_checkpoints.py stage_gpu: a run folder
results/motornet/exp54/ckpt/runs/<run> with symlinks (config.json, params_init.pkl, params_final.pkl -> checkpoint),
test evaluation on the 256 fixed reaches (scripts/codol_pilot_eval.py) -> <run>/codol_eval.json, then
scripts/codol_measure.network -> results/motornet/exp54/ckpt/<run>.{npz,json}.

Stage cpu: signatures (report/codol_compare.compute_signatures, cached in <folder>/sig) and positions between the
supervised set `codol-sl` (16 networks) and the RL set `codol` (16 networks), with the rule of report/codol_ladder.py
(and Fig 3B):
  set-level   pos = d_S / (d_S + d_R), d_S / d_R = median over all pairs (pilot network, reference network) of
              different seeds; with 2 pilot networks that is 2 x 15 pairs each
  per network the same rule restricted to one network's 15 + 15 pairs
  rescaled    (pos - pos_sup) / (pos_rl - pos_sup), where pos_sup / pos_rl are the reference sets' own positions
              (codol_ladder.py: pos_sup = med(sup-sup) / (med(sup-sup) + med(RL-sup)), pos_rl = med(RL-sup) /
              (med(RL-sup) + med(RL-RL))), read from results/motornet/codol/ladder_project.json
Measures (codol_compare keys): fb_filter, push, geometry, DSA (final networks); DSA only along training.
Check: the "+ critic, short rollouts" row of Fig 3B (codol-fs0.2-a2c, 16 networks) is recomputed from its cached
signatures with this code and must equal ladder_project.json rung 3 (asserted, rtol 1e-9) for all four measures.

Writes results/motornet/exp54/fig6_positions.json.
    python report/exp54_ckpt.py --stage gpu [--cells a,b]
    python report/exp54_ckpt.py --stage cpu
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "report"))
import codol_ladder as cl  # noqa: E402  (puts report/, experiments/, scripts/ on the path)
import codol_ladder_checkpoints as clc  # noqa: E402
from codol_ladder import c2, cc  # noqa: E402

OUT = ROOT / "results/motornet/exp54"
MEAS = OUT / "measure"            # final networks (measured by scripts/codol_measure.py)
WORK = OUT / "ckpt"               # checkpoints (this script)
RUNS = WORK / "runs"
OUT_JSON = OUT / "fig6_positions.json"
SEEDS = (0, 1)
CELLS = {  # cell -> (rung, env steps per checkpoint unit)
    "codol-fs0.2-pglin-eq48e9": (1, 524_000),
    "codol-fs0.2-pgcritic-eq48e9": (2, 524_000),
    "codol-fs0.2-a2c-eq48e9": (3, 1),
    "codol-fs0.2-noclip-eq48e9": (4, 1),
    "codol-fs0.2-eq48e9": (5, 1),
}
TARGETS = (6e9, 12e9, 18e9, 24e9, 30e9, 36e9, 42e9)   # env steps; the final networks (48e9) are added
MEASURES = ("fb_filter", "push", "geometry", "DSA")
CHECK_CELL, CHECK_RUNG = "codol-fs0.2-a2c", "3"


def plan(cell):
    """[(step, env steps, tag)] for TARGETS, the same saved steps for both seeds, then (total, env steps, None)."""
    unit = CELLS[cell][1]
    per_seed = []
    for s in SEEDS:
        d = cl.CK / cc.run_name(cell, s)
        total = clc.total_units(d)
        fr = tuple(t / (total * unit) for t in TARGETS)
        per_seed.append((total, clc.pick_checkpoints([p.name for p in d.glob("params_step_*.pkl")], total, fr)))
    assert all(p == per_seed[0] for p in per_seed), cell
    total, steps = per_seed[0]
    assert len(steps) == len(TARGETS), (cell, steps)
    return [(st, st * unit, clc.tag(cell, st)) for st in steps] + [(total, total * unit, None)]


def make_run(cell, step, seed):
    src = cl.CK / cc.run_name(cell, seed)
    dst = RUNS / cc.run_name(clc.tag(cell, step), seed)
    dst.mkdir(parents=True, exist_ok=True)
    for name, target in (("config.json", "config.json"), ("params_init.pkl", "params_init.pkl"),
                         ("params_final.pkl", f"params_step_{step}.pkl")):
        link = dst / name
        assert (src / target).exists(), src / target
        if not link.is_symlink():
            link.symlink_to(src / target)
        assert link.resolve() == (src / target).resolve()
    return dst


def stage_gpu(cells):
    import jax
    import codol_measure as cm
    import codol_pilot_eval as pe
    from rnn_sysid import mn_env
    cm.CKPT = RUNS
    WORK.mkdir(parents=True, exist_ok=True)
    pl = {c: plan(c) for c in cells}
    print(json.dumps(dict(stage="gpu", plan={c: [(s, e) for s, e, _ in v] for c, v in pl.items()},
                          jax=jax.__version__, devices=[str(d) for d in jax.devices()],
                          matmul_precision=str(jax.config.jax_default_matmul_precision),
                          slurm_job=os.environ.get("SLURM_JOB_ID"))), flush=True)
    forces, base, _ = cm.build_trials()
    runners = {}
    for cell, pts in pl.items():
        for step, env_steps, tg in pts:
            if tg is None:
                continue
            for seed in SEEDS:
                t0 = time.time()
                if (WORK / f"{cc.run_name(tg, seed)}.json").exists():
                    print("exists", tg, seed, flush=True)
                    continue
                d = make_run(cell, step, seed)
                (norm, pol, _), nets, env, _ = mn_env.load_checkpoint(d)
                ev = pe.measures(pe.rollout(env, nets, norm, pol))
                ev.update(run=d.name, source_cell=cell, source_file=f"params_step_{step}.pkl", step=step,
                          env_steps=env_steps)
                (d / "codol_eval.json").write_text(json.dumps(ev, indent=2))
                if cell in runners:
                    runners[tg] = runners[cell]
                r = cm.network(tg, seed, runners, forces, base, WORK)
                runners.setdefault(cell, runners[tg])
                (WORK / f"{r['run']}.json").write_text(json.dumps(r, indent=1))
                print(f"{d.name}: eval reward {ev['episode_reward']:.4f} ended {ev['ended']:.3f} | measure reward "
                      f"{r['episode_reward']:.4f} (diff {r['eval_reward_diff']:.1e}) | {time.time() - t0:.1f} s",
                      flush=True)


# ---------------------------------------------------------------------------------------------- cpu stage
def signatures(run_tag, folder):
    """16-long list (cl.SEEDS order) with the pilot seeds' signatures and None elsewhere (c2.cross skips None)."""
    res, sig = cc.RES, cc.SIG
    cc.RES, cc.SIG = folder, folder / "sig"
    try:
        return [cc.load_signatures(cc.run_name(run_tag, s)) if s in SEEDS else None for s in cl.SEEDS]
    finally:
        cc.RES, cc.SIG = res, sig


def set_pos(Ms, Mr):
    dS, dR = np.median(c2.vals(Ms, False)), np.median(c2.vals(Mr, False))
    return float(dS / (dS + dR))


def positions(sig, refs, ends, measures):
    out = {}
    for m in measures:
        Ms, Mr = c2.cross(sig, refs["sl"], m, False), c2.cross(sig, refs["rl"], m, False)
        lo, hi = ends[m]
        raw = set_pos(Ms, Mr)
        pn = []
        for s in SEEDS:   # same rule restricted to one network's row
            keep = np.zeros_like(Ms, bool)
            keep[s] = True
            pn.append(set_pos(np.where(keep, Ms, np.nan), np.where(keep, Mr, np.nan)))
        out[m] = dict(set_level_raw=raw, set_level=(raw - lo) / (hi - lo), per_network_raw=pn,
                      per_network=[(x - lo) / (hi - lo) for x in pn], seeds=list(SEEDS),
                      n_pairs_to_supervised=int(c2.vals(Ms, False).size), n_pairs_to_rl=int(c2.vals(Mr, False).size),
                      median_d_supervised=float(np.median(c2.vals(Ms, False))),
                      median_d_rl=float(np.median(c2.vals(Mr, False))))
    return out


def curve_reward(cell, seed, step):
    p = cl.CK / cc.run_name(cell, seed) / "codol_ckpt_curve.json"
    rows = {r["update"]: r["episode_reward"] for r in json.loads(p.read_text())}
    return rows.get(step)


def stage_cpu():
    ladder = json.loads((cl.RES / "ladder_project.json").read_text())
    ends = {m: (ladder["position"][m]["supervised"], ladder["position"][m]["RL"]) for m in MEASURES}
    refs = {"sl": [cc.load_signatures(cc.run_name("codol-sl", s)) for s in cl.SEEDS],
            "rl": [cc.load_signatures(cc.run_name("codol", s)) for s in cl.SEEDS]}
    # check: recompute one Fig 3B row (16 networks) and match the saved position
    sig = [cc.load_signatures(cc.run_name(CHECK_CELL, s)) for s in cl.SEEDS]
    assert ladder["rungs"][CHECK_RUNG]["cell"] == CHECK_CELL
    check = {}
    for m in MEASURES:
        here = set_pos(c2.cross(sig, refs["sl"], m, False), c2.cross(sig, refs["rl"], m, False))
        saved = ladder["position"][m][CHECK_RUNG]
        check[m] = dict(recomputed_raw=here, saved_raw=saved, recomputed=(here - ends[m][0]) / (ends[m][1] - ends[m][0]))
        print(f"check {CHECK_CELL} {m}: recomputed {here:.12f} saved {saved:.12f}", flush=True)
        assert np.isclose(here, saved, rtol=1e-9), (m, here, saved)
    out = {"preliminary": "2 networks (seeds 0, 1) per pilot learner; no intervals",
           "rules": __doc__, "measures": list(MEASURES),
           "ends_raw": {m: {"supervised": e[0], "RL": e[1], "source": "results/motornet/codol/ladder_project.json"}
                        for m, e in ends.items()},
           "check_fig3B_row": dict(cell=CHECK_CELL, ladder_rung=CHECK_RUNG, measures=check),
           "final": {}, "along_training": {}}
    for cell in CELLS:
        t0 = time.time()
        pos = positions(signatures(cell, MEAS), refs, ends, MEASURES)
        rew = [json.loads((cl.CK / cc.run_name(cell, s) / "codol_eval.json").read_text())["episode_reward"]
               for s in SEEDS]
        out["final"][cell] = dict(rung=CELLS[cell][0], position=pos, reward_per_seed=rew)
        print(f"final {cell}: " + " | ".join(f"{m} {pos[m]['set_level']:.3f} {np.round(pos[m]['per_network'], 3)}"
                                             for m in MEASURES) + f" ({time.time() - t0:.0f} s)", flush=True)
        pts = []
        for step, env_steps, tg in plan(cell):
            if tg is None:
                p = pos["DSA"]
                ev_rew, cur = rew, [None, None]
                src = "final networks, results/motornet/exp54/measure; reward from <run>/codol_eval.json"
            else:
                p = positions(signatures(tg, WORK), refs, ends, ("DSA",))["DSA"]
                ev_rew = [json.loads((RUNS / cc.run_name(tg, s) / "codol_eval.json").read_text())["episode_reward"]
                          for s in SEEDS]
                cur = [curve_reward(cell, s, step) for s in SEEDS]
                src = "results/motornet/exp54/ckpt; reward from ckpt/runs/<run>/codol_eval.json"
            pts.append(dict(step=step, env_steps=env_steps, run_tag=tg or cell, dsa=p,
                            reward_per_seed=ev_rew, reward_median=float(np.median(ev_rew)),
                            reward_per_seed_ckpt_curve=cur, source=src))
            print(f"  {cell} {env_steps / 1e9:5.2f}e9: DSA {p['set_level']:.3f} {np.round(p['per_network'], 3)} "
                  f"reward {np.round(ev_rew, 3)} (curve {cur})", flush=True)
        out["along_training"][cell] = dict(rung=CELLS[cell][0], env_steps_per_unit=CELLS[cell][1], points=pts)
    OUT_JSON.write_text(json.dumps(out, indent=1, default=float))
    print("wrote", OUT_JSON, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("gpu", "cpu", "plan"), required=True)
    ap.add_argument("--cells", default=",".join(CELLS))
    a = ap.parse_args()
    if a.stage == "plan":
        for c in a.cells.replace(":", ",").split(","):
            print(c, [(s, round(e / 1e9, 3)) for s, e, _ in plan(c)])
    elif a.stage == "gpu":
        stage_gpu(a.cells.replace(":", ",").split(","))
    else:
        stage_cpu()


if __name__ == "__main__":
    main()
