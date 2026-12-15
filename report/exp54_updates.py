"""exp_54 (PRELIMINARY, 2 seeds per learner): data for report/paper_figs/fig6_updates.py -- the five equal-settings
learners of Fig 6 against the number of optimizer updates instead of environment steps.

Optimizer updates (one optimizer.update / Adam step each), from the code and each cell's config.json:
  rungs 1-2  src/rnn_sysid/train_pg.py `update`: one value_and_grad + one opt.update per batch of 1048 whole trials
             -> 1 update per batch; checkpoint unit = update (params_step_<update>.pkl), 91,680 updates in total.
  rungs 3-5  brax recurrent_ppo/train.py: training_step = one batch (num_envs 8192 x unroll 64 = 524,288 env steps);
             lax.scan over num_updates_per_batch (= update_epochs) sgd_steps, each a lax.scan over num_minibatches
             minibatch_steps, each one optimizer.update -> update_epochs x num_minibatches updates per batch:
             rung 3 (--a2c) 1 x 1 = 1, rungs 4-5 4 x 16 = 64. Checkpoint unit = env steps; 91,680 batches in total.
Updates at a checkpoint = batches done x updates per batch (asserted from config.json; env steps / 524,288 must be whole).

Stage gpu: record rungs 4-5 at extra early checkpoints (EXTRA env steps: 2e8 ... 8e8 overlap the update range of
rungs 1-3, 11,520-91,680 updates; 2e9 and 4e9 bridge to the first Fig 6 checkpoint at 6e9), with exactly the pipeline
of report/exp54_ckpt.py stage_gpu (evaluation on the 256 fixed reaches + scripts/codol_measure.network), into
results/motornet/exp54/ckpt. Existing recordings are skipped. No training.
Stage cpu: positions of all four measures (rule of report/exp54_ckpt.py = Fig 3B / Fig 6) at every checkpoint (Fig 6's
plus the extra ones) and for the final networks; the DSA positions at Fig 6's checkpoints must equal
results/motornet/exp54/fig6_positions.json (asserted). Writes results/motornet/exp54/updates_positions.json.
    python report/exp54_updates.py --stage gpu | cpu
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
import exp54_ckpt as e54  # noqa: E402  (also puts report/, experiments/, scripts/ on the path)
from exp54_ckpt import cc, cl  # noqa: E402

OUT_JSON = e54.OUT / "updates_positions.json"
EXTRA_CELLS = ("codol-fs0.2-noclip-eq48e9", "codol-fs0.2-eq48e9")
EXTRA = (200_278_016, 400_556_032, 600_834_048, 801_112_064, 2_002_780_160, 4_005_560_320)   # saved env steps
ENV_STEPS_PER_BATCH = 524_288


def updates_per_batch(cell):
    """(updates per batch, env steps per batch, source) from the cell's config.json (seed 0 and 1 must agree)."""
    out = []
    for s in e54.SEEDS:
        c = json.loads((cl.CK / cc.run_name(cell, s) / "config.json").read_text())
        if "trainer" in c:          # train_pg: one gradient step per batch of whole trials
            t = c["trainer"]
            assert t["kind"] == "policy_gradient", cell
            out.append((1, t["batch"] * t["episode_steps"], "train_pg.py: 1 opt.update per batch of "
                        f"{t['batch']} trials x {t['episode_steps']} steps"))
        else:
            p = c["ppo_kwargs"]
            spb = p["batch_size"] * p["num_minibatches"] * p["num_steps"]
            assert spb == p["num_envs"] * p["num_steps"] == c["schedule"]["env_steps_per_update"] == ENV_STEPS_PER_BATCH
            out.append((p["update_epochs"] * p["num_minibatches"], spb,
                        f"brax recurrent_ppo: update_epochs {p['update_epochs']} x num_minibatches "
                        f"{p['num_minibatches']} (minibatch {p['batch_size']} envs x {p['num_steps']} steps) per batch "
                        f"of {p['num_envs']} envs x {p['num_steps']} steps"))
    assert out[0] == out[1], cell
    return out[0]


def batches_at(cell, step):
    """Batches done at a checkpoint (train_pg: step = update index; brax: step = env steps)."""
    if e54.CELLS[cell][1] == 1:
        assert step % ENV_STEPS_PER_BATCH == 0, (cell, step)
        return step // ENV_STEPS_PER_BATCH
    return step


def stage_gpu():
    import jax
    import codol_measure as cm
    import codol_pilot_eval as pe
    from rnn_sysid import mn_env
    cm.CKPT = e54.RUNS
    print(json.dumps(dict(stage="gpu", cells=EXTRA_CELLS, env_steps=EXTRA, jax=jax.__version__,
                          devices=[str(d) for d in jax.devices()],
                          matmul_precision=str(jax.config.jax_default_matmul_precision),
                          slurm_job=os.environ.get("SLURM_JOB_ID"))), flush=True)
    forces, base, _ = cm.build_trials()
    runners = {}
    for cell in EXTRA_CELLS:
        for step in EXTRA:
            tg = e54.clc.tag(cell, step)
            for seed in e54.SEEDS:
                t0 = time.time()
                if (e54.WORK / f"{cc.run_name(tg, seed)}.json").exists():
                    print("exists", tg, seed, flush=True)
                    continue
                d = e54.make_run(cell, step, seed)
                (norm, pol, _), nets, env, _ = mn_env.load_checkpoint(d)
                ev = pe.measures(pe.rollout(env, nets, norm, pol))
                ev.update(run=d.name, source_cell=cell, source_file=f"params_step_{step}.pkl", step=step,
                          env_steps=step)
                (d / "codol_eval.json").write_text(json.dumps(ev, indent=2))
                if cell in runners:
                    runners[tg] = runners[cell]
                r = cm.network(tg, seed, runners, forces, base, e54.WORK)
                runners.setdefault(cell, runners[tg])
                (e54.WORK / f"{r['run']}.json").write_text(json.dumps(r, indent=1))
                print(f"{d.name}: eval reward {ev['episode_reward']:.4f} ended {ev['ended']:.3f} | measure reward "
                      f"{r['episode_reward']:.4f} (diff {r['eval_reward_diff']:.1e}) | {time.time() - t0:.1f} s",
                      flush=True)


def stage_cpu():
    ladder = json.loads((cl.RES / "ladder_project.json").read_text())
    ends = {m: (ladder["position"][m]["supervised"], ladder["position"][m]["RL"]) for m in e54.MEASURES}
    refs = {"sl": [cc.load_signatures(cc.run_name("codol-sl", s)) for s in cl.SEEDS],
            "rl": [cc.load_signatures(cc.run_name("codol", s)) for s in cl.SEEDS]}
    f6 = json.loads(e54.OUT_JSON.read_text())
    out = {"preliminary": "2 networks (seeds 0, 1) per learner; no intervals", "rules": __doc__,
           "position_rule": "report/exp54_ckpt.py (Fig 3B / Fig 6)", "measures": list(e54.MEASURES),
           "ends_raw": f6["ends_raw"], "learners": {}}
    for cell in e54.CELLS:
        upb, spb, src = updates_per_batch(cell)
        f6pts = {p["step"]: p for p in f6["along_training"][cell]["points"]}
        plan = [(st, tg, False) for st, _, tg in e54.plan(cell)]
        if cell in EXTRA_CELLS:
            plan = [(st, e54.clc.tag(cell, st), True) for st in EXTRA] + plan
        pts = []
        for step, tg, extra in plan:
            t0 = time.time()
            nb = batches_at(cell, step)
            if tg is None:
                sig = e54.signatures(cell, e54.MEAS)
                rew = [json.loads((cl.CK / cc.run_name(cell, s) / "codol_eval.json").read_text())["episode_reward"]
                       for s in e54.SEEDS]
            else:
                sig = e54.signatures(tg, e54.WORK)
                rew = [json.loads((e54.RUNS / cc.run_name(tg, s) / "codol_eval.json").read_text())["episode_reward"]
                       for s in e54.SEEDS]
            pos = e54.positions(sig, refs, ends, e54.MEASURES)
            if not extra:   # must reproduce Fig 6 exactly
                ref = f6pts[step]
                assert np.isclose(pos["DSA"]["set_level"], ref["dsa"]["set_level"], rtol=1e-9), (cell, step)
                assert np.allclose(pos["DSA"]["per_network"], ref["dsa"]["per_network"], rtol=1e-9), (cell, step)
                assert np.allclose(rew, ref["reward_per_seed"]), (cell, step)
            pts.append(dict(step=step, batches=int(nb), optimizer_updates=int(nb * upb),
                            env_steps=int(nb * spb),
                            extra_checkpoint=extra, run_tag=tg or cell, reward_per_seed=rew,
                            reward_median=float(np.median(rew)),
                            position={m: {k: pos[m][k] for k in ("set_level", "per_network", "set_level_raw",
                                                                 "per_network_raw")} for m in e54.MEASURES}))
            print(f"{cell:28s} batches {nb:6d} updates {nb * upb:9d} env {pts[-1]['env_steps'] / 1e9:6.2f}e9 "
                  f"{'extra' if extra else 'fig6 '} reward {np.round(rew, 2)} | " + " ".join(
                      f"{m} {pos[m]['set_level']:.2f}" for m in e54.MEASURES) + f" ({time.time() - t0:.0f} s)",
                  flush=True)
        out["learners"][cell] = dict(rung=e54.CELLS[cell][0], updates_per_batch=upb, env_steps_per_batch=spb,
                                     update_count_source=src, points=pts)
    OUT_JSON.write_text(json.dumps(out, indent=1, default=float))
    print("wrote", OUT_JSON, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("gpu", "cpu", "counts"), required=True)
    a = ap.parse_args()
    if a.stage == "gpu":
        stage_gpu()
    elif a.stage == "cpu":
        stage_cpu()
    else:
        for c in e54.CELLS:
            print(c, updates_per_batch(c))


if __name__ == "__main__":
    main()
