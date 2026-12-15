"""exp_47: co-contraction before the go cue and test reward along training, at the checkpoints each run saved.
Observational; no training. Reuses the final-network code paths:
  task 2  scripts/codol_measure.py: Runner + behaviour on the 256 fixed random reaches (no force), deterministic policy
  task 1  scripts/exp36_features.py: Runner, the same 72-trial batch (8 deterministic canonical reaches + 64 force-noise
          trials); features from the 8 deterministic reaches (co-contraction over steps 50-99, mean episode reward)
Checkpoints per run (`select_checkpoints`): params_init (fraction 0), the saved params_step file nearest to each of
fractions 0.1 .. 0.9 of the run, params_final (fraction 1).

    python scripts/exp47_cocontraction_ckpt.py measure --task 2 --cells codol,codol-sl --seeds 0-15
    python scripts/exp47_cocontraction_ckpt.py measure --task 1 --cells varbody-u300,varbody-sl --seeds 0-15
    python scripts/exp47_cocontraction_ckpt.py collect
measure writes results/motornet/exp47/raw/<run>.json; collect writes results/motornet/exp47/cocontraction_along_training.json
(per cell -> per seed -> checkpoint list, per-checkpoint median and quartiles over seeds, the final-value check).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
CKPT2 = ROOT / "checkpoints/motornet/2link_muscle_mn/codol_reach"
CKPT1 = ROOT / "checkpoints/motornet/2link_muscle_mn/train_center_out"
SAVED2 = ROOT / "results/motornet/codol"
SAVED1 = ROOT / "results/motornet/exp36_features"
OUT = ROOT / "results/motornet/exp47"
RAW = OUT / "raw"
FRACTIONS = [k / 10 for k in range(1, 10)]
TASK2_CELLS = ["codol", "codol-fs0.2", "codol-fs0.2-clip0.1-12e9", "codol-fs0.2-clip0.03-12e9",
               "codol-fs0.2-clip0.03-24e9", "codol-fs0.2-clip0.1-24e9", "codol-fs0.2-clip0.03-48e9", "codol-sl"]
TASK1_CELLS = ["varbody-u300", "varbody-sl"]
PILOT_SEEDS = {"codol-fs0.2-clip0.1-24e9": [0, 1], "codol-fs0.2-clip0.03-48e9": [0, 1]}
RTOL, ATOL = 1e-4, 1e-5


# ----------------------------------------------------------------------------------------------- pure helpers
def parse_seeds(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def select_checkpoints(steps, total, fractions=FRACTIONS):
    """[(file, step, fraction)]: init, the saved step nearest to each fraction x total (ties -> earlier; steps >= total
    are excluded because params_final stands for the end), final. `steps` = step numbers of params_step_<step>.pkl."""
    cand = sorted(s for s in steps if 0 < s < total)
    out = [("params_init.pkl", 0, 0.0)]
    for f in fractions:
        s = min(cand, key=lambda x: (abs(x - f * total), x))
        if s not in [o[1] for o in out]:
            out.append((f"params_step_{s}.pkl", s, s / total))
    out.append(("params_final.pkl", total, 1.0))
    return out


def summarize(per_seed):
    """per_seed: {seed: [checkpoint dicts with 'fraction_of_run' and numeric fields]} -> list over checkpoint index of
    median / quartiles over seeds (checkpoints matched by position; every seed must have the same count)."""
    lists = list(per_seed.values())
    n = len(lists[0])
    assert all(len(v) == n for v in lists), "seeds have different numbers of checkpoints"
    out = []
    for i in range(n):
        row = {"index": i, "n_seeds": len(lists)}
        for key in ("fraction_of_run", "x", "cocontraction_pre_go", "episode_reward", "ended"):
            vals = [v[i].get(key) for v in lists]
            if any(x is None for x in vals):
                continue
            q1, med, q3 = np.percentile(np.asarray(vals, float), [25, 50, 75])
            row[key] = {"median": float(med), "q1": float(q1), "q3": float(q3)}
        out.append(row)
    return out


def close(a, b):
    return abs(a - b) <= ATOL + RTOL * abs(b)


# ----------------------------------------------------------------------------------------------- runs
def run_dir(task, cell, seed):
    if task == 2:
        return CKPT2 / f"2link_muscle_mn__gru64__{cell}__s{seed}"
    if cell == "varbody-u300":
        return CKPT1 / f"2link_muscle_mn__gru64__varbody__s{seed}_t4u300mb32_6e9"
    return CKPT1 / f"2link_muscle_mn__gru64__{cell}__s{seed}"


def run_checkpoints(d):
    cfg = json.loads((d / "config.json").read_text())
    if "trainer" in cfg:                     # supervised: unit = update
        total, unit = int(cfg["trainer"]["updates"]), "update"
    else:
        total, unit = int(cfg["schedule"]["effective_total_env_steps"]), "env_steps"
    steps = [int(m.group(1)) for p in d.glob("params_step_*.pkl") if (m := re.match(r"params_step_(\d+)\.pkl", p.name))]
    return select_checkpoints(steps, total), total, unit


# ----------------------------------------------------------------------------------------------- task 2
def task2_measure(cell, seed, runners):
    import jax
    import jax.numpy as jp
    import codol_measure as cm
    from rnn_sysid import mn_env
    d = run_dir(2, cell, seed)
    ckpts, total, unit = run_checkpoints(d)
    rows = []
    for file, step, frac in ckpts:
        (norm, pol, _), nets, env, _ = mn_env.load_checkpoint(d, params_file=file)
        if cell not in runners:
            runners[cell] = cm.Runner(env, nets)
        R = runners[cell]
        st0 = R.reset(jax.random.split(jax.random.PRNGKey(0), cm.N_RAND))
        force = jp.zeros((cm.N_RAND, cm.T, 2), jp.float32)
        o = jax.tree_util.tree_map(np.asarray, R.run((norm, pol), st0, force))
        n = o["h"].shape[0]
        o["h_full"] = np.concatenate([np.zeros((n, 1, o["h"].shape[-1]), np.float32), o["h"]], 1)
        o["hand_full"] = np.concatenate([np.asarray(jax.vmap(env.hand_xy)(st0.data))[:, None], o["hand"]], 1)
        b, _, _ = cm.behaviour(o, np.asarray(st0.info["start_xy"]), np.asarray(st0.info["target_xy"]))
        rows.append(dict(file=file, x=step, unit=unit, fraction_of_run=frac,
                         cocontraction_pre_go=b["cocontraction_pre_go"], episode_reward=b["episode_reward"],
                         ended=b["ended"]))
    return rows, total, unit


# ----------------------------------------------------------------------------------------------- task 1
def task1_measure(cell, seed, runners, force_noise):
    import jax
    import jax.numpy as jp
    import exp36_features as f36
    from rnn_sysid import arm, armexp, mn_env
    d = run_dir(1, cell, seed)
    ckpts, total, unit = run_checkpoints(d)
    rows = []
    N = 8 + 8 * f36.K
    dirs = np.concatenate([np.arange(8), np.repeat(np.arange(8), f36.K)]).astype(np.int32)
    force = np.concatenate([np.zeros((8, f36.T, 2), np.float32), force_noise], 0)
    keys = jp.broadcast_to(jax.random.PRNGKey(0), (N, 2))
    for file, step, frac in ckpts:
        params, networks, env, config = mn_env.load_checkpoint(d, "test_center_out", params_file=file)
        ctrl = arm.GRUController(params=params, networks=networks, env=env, config=config)
        if cell not in runners:
            runners[cell] = f36.Runner(ctrl)
        R = runners[cell]
        system = armexp.ArmSystem(ctrl=ctrl, env=env)
        spec = armexp.broadcast_spec(system, f36.T, N, angle_index=dirs, force=force)
        o = jax.tree_util.tree_map(np.asarray, R.run(params, keys, spec))
        tg = R.targets[dirs]
        rew = np.asarray(R.reward(o["x"], o["u_body"], tg)).sum(1)[:8]
        dist = np.linalg.norm(o["finger"][:8, -1] - tg[:8, :2], axis=-1)
        u_cl = np.clip(o["u"][:8], float(env.arm.min_act), 1.0)
        cc = sum(np.minimum(u_cl[..., a], u_cl[..., b]) for a, b in f36.PAIRS)
        rows.append(dict(file=file, x=step, unit=unit, fraction_of_run=frac,
                         cocontraction_pre_go=float(cc[:, f36.GO - 50:f36.GO].mean()),
                         episode_reward=float(rew.mean()), ended=None,
                         within_radius_at_end=float((dist < float(env._success_radius)).mean()),
                         final_dist_cm=float(100 * dist.mean())))
    return rows, total, unit


def run_name(task, cell, seed):
    return run_dir(task, cell, seed).name


def main_measure(task, cells, seeds):
    import jax
    RAW.mkdir(parents=True, exist_ok=True)
    if task == 1:
        import exp36_features as f36
        from rnn_sysid import arm  # noqa: F401  (sets matmul precision "highest", as exp36_features)
        force_noise = (f36.FORCE_SD * np.random.default_rng(f36.NOISE_SEED).standard_normal(
            (8 * f36.K, f36.T, 2))).astype(np.float32)
    print(json.dumps(dict(stage="exp47_measure", task=task, cells=cells, seeds=seeds, jax=jax.__version__,
                          devices=[str(x) for x in jax.devices()], python=platform.python_version(),
                          host=platform.node(), matmul_precision=str(jax.config.jax_default_matmul_precision),
                          slurm_job=os.environ.get("SLURM_JOB_ID"))), flush=True)
    runners, t_all = {}, time.time()
    for cell in cells:
        for seed in PILOT_SEEDS.get(cell, seeds):
            d = run_dir(task, cell, seed)
            if not (d / "params_final.pkl").exists():
                print(f"SKIP {d.name}: no params_final.pkl", flush=True)
                continue
            t0 = time.time()
            if task == 2:
                rows, total, unit = task2_measure(cell, seed, runners)
            else:
                rows, total, unit = task1_measure(cell, seed, runners, force_noise)
            last = max(d.glob("params_step_*.pkl"), key=lambda p: int(p.stem.split("_")[-1]))
            same = last.read_bytes() == (d / "params_final.pkl").read_bytes()
            res = dict(run=d.name, task=task, cell=cell, seed=seed, total=total, unit=unit, checkpoints=rows,
                       last_saved_step_file=last.name, last_saved_step_file_equals_final=same, slurm_job=os.environ.get("SLURM_JOB_ID"),
                       time_s=time.time() - t0)
            (RAW / f"{d.name}.json").write_text(json.dumps(res, indent=1))
            print(f"{d.name}: {len(rows)} ckpts {res['time_s']:.0f} s | cc " +
                  " ".join(f"{r['cocontraction_pre_go']:.3f}" for r in rows) + " | reward " +
                  " ".join(f"{r['episode_reward']:.3f}" for r in rows), flush=True)
    print(f"done in {time.time() - t_all:.0f} s", flush=True)


# ----------------------------------------------------------------------------------------------- collect (CPU)
def saved_final(task, cell, seed):
    """(saved co-contraction or None, saved reward, saved ended or None, source path)."""
    name = run_name(task, cell, seed)
    if task == 1:
        p = SAVED1 / f"{name}.json"
        s = json.loads(p.read_text())
        return s["cocontraction_pre_go"], s["episode_reward"], None, p
    p = SAVED2 / f"{name}.json"
    if p.exists():
        s = json.loads(p.read_text())
        return s["cocontraction_pre_go"], s["episode_reward"], s["ended"], p
    p = run_dir(2, cell, seed) / "codol_eval.json"          # pilot cells: no saved co-contraction
    s = json.loads(p.read_text())
    return None, s["episode_reward"], s["ended"], p


def main_collect():
    out = {"description": "exp_47: cocontraction_pre_go, episode_reward and ended along training at saved checkpoints "
                          "(scripts/exp47_cocontraction_ckpt.py). x = env steps (RL) or update (supervised).",
           "cells": {}, "check": {"n_runs": 0, "n_pass": 0, "failures": [], "rtol": RTOL, "atol": ATOL,
                                  "n_runs_without_saved_cocontraction": 0}}
    for task, cells in ((2, TASK2_CELLS), (1, TASK1_CELLS)):
        for cell in cells:
            per_seed, total, unit = {}, None, None
            for p in sorted(RAW.glob(f"{run_name(task, cell, 0).replace('__s0', '__s*')}.json")):
                r = json.loads(p.read_text())
                if r["cell"] != cell or r["task"] != task:
                    continue
                per_seed[r["seed"]] = r["checkpoints"]
                total, unit = r["total"], r["unit"]
                cc, rew, ended, src = saved_final(task, cell, r["seed"])
                fin = r["checkpoints"][-1]
                ok = close(fin["episode_reward"], rew) and (cc is None or close(fin["cocontraction_pre_go"], cc)) and \
                    (ended is None or close(fin["ended"], ended))
                out["check"]["n_runs"] += 1
                out["check"]["n_pass"] += int(ok)
                out["check"]["n_runs_without_saved_cocontraction"] += int(cc is None)
                if not ok:
                    out["check"]["failures"].append(dict(run=r["run"], source=str(src), saved=[cc, rew, ended],
                                                         measured=[fin["cocontraction_pre_go"], fin["episode_reward"],
                                                                   fin["ended"]]))
            if not per_seed:
                continue
            per_seed = dict(sorted(per_seed.items()))
            out["cells"][cell] = dict(task=task, unit=unit, total=total, n_seeds=len(per_seed),
                                      per_seed={str(s): v for s, v in per_seed.items()},
                                      summary=summarize(per_seed))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cocontraction_along_training.json").write_text(json.dumps(out, indent=1))
    c = out["check"]
    print(f"check: {c['n_pass']}/{c['n_runs']} runs match the saved final values "
          f"({c['n_runs_without_saved_cocontraction']} without saved co-contraction: reward and ended only)")
    for f in c["failures"]:
        print("FAIL", f)
    for cell, v in out["cells"].items():
        print(cell, v["n_seeds"], "seeds |", " ".join(
            f"{r['fraction_of_run']['median']:.2f}:{r['cocontraction_pre_go']['median']:.3f}/"
            f"{r['episode_reward']['median']:.3f}" for r in v["summary"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["measure", "collect"])
    ap.add_argument("--task", type=int, choices=[1, 2])
    ap.add_argument("--cells", default="")
    ap.add_argument("--seeds", default="0-15")
    a = ap.parse_args()
    if a.stage == "measure":
        main_measure(a.task, a.cells.split(","), parse_seeds(a.seeds))
    else:
        main_collect()
