"""Codol-task pilot: measures of trained networks on one fixed set of test episodes, plus training-curve measures.
Writes <run_dir>/codol_eval.json and prints one line per run.

Test: 256 random reaches (keys split from PRNGKey(0); the same episodes for every network), deterministic policy
(command = sigmoid(mean)), 5 s, no noise. A trial "ends" when the hand has been 800 ms inside the 1 cm target
(the env's done); measures over a trial use the steps up to its end (or 5 s).
  ended            fraction of trials that end
  t_enter_ms       time from the go cue to the first entry into the target (median over trials that enter)
  final_dist_cm    hand-to-target distance at the end of the trial
  episode_reward   summed reward (0 after the end)
  peak_speed_cm_s  largest hand speed in the trial
  mean_u           mean muscle command over steps and muscles
  init_episode_reward   same test with params_init.pkl (untrained network)
RL networks also: the policy's action-noise scale on the same trials (pre-sigmoid std of the sampling
distribution) and the variance it produces on the muscle command, Var[sigmoid(mean + std * eps)], by Gauss-Hermite
quadrature; median over trials, steps up to the end, and muscles, separately before and after the go cue.
Training: plateau = mean of the last 10 % of the logged curve against the 10 % before (as scripts/exp36_set_table.py;
supervised: test_reward; RL: eval/episode_reward); supervised late clipping = over the last 10 % of logged updates
(one logged update per 100), mean fraction of trials clipped and largest single-trial gradient norm.

    python scripts/codol_pilot_eval.py RUN_DIR [RUN_DIR ...]
"""
import csv
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np

from rnn_sysid import mn_arm, mn_codol, mn_env

jax.config.update("jax_default_matmul_precision", "highest")
N_TEST, T = 256, mn_codol.EPISODE_STEPS
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(21)          # nodes / weights for E[f(eps)], eps ~ N(0, 1)
GH_W = GH_W / GH_W.sum()


def rollout(env, nets, norm, policy):
    dist = nets.parametric_action_distribution
    n = int(nets.rnn_hidden_size)

    def trial(key):
        def step(carry, _):
            s, h = carry
            logits, h = nets.policy_network.apply(norm, policy, {"state": s.obs["state"]}, h)
            u = dist.mode(logits)
            s2 = env.step(s, u)
            _, v = mn_arm.hand(env.arm, s2.data.qpos, s2.data.qvel)
            loc, scale = logits[:6], dist.create_dist(logits).scale
            x = loc[:, None] + scale[:, None] * jp.asarray(GH_X)[None]
            m1 = jax.nn.sigmoid(x) @ jp.asarray(GH_W)
            var_u = jax.nn.sigmoid(x) ** 2 @ jp.asarray(GH_W) - m1 ** 2
            return (s2, h), dict(reward=s2.reward, done=s2.done, dist=s2.metrics["objective_distance"],
                                 speed=jp.linalg.norm(v), u=u, std=scale, var_u=var_u)
        return jax.lax.scan(step, (env.reset(key), jp.zeros(n)), None, length=T)[1]

    out = jax.jit(jax.vmap(trial))(jax.random.split(jax.random.PRNGKey(0), N_TEST))
    return {k: np.asarray(v) for k, v in out.items()}


def measures(o):
    ended = o["done"].max(1) > 0.5
    end = np.where(ended, np.argmax(o["done"] > 0.5, 1), T - 1)          # index of the last step of each trial
    live = np.arange(T)[None] <= end[:, None]                               # [trial, step] steps up to the end
    after_go = np.arange(T)[None] >= mn_codol.GO_STEP - 1                   # step index k = state after k+1 steps
    inside = (o["dist"] < mn_codol.TARGET_RADIUS) & after_go & live
    entered = inside.any(1)
    t_enter = (np.argmax(inside, 1) + 1 - mn_codol.GO_STEP) * 10.0
    r = dict(ended=float(ended.mean()), entered=float(entered.mean()),
             t_enter_ms=float(np.median(t_enter[entered])) if entered.any() else float("nan"),
             final_dist_cm=float(100 * np.median(o["dist"][np.arange(N_TEST), end])),
             episode_reward=float(o["reward"].sum(1).mean()),
             peak_speed_cm_s=float(100 * np.median(np.where(live, o["speed"], 0).max(1))),
             mean_u=float(o["u"][live].mean()))
    for name, sel in (("pre_go", live & ~after_go), ("after_go", live & after_go)):
        r[f"std_{name}"] = float(np.median(o["std"][sel]))
        r[f"var_u_{name}"] = float(np.median(o["var_u"][sel]))
    return r


def training(run_dir):
    rows = list(csv.DictReader(open(run_dir / "metrics.csv")))
    sl = "test_reward" in rows[0]
    xs = [float(r["update" if sl else "step"]) for r in rows]
    ys = [float(r["test_reward" if sl else "eval/episode_reward"]) for r in rows]
    i90 = min(i for i, x in enumerate(xs) if x > 0.9 * xs[-1])
    i80 = min(i for i, x in enumerate(xs) if x > 0.8 * xs[-1])
    last, prev = np.mean(ys[i90:]), np.mean(ys[i80:i90])
    out = dict(curve_first=ys[0], curve_last=ys[-1], plateau_pct=float(100 * (last - prev) / abs(prev)))
    if sl and "trials_clipped" not in rows[0]:   # policy-gradient trainer (train_pg.py, exp_41): no trial clipping
        out.update(loss_first=float(rows[0]["loss"]), loss_last=float(rows[-1]["loss"]),
                   train_time_s=float(rows[-1]["time"]))
    elif sl:
        late = rows[i90:]
        out.update(late_trials_clipped=float(np.mean([float(r["trials_clipped"]) for r in late])),
                   late_trial_grad_max=float(max(float(r["trial_grad_max"]) for r in late)),
                   skipped_total=float(sum(float(r["skipped"]) for r in rows)),
                   loss_first=float(rows[0]["loss"]), loss_last=float(rows[-1]["loss"]),
                   train_time_s=float(rows[-1]["time"]))
    else:
        out.update(train_time_s=float(rows[-1]["time"]))
    return out


if __name__ == "__main__":
    for d in map(Path, sys.argv[1:]):
        (norm, pol, _), nets, env, cfg = mn_env.load_checkpoint(d)
        res = measures(rollout(env, nets, norm, pol))
        (norm0, pol0, _), _, _, _ = mn_env.load_checkpoint(d, params_file="params_init.pkl")
        res["init_episode_reward"] = measures(rollout(env, nets, norm0, pol0))["episode_reward"]
        res.update(training(d))
        res["run"] = d.name
        (d / "codol_eval.json").write_text(json.dumps(res, indent=2))
        print(json.dumps(res), flush=True)
