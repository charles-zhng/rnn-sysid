"""Supervised training of the arm controller: backpropagation through time through the JAX MotorNet arm
(`mn_env.MotorNetReachingEnv`, exp_36).

Everything except the learning rule matches `train_variants.py` (recurrent PPO): the same network
factory and initialization (same seed -> same starting weights as the RL network), body, task,
observations, observation normalization, training conditions, and objective terms.

    loss = -mean_t reward_t + activity_cost * mean(h^2) + activity_derivative_cost * mean((h_t - h_{t-1})^2)
           - mean_t ST_t          (straight-through term, value 0; see `straight_through`)

The policy is deterministic (u = mode of the action distribution = sigmoid(mean head)); the std head
and the critic are created, so the checkpoint has the RL layout, but they are never trained. With
`--command-noise s`, training commands are u = sigmoid(mean head + s * eps), eps ~ N(0, 1) drawn per
trial, step and muscle before the rollout (the space in which the RL policy samples its actions);
the gradient flows through with the noise held fixed. Evaluation is always deterministic.

`--task codol` trains on the second task, the random reach of Codol et al. (`mn_codol.CodolReachEnv`;
docs/codol_task_spec.md), `--regime base` only. There the training command is u = clip(sigmoid(mean head) + eps,
0, 1) with the paper's action noise: eps Gaussian, redrawn every U{16..24} steps (`mn_codol.held_noise`), std
`--codol-noise paper` (variance 6.69e-4, the paper's supervised learner; regime `codol-sl`) or `rl` (variance 0.1,
the top of the paper's RL annealing; regime `codol-noise-sl`). `--codol-init paper` starts from the paper's
initialization instead of the project's (recurrent gain 2, all six command biases -10; `mn_codol.PAPER_INIT_PPO`,
`mn_codol.paper_init_networks`); the regime name then gets `-pinit` (`codol-pinit-sl`, `codol-noise-pinit-sl`).
`--command-noise s` with `--task codol` replaces the paper's held noise by the RL policy's kind of noise
(u = sigmoid(mean head + s * eps), eps redrawn every step, as on the existing task); regime `codol-cn{s}-sl`
(`codol-cn{s}-pinit-sl`).
`--task codol --delay d` (exp_55): the network reads the observation from d control steps ago (all 19 channels; the
first observation for the first d steps), in training and evaluation, through the same wrapper as the RL trainer
(`train_variants.DisturbanceEnv`, `with_delay`); the gradient flows through the delayed observation. Regime name gets
`-d<d>` (`codol-d3-sl`); `sensory_delay_steps` goes into config.json `study` (read by `mn_env.load_checkpoint`).
`--task codol --sensory-noise L --sensory-noise-sd FILE` (exp_57): training-time Gaussian noise, redrawn every step, on
the arm-state observation channels (hand x/y, muscle lengths and velocities), SD = L x the per-channel SD in FILE
(`rnn_sysid.sensory_noise`); training env only (the in-training evaluation is clean); regime name gets -sn<L>;
`sensory_noise_level` / `sensory_noise_sd_file` go into config.json `study` (evaluation and recording ignore them).

Many networks train in ONE compiled program: the whole trainer is vmapped over `--seeds`, each seed with
its own starting weights, optimizer state, observation normalizer and data keys (seed s gives the same
numbers as training seed s alone). The `--eval-every` updates between two evaluations are one compiled
`lax.scan`; Python only launches compiled programs and writes logs. Checkpoints are written per network
as (normalizer, policy, value) pickles + config.json + metrics.csv, readable by `mn_env.load_checkpoint`;
the regime name gets the suffix "-sl" (`base-sl`, `varbody-sl`, `base-noise-sl`, `codol-sl`, `codol-noise-sl`).

Usage:
  python -m rnn_sysid.train_supervised --regime base --seeds 0-15 [--updates N --batch B --lr X]
  python -m rnn_sysid.train_supervised --task codol --regime base --codol-noise paper --seeds 0-15
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import pickle
import sys
import time
from datetime import datetime

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jp
import numpy as np
import optax
from brax.training.acme import running_statistics, specs

from rnn_sysid.train_variants import BODY, CKPT_ROOT, HIGHFB_FORCE_FRAC, HIGHFB_LEN_STEPS, HIGHFB_RATE_HZ, DisturbanceEnv

# Same matmul precision as the recording code (arm.py): TF32 rounds small feedback terms away.
jax.config.update("jax_default_matmul_precision", "highest")

TASK = "train_center_out"
JAX_CACHE = "scratch/jax_cache"


def parse_seeds(text: str) -> list[int]:
    """"0-3" -> [0, 1, 2, 3]; "0,2,5" -> [0, 2, 5]; "7" -> [7]."""
    out = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def build(hidden: int, seed: int, activity_cost: float, activity_derivative_cost: float, recurrent_gain: float,
          center_pull: float = 0.0, task: str = "center_out", paper_init: bool = False, arm_scale: float = 1.0):
    """Env, networks and the resolved RL-layout config for one run (`center_pull`: mn_env.MotorNetReachingEnv's
    centre-pull reward, applied to the training and the evaluation env, as in train_variants.py).
    `task="codol"`: mn_codol.CodolReachEnv for training and evaluation (random reaches; no separate test task);
    `paper_init` (codol only): the paper's initialization (recurrent gain 2, command biases -10);
    `arm_scale` (codol only): train and test on mn_codol.scaled_arm(arm_scale) (exp_53)."""
    from motor_task_alignment import defaults, rollout as mta_rollout, train as mta_train
    from rnn_sysid import mn_codol, mn_env

    # identical to train_variants.py (v3 recipe); only the fields that define the network matter here
    ppo = mta_train.PPOOverrides(hidden_dim=hidden, rnn_type="gru", orthogonal_gain=2.0, recurrent_gain=recurrent_gain,
                                 activity_cost=activity_cost, activity_derivative_cost=activity_derivative_cost,
                                 num_evals=31, ent_coef=0.005, output_bias_init=0.0, lr_schedule="LINEAR", lr_final=1e-5)
    assert task == "codol" or not paper_init, "paper_init is an option of the codol task (arm only)"
    assert task == "codol" or arm_scale == 1.0, "arm_scale is an option of the codol task (arm only)"
    ppo_kwargs = defaults.resolve_ppo_kwargs(BODY, {**dataclasses.asdict(ppo), "seed": seed,
                                                    **(mn_codol.PAPER_INIT_PPO if paper_init else {})})
    if task in ("codol", "codol_pm"):
        if task == "codol_pm":    # the same task on the point mass (mn_pointmass, exp_39)
            from rnn_sysid import mn_pointmass
            env, test_env = mn_pointmass.CodolPointMassEnv(), mn_pointmass.CodolPointMassEnv()
        else:
            arm = mn_codol.scaled_arm(arm_scale) if arm_scale != 1.0 else None
            env, test_env = mn_codol.CodolReachEnv(arm=arm), mn_codol.CodolReachEnv(arm=arm)
        config = {"body_model": BODY, "task": env._config.task, "seed": seed, "ppo_kwargs": ppo_kwargs,
                  "env_overrides": {}}
        networks = mta_rollout.create_networks(config, env)
        if paper_init:
            networks = mn_codol.paper_init_networks(networks)
        return env, test_env, networks, config, mta_train
    env_overrides = defaults.resolve_env_overrides(
        TASK, dataclasses.asdict(mta_train.EnvOverrides(inside_bonus_weight=1.0)))
    env = mn_env.MotorNetReachingEnv(TASK, config_overrides=env_overrides, center_pull=center_pull)
    config = {"body_model": BODY, "task": TASK, "seed": seed, "ppo_kwargs": ppo_kwargs, "env_overrides": env_overrides}
    networks = mta_rollout.create_networks(config, env)
    test_env = mn_env.MotorNetReachingEnv("test_center_out", config_overrides=env_overrides, center_pull=center_pull)
    return env, test_env, networks, config, mta_train


def init_params(networks, env, seed: int):
    """Same key derivation as brax recurrent_ppo.train, so a seed gives the RL run's starting weights."""
    global_key, _ = jax.random.split(jax.random.PRNGKey(seed))
    key_policy, key_value = jax.random.split(global_key)
    policy = networks.policy_network.init(key_policy)
    value = networks.value_network.init(key_value)
    obs_spec = {k: specs.Array((int(v),), jp.dtype("float32")) for k, v in env.observation_size.items()}
    return running_statistics.init_state(obs_spec), policy, value


def make_episode(env, networks, T: int, remat: bool, unroll: int = 1, command_noise: float = 0.0,
                 action_noise: float = 0.0, scheduled_noise: bool = False):
    """episode(normalizer, policy, key) -> per-step logs of one closed-loop trial.

    The command is the deterministic mode sigmoid(loc); with command_noise > 0 it is sigmoid(loc + noise * eps)
    with eps drawn for all T steps before the rollout; with action_noise > 0 it is clip(sigmoid(loc) + eps, 0, 1)
    with eps = mn_codol.held_noise(std action_noise), also drawn before the rollout. With scheduled_noise the
    episode takes a fourth argument sd [T, n_act] (pre-sigmoid SD per step and muscle; `--noise-schedule`) and the
    command is sigmoid(loc + sd * eps)."""
    n = int(networks.rnn_hidden_size)
    dist = networks.parametric_action_distribution
    n_act = int(env.action_size)
    assert not (command_noise > 0 and action_noise > 0), "command_noise and action_noise are exclusive"
    assert not (scheduled_noise and (command_noise > 0 or action_noise > 0)), "scheduled_noise is exclusive"

    def env_step(state, u):
        return env.step(state, u)

    if remat:   # store only each control step's inputs for the backward pass; recompute the Euler ministeps
        env_step = jax.checkpoint(env_step)

    def episode(normalizer, policy, key, sd=None):
        state = env.reset(key)
        if scheduled_noise:
            eps = sd * jax.random.normal(jax.random.fold_in(key, 40_000), (T, n_act))
        elif command_noise > 0:
            eps = command_noise * jax.random.normal(jax.random.fold_in(key, 40_000), (T, n_act))
        elif action_noise > 0:
            from rnn_sysid import mn_codol
            eps = mn_codol.held_noise(jax.random.fold_in(key, 40_000), T, n_act, action_noise)
        else:
            eps = jp.zeros((T, 0))

        def step(carry, eps_t):
            st, h = carry
            logits, h_new = networks.policy_network.apply(normalizer, policy, {"state": st.obs["state"]}, h)
            if command_noise > 0 or scheduled_noise:
                u = dist.postprocess(logits[..., :n_act] + eps_t)
            elif action_noise > 0:
                u = jp.clip(dist.mode(logits) + eps_t, 0.0, 1.0)
            else:
                u = dist.mode(logits)
            st2 = env_step(st, u)
            # the Codol env ends a trial (done = 1) on success, so it reports NaN states in a metric of their own
            nan = st2.metrics["nan"] if "nan" in st2.metrics else st2.done
            out = dict(reward=st2.reward, h=h_new, obs=st.obs, success=st2.metrics["success"],
                       dist=st2.metrics["objective_distance"], go=st2.metrics["go_cue"], nan=nan, u=u,
                       effort=env._control_effort(u))
            return (st2, h_new), out

        _, out = jax.lax.scan(step, (state, jp.zeros(n)), eps, length=T, unroll=unroll)
        return out

    return episode


def straight_through(env, dist, effort, width: float):
    """Zero-valued term whose gradient is that of the reward's two step functions of hand-to-target distance d,
    each replaced by a sigmoid of width `width` (m) for the gradient only (straight-through):
      inside bonus      w_b * [d < r]                                 -> w_b * sig((r - d) / width)
      effort gate      -w_c * (g_far + (1 - g_far) [d < r]) * effort  -> step replaced likewise
    The reward value is unchanged: the term is (sig - stop_gradient(sig)) * (w_b - w_c (1 - g_far) effort).
    `dist`: hand-to-objective distance after each step (m); `effort`: env._control_effort of each command.
    Only the step is replaced, so the exact gradient of the effort with respect to the command is not doubled."""
    task, r = env._task, env._success_radius
    sig = jax.nn.sigmoid((r - dist) / width)
    zero = sig - jax.lax.stop_gradient(sig)
    return zero * (task.inside_bonus_weight - task.control_cost_weight * (1.0 - task.control_cost_gamma_far) * effort)


def clipped_mean(g_trials, c: float):
    """Mean over the leading (trial) axis of per-trial gradients, each first scaled to norm <= c; a trial whose
    gradient is not finite contributes 0 (its norm is reported as inf). Returns (mean, per-trial norms)."""
    norms = jax.vmap(optax.global_norm)(g_trials)
    finite = jp.isfinite(norms)
    norms = jp.where(finite, norms, jp.inf)
    scale = jp.where(finite, jp.minimum(1.0, c / jp.maximum(norms, 1e-12)), 0.0)
    return jax.tree_util.tree_map(
        lambda g: jp.mean(jp.where(finite.reshape((-1,) + (1,) * (g.ndim - 1)), g, 0.0)
                          * scale.reshape((-1,) + (1,) * (g.ndim - 1)), 0), g_trials), norms


def make_trainer(train_env, test_env, networks, *, T, batch, lr, lr_final, updates, clip, activity_cost,
                 activity_derivative_cost, remat=True, unroll=1, command_noise=0.0, st_width=0.0,
                 trial_clip=0.0, skip_above=0.0, warmup=0, adam_b2=0.999, adam_eps=1e-8, action_noise=0.0,
                 noise_schedule=None, discount=0.0, weight_l2_cost=0.0, jacobian_cost=0.0, jacobian_probes=4):
    """Functions of ONE network's training state {policy, opt_state, normalizer, key}; vmap them over seeds.

    chunk(state, n) runs n updates as one lax.scan; evaluate(state) runs 64 deterministic test trials;
    trial_terms(policy, normalizer, key) -> (loss, aux) of one trial (the batch loss is their mean).
    Stability options (all off by default):
      trial_clip c   each trial's gradient is clipped to norm c before the batch mean (bounds the influence of one
                     trial whose backward pass explodes); the global clip `clip` still applies to the mean
      skip_above g   an update whose batch-mean gradient (before any clipping) has norm > g changes nothing
      warmup n       learning rate rises linearly from 0 over the first n updates, then decays linearly to lr_final
    noise_schedule (progress [K], std [K, 2, 6]) (rl_noise.load_schedule): pre-sigmoid command noise whose SD
                     depends on training progress (update / updates) and trial phase; the state gets an update counter
    discount g > 0   the task term is the discounted return from the trial start, -(1/T) sum_t g^t r_t, instead of
                     -(1/T) sum_t r_t (RL's discount; exp_41 rung 1); logged `reward` stays the undiscounted mean
    weight_l2_cost a  exp_52: + a * R_L2 (rnn_sysid.sussillo_reg.input_readout_l2) once per batch, added to the batch
                     gradient after the per-trial clipping (a parameter term, not a trial term)
    jacobian_cost g   exp_52: + g * R_J per trial (mean over steps of ||dF/dh||_F^2 at the visited (h[t], obs[t]),
                     states held fixed; Hutchinson with jacobian_probes probes; rnn_sysid.sussillo_reg)"""
    decay = optax.linear_schedule(lr, lr_final, updates - warmup)
    schedule = optax.join_schedules([optax.linear_schedule(0.0, lr, warmup), decay], [warmup]) if warmup else decay
    opt = optax.chain(optax.clip_by_global_norm(clip), optax.adam(schedule, b2=adam_b2, eps=adam_eps))
    episode = make_episode(train_env, networks, T, remat=remat, unroll=unroll, command_noise=command_noise,
                           action_noise=action_noise, scheduled_noise=noise_schedule is not None)
    test_episode = make_episode(test_env, networks, T, remat=False, unroll=unroll)

    def noise_sd(state):
        """[T, 6] pre-sigmoid SD of this update's command noise (noise_schedule), else None."""
        if noise_schedule is None:
            return None
        from rnn_sysid import mn_codol, rl_noise
        progress = state["update"].astype(jp.float32) / updates
        return rl_noise.per_step_sd(rl_noise.schedule_at(progress, *noise_schedule), T, mn_codol.GO_STEP)

    def trial_terms(policy, normalizer, key, sd=None):
        """Loss and logs of one trial: -mean_t reward + activity terms (- straight-through term, value 0)."""
        out = episode(normalizer, policy, key, sd) if noise_schedule is not None else episode(normalizer, policy, key)
        h = out["h"]                                             # [T, n]
        act = jp.mean(jp.square(h))
        dact = jp.mean(jp.square(h[1:] - h[:-1]))
        reward = jp.mean(out["reward"])
        task = jp.mean(discount ** jp.arange(T) * out["reward"]) if discount > 0 else reward
        loss = -task + activity_cost * act + activity_derivative_cost * dact
        jac = {}
        if jacobian_cost > 0:
            from rnn_sysid import sussillo_reg
            h_prev = jp.concatenate([jp.zeros_like(h[:1]), h[:-1]])         # h[t] read with obs[t]; out["h"] = h[t+1]
            r_j = sussillo_reg.policy_jacobian_sq(networks.policy_network.apply, normalizer, policy,
                                                  {"state": out["obs"]["state"]}, h_prev,
                                                  jax.random.fold_in(key, 52_052), jacobian_probes)
            loss = loss + jacobian_cost * r_j
            jac = dict(jacobian=r_j)
        if st_width > 0:
            loss = loss - jp.mean(straight_through(train_env, out["dist"], out["effort"], st_width))
        go = jp.max(out["go"])
        aux = dict(reward=reward, activity=act, activity_derivative=dact, nan=jp.max(out["nan"]), go=go,
                   success=out["success"][-1] * go, final_dist=out["dist"][-1] * go,
                   obs=jax.lax.stop_gradient(out["obs"]), **jac)
        return loss, aux

    def batch_logs(aux):
        n_go = jp.maximum(jp.sum(aux["go"]), 1.0)
        return dict(reward=jp.mean(aux["reward"]), activity=jp.mean(aux["activity"]),
                    activity_derivative=jp.mean(aux["activity_derivative"]), nan=jp.mean(aux["nan"]),
                    success=jp.sum(aux["success"]) / n_go, final_dist=jp.sum(aux["final_dist"]) / n_go,
                    **({"jacobian": jp.mean(aux["jacobian"])} if "jacobian" in aux else {}))

    def loss_fn(policy, normalizer, keys, sd=None):
        loss, aux = jax.vmap(lambda k: trial_terms(policy, normalizer, k, sd))(keys)
        return jp.mean(loss), aux

    def init(policy, normalizer, seed):
        return dict(policy=policy, opt_state=opt.init(policy), normalizer=normalizer,
                    key=jax.random.PRNGKey(10_000 + seed),
                    **({"update": jp.array(0, jp.int32)} if noise_schedule is not None else {}))

    def update(state, _=None):
        key, k = jax.random.split(state["key"])
        policy, opt_state, normalizer = state["policy"], state["opt_state"], state["normalizer"]
        keys = jax.random.split(k, batch)
        sd = noise_sd(state)
        extra = {}
        if trial_clip > 0:
            (losses, aux), g_trials = jax.vmap(jax.value_and_grad(trial_terms, has_aux=True),
                                               in_axes=(None, None, 0, None))(policy, normalizer, keys, sd)
            loss = jp.mean(losses)
            raw = jax.tree_util.tree_map(lambda g: jp.mean(g, 0), g_trials)
            grads, tnorm = clipped_mean(g_trials, trial_clip)
            extra = dict(trial_grad_max=jp.max(tnorm), trial_grad_median=jp.median(tnorm),
                         trials_clipped=jp.mean(tnorm > trial_clip), trials_nonfinite=jp.mean(~jp.isfinite(tnorm)))
        else:
            (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(policy, normalizer, keys, sd)
            raw = grads
        if weight_l2_cost > 0:
            from rnn_sysid import sussillo_reg
            l2, g_l2 = jax.value_and_grad(sussillo_reg.input_readout_l2)(policy)
            add = lambda g, gl: g + weight_l2_cost * gl
            grads, raw = jax.tree_util.tree_map(add, grads, g_l2), jax.tree_util.tree_map(add, raw, g_l2)
            loss = loss + weight_l2_cost * l2
            extra["weight_l2"] = l2
        gnorm = optax.global_norm(raw)                                     # batch-mean gradient before any clipping
        # per-trial clipping drops non-finite trials, so only a non-finite loss or clipped mean skips the update
        finite = (jp.isfinite(optax.global_norm(grads)) & jp.isfinite(loss) if trial_clip > 0
                  else jp.isfinite(gnorm) & jp.isfinite(loss))
        large = finite & (gnorm > skip_above) if skip_above > 0 else jp.array(False)
        ok = finite & ~large
        grads = jax.tree_util.tree_map(lambda g: jp.where(ok, g, 0.0), grads)
        updates_, new_opt_state = opt.update(grads, opt_state, policy)
        new_policy = optax.apply_updates(policy, updates_)
        # a skipped batch (non-finite, or above skip_above) changes nothing (weights, optimizer moments, normalizer)
        keep = lambda new, old: jax.tree_util.tree_map(lambda a, b: jp.where(ok, a, b), new, old)
        new_norm = running_statistics.update(normalizer, aux.pop("obs"))
        new_state = dict(policy=keep(new_policy, policy), opt_state=keep(new_opt_state, opt_state),
                         normalizer=keep(new_norm, normalizer), key=key)
        if noise_schedule is not None:
            new_state["update"] = state["update"] + 1
            extra.update(noise_sd_pre_go=jp.mean(sd[0]), noise_sd_after_go=jp.mean(sd[-1]))
        return new_state, dict(loss=loss, grad_norm=gnorm, skipped=1.0 - finite, skipped_large=large.astype(jp.float32),
                               **batch_logs(aux), **extra)

    def chunk(state, n: int):
        """n updates; metrics of the last update, except `skipped`/`skipped_large` = number of skipped updates in
        the chunk and `grad_norm_max` = largest batch gradient norm in the chunk."""
        state, m = jax.lax.scan(update, state, None, length=n)
        last = jax.tree_util.tree_map(lambda x: x[-1], m)
        return state, {**last, "skipped": jp.sum(m["skipped"]), "skipped_large": jp.sum(m["skipped_large"]),
                       "grad_norm_max": jp.max(m["grad_norm"])}

    def evaluate(state):
        """64 test trials (fixed cue timing, nominal body, no disturbance, random direction)."""
        normalizer, policy = state["normalizer"], state["policy"]
        out = jax.vmap(lambda k: test_episode(normalizer, policy, k))(jax.random.split(jax.random.PRNGKey(0), 64))
        return dict(test_success=jp.mean(out["success"][:, -1]), test_final_dist=jp.mean(out["dist"][:, -1]),
                    test_reward=jp.mean(jp.sum(out["reward"], 1)), test_peak_u=jp.max(out["u"]))

    return init, update, chunk, evaluate, trial_terms


def stack(trees):
    return jax.tree_util.tree_map(lambda *x: jp.stack(x), *trees)


def index(tree, i):
    return jax.tree_util.tree_map(lambda x: x[i], tree)


def with_delay(env, delay: int):
    """`env` whose policy observation obs["state"] is the one from `delay` control steps ago (the first observation
    for the first `delay` steps): the RL trainer's `DisturbanceEnv` in the base regime (exp_55). delay 0: `env`."""
    return DisturbanceEnv(env, "base", 0.0, delay) if delay else env


def train_env_for(env, regime: str, force_radius: float):
    from rnn_sysid import mn_env
    if regime == "varbody":
        return mn_env.BodyVariationEnv(env)
    if regime == "highfb":
        return DisturbanceEnv(env, regime, force_radius)
    return env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["center_out", "codol", "codol_pm"], default="center_out",
                    help="center_out: the existing delayed centre-out task; codol: the random reach of Codol et al. "
                         "(mn_codol; --regime base only); codol_pm: the same task on the point mass "
                         "(mn_pointmass, exp_39; regime names codolpm...-sl)")
    ap.add_argument("--codol-noise", choices=["paper", "rl"], default="paper",
                    help="--task codol: action-noise variance 6.69e-4 (paper's supervised learner, regime codol-sl) "
                         "or 0.1 (top of the paper's RL annealing, regime codol-noise-sl)")
    ap.add_argument("--codol-init", choices=["project", "paper"], default="project",
                    help="--task codol: the project's initialization or the paper's (recurrent gain 2, command "
                         "biases -10; regime name gets -pinit)")
    ap.add_argument("--regime", choices=["base", "varbody", "highfb"], required=True)
    ap.add_argument("--arm-scale", type=float, default=1.0,
                    help="--task codol: train and test on mn_codol.scaled_arm(s), both link masses and inertias x s "
                         "(exp_53; regime name gets -m<s>; default 1 = the standard arm)")
    ap.add_argument("--delay", type=int, default=0,
                    help="--task codol: sensory delay in 10 ms control steps (whole observation; exp_55; regime name "
                         "gets -d<delay>; default 0 = none)")
    ap.add_argument("--sensory-noise", type=float, default=0.0,
                    help="--task codol: training-time sensory noise level on the arm-state channels (exp_57; "
                         "rnn_sysid.sensory_noise; regime name gets -sn<L>; default 0 = none)")
    ap.add_argument("--sensory-noise-sd", default=None,
                    help="per-channel SD file for --sensory-noise (scripts/exp57_sensory_noise.py obs_sd)")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--seeds", default="0", help='networks trained together, e.g. "0-15" or "0,3"')
    ap.add_argument("--updates", type=int, default=4000, help="number of gradient steps")
    ap.add_argument("--batch", type=int, default=64, help="trials per gradient step (per network)")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--lr-final", type=float, default=1e-5, help="linear decay target (as in the RL recipe)")
    ap.add_argument("--clip", type=float, default=1.0, help="global gradient-norm clip")
    ap.add_argument("--activity-cost", type=float, default=0.01)
    ap.add_argument("--activity-derivative-cost", type=float, default=0.1)
    ap.add_argument("--recurrent-gain", type=float, default=1.0)
    ap.add_argument("--command-noise", type=float, default=0.0,
                    help="std of Gaussian noise added to the commands before the sigmoid during training (0: none)")
    ap.add_argument("--noise-schedule", default=None,
                    help="--task codol: JSON table of the RL policy's pre-sigmoid noise SD by training progress, phase "
                         "and muscle (scripts/codol_rl_noise_schedule.py; rl_noise.load_schedule); per-step noise "
                         "added before the sigmoid as --command-noise, regime codol-rlsched-sl (default: off)")
    ap.add_argument("--discount", type=float, default=0.0,
                    help="task term = discounted return from the trial start, -(1/T) sum_t g^t r_t, with this g (RL's "
                         "0.99; exp_41 rung 1; regime name gets -disc; 0: off = undiscounted mean)")
    ap.add_argument("--st-width", type=float, default=0.0,
                    help="width (m) of the sigmoid of the straight-through term for the reward's step functions (0: off)")
    ap.add_argument("--trial-clip", type=float, default=0.0,
                    help="clip each trial's gradient to this norm before the batch mean (0: off)")
    ap.add_argument("--skip-above", type=float, default=0.0,
                    help="skip an update whose batch gradient norm (before clipping) exceeds this (0: off)")
    ap.add_argument("--warmup", type=int, default=0, help="linear learning-rate warm-up (updates)")
    ap.add_argument("--adam-b2", type=float, default=0.999)
    ap.add_argument("--adam-eps", type=float, default=1e-8)
    ap.add_argument("--eval-every", type=int, default=100, help="updates per compiled chunk between evaluations")
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--no-remat", action="store_true", help="store all physics substeps for the backward pass")
    ap.add_argument("--unroll", type=int, default=5, help="lax.scan unroll of the 300-step episode")
    ap.add_argument("--center-pull", type=float, default=0.0,
                    help="centre-pull reward inside the target after the go cue, as a fraction of the per-step "
                         "inside-target reward (mn_env.MotorNetReachingEnv center_pull; 0: off)")
    ap.add_argument("--weight-l2-cost", type=float, default=0.0,
                    help="exp_52: + this x R_L2 (sum of squares of the GRU input kernels and the command readout kernel)")
    ap.add_argument("--jacobian-cost", type=float, default=0.0,
                    help="exp_52: + this x R_J (mean over steps of ||dF/dh||_F^2, Hutchinson estimate) per trial")
    ap.add_argument("--jacobian-probes", type=int, default=4, help="exp_52: random probes per state for R_J")
    ap.add_argument("--regime-suffix", default="", help="appended to the regime name before -sl (default: none)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--bench", type=int, default=0,
                    help="benchmark only: time this many chunks after compilation, write nothing")
    args = ap.parse_args()
    assert args.updates % args.eval_every == 0 and args.ckpt_every % args.eval_every == 0
    pm = args.task == "codol_pm"
    codol = args.task in ("codol", "codol_pm")
    if pm and args.codol_init != "project":
        raise SystemExit("--task codol_pm takes --codol-init project only")
    if codol and (args.regime != "base" or args.st_width or args.center_pull):
        raise SystemExit("--task codol takes --regime base and none of --st-width, --center-pull")
    if codol and args.command_noise and args.codol_noise != "paper":
        raise SystemExit("--command-noise replaces the held noise of --codol-noise; give only one of them")
    if args.noise_schedule and (args.task != "codol" or args.command_noise or args.codol_noise != "paper"):
        raise SystemExit("--noise-schedule is for --task codol and replaces --command-noise / --codol-noise")
    paper_init = args.codol_init == "paper"
    if paper_init and (not codol or args.recurrent_gain != 1.0):
        raise SystemExit("--codol-init paper is for --task codol and sets the recurrent gain itself")
    if args.arm_scale != 1.0 and args.task != "codol":
        raise SystemExit("--arm-scale is for --task codol")
    if args.delay and args.task != "codol":
        raise SystemExit("--delay is for --task codol")
    if args.sensory_noise and (args.task != "codol" or not args.sensory_noise_sd):
        raise SystemExit("--sensory-noise is for --task codol and needs --sensory-noise-sd")
    jax.config.update("jax_compilation_cache_dir", JAX_CACHE)

    from rnn_sysid import mn_codol
    action_noise = ((mn_codol.NOISE_STD_RL if args.codol_noise == "rl" else mn_codol.NOISE_STD_PAPER)
                    if codol and not args.command_noise else 0.0)
    noise_schedule = None
    if args.noise_schedule:
        from rnn_sysid import rl_noise
        noise_schedule, action_noise = rl_noise.load_schedule(args.noise_schedule), 0.0
    seeds = parse_seeds(args.seeds)
    built = [build(args.hidden, s, args.activity_cost, args.activity_derivative_cost, args.recurrent_gain,
                   args.center_pull, args.task, paper_init, args.arm_scale) for s in seeds]
    env, test_env, networks, _, mta_train = built[0]
    from rnn_sysid import mn_env
    if pm:
        from rnn_sysid import mn_pointmass
        force_radius = mn_pointmass.force_radius_N(env.arm)
    else:
        force_radius = mn_env.force_radius_N(env.arm)
    train_env = with_delay(train_env_for(env, args.regime, force_radius), args.delay)
    if args.sensory_noise:   # exp_57: training env only
        from rnn_sysid import sensory_noise
        train_env = sensory_noise.wrap(train_env, args.sensory_noise, args.sensory_noise_sd)
    test_env = with_delay(test_env, args.delay)
    T = int(env._config.episode_length)

    init, _, chunk, evaluate, _ = make_trainer(
        train_env, test_env, networks, T=T, batch=args.batch, lr=args.lr, lr_final=args.lr_final,
        updates=args.updates, clip=args.clip, activity_cost=args.activity_cost,
        activity_derivative_cost=args.activity_derivative_cost, remat=not args.no_remat, unroll=args.unroll,
        command_noise=args.command_noise, st_width=args.st_width, trial_clip=args.trial_clip,
        skip_above=args.skip_above, warmup=args.warmup, adam_b2=args.adam_b2, adam_eps=args.adam_eps,
        action_noise=action_noise, noise_schedule=noise_schedule, discount=args.discount,
        weight_l2_cost=args.weight_l2_cost, jacobian_cost=args.jacobian_cost, jacobian_probes=args.jacobian_probes)
    params = [init_params(networks, env, s) for s in seeds]
    values = [p[2] for p in params]
    state = jax.jit(jax.vmap(init))(stack([p[1] for p in params]), stack([p[0] for p in params]), jp.asarray(seeds))
    chunk_v = jax.jit(jax.vmap(lambda st: chunk(st, args.eval_every)), donate_argnums=0)
    evaluate_v = jax.jit(jax.vmap(evaluate))

    if args.bench:
        t0 = time.time()
        state, m = chunk_v(state)
        jax.block_until_ready(m)
        t_compile = time.time() - t0
        t0 = time.time()
        for _ in range(args.bench):
            state, m = chunk_v(state)
        jax.block_until_ready(m)
        dt = (time.time() - t0) / (args.bench * args.eval_every)
        stats = jax.devices()[0].memory_stats() or {}
        print(f"BENCH networks={len(seeds)} batch={args.batch} remat={not args.no_remat} unroll={args.unroll} "
              f"eval_every={args.eval_every} first_chunk_s={t_compile:.1f} s_per_update={dt:.4f} "
              f"network_updates_per_s={len(seeds) / dt:.2f} "
              f"peak_gpu_GB={stats.get('peak_bytes_in_use', 0) / 1e9:.2f} "
              f"reward={np.asarray(m['reward']).round(4).tolist()}", flush=True)
        return

    if codol:
        regime_name = (("codolpm" if pm else "codol") + (f"-m{args.arm_scale:g}" if args.arm_scale != 1.0 else "")
                       + (f"-cn{args.command_noise:g}" if args.command_noise else "")
                       + ("-noise" if args.codol_noise == "rl" else "") + ("-rlsched" if args.noise_schedule else "")
                       + ("-disc" if args.discount else "") + ("-pinit" if paper_init else "")
                       + (f"-d{args.delay}" if args.delay else "")
                       + (f"-sn{args.sensory_noise:g}" if args.sensory_noise else ""))
    else:
        regime_name = args.regime + ("-noise" if args.command_noise > 0 else "")
    regime_name += (f"-ac{args.activity_cost:g}" if args.activity_cost != 0.01 else "") + args.regime_suffix + "-sl"
    task_dir = env._config.task if codol else TASK
    run_dirs = []
    for s, (_, _, _, config, _) in zip(seeds, built):
        run_name = f"{BODY}__gru{args.hidden}__{regime_name}__s{s}{args.tag}"
        run_dir = CKPT_ROOT / BODY / task_dir / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        config.update(
            run_id=run_name, start_time=datetime.now().isoformat(), jax_devices=[str(d) for d in jax.devices()],
            trainer={"kind": "supervised_bptt", **vars(args), "seed": s, "seeds_trained_together": seeds,
                     "episode_steps": T,
                     "loss": ("-mean(discount^t * reward)" if args.discount else "-mean(reward)")
                            + " + activity_cost*mean(h^2) + activity_derivative_cost*mean(dh^2)"
                             + (" - mean(straight-through term, value 0)" if args.st_width > 0 else "")
                             + (" + weight_l2_cost*R_L2" if args.weight_l2_cost else "")
                             + (" + jacobian_cost*R_J" if args.jacobian_cost else "")},
            study={"project": "rnn-sysid", "experiment": "exp_36", "regime": args.regime, "force_radius_N": force_radius,
                   "command_noise_std": args.command_noise, "center_pull": args.center_pull,
                   "center_pull_w": 0.0 if codol else env.center_pull_w,
                   "varbody": {"inertia_scale": mn_env.VARBODY_INERTIA_SCALE, "damping": mn_env.VARBODY_DAMPING,
                               "f0_scale": mn_env.VARBODY_F0_SCALE} if args.regime == "varbody" else None,
                   "highfb": {"rate_hz": HIGHFB_RATE_HZ, "len_steps": HIGHFB_LEN_STEPS, "force_frac": HIGHFB_FORCE_FRAC}
                   if args.regime == "highfb" else None,
                   **({"task": task_dir, "action_noise_std": action_noise,
                       "action_noise_hold_steps": mn_codol.NOISE_HOLD, "init": args.codol_init} if codol else {}),
                   **({"arm_scale": args.arm_scale} if args.arm_scale != 1.0 else {}),
                   **({"sensory_delay_steps": args.delay} if args.delay else {}),
                   **({"sensory_noise_level": args.sensory_noise, "sensory_noise_sd_file": args.sensory_noise_sd}
                      if args.sensory_noise else {}),
                   **({"noise_schedule": json.loads(open(args.noise_schedule).read())["std"],
                       "noise_schedule_progress": json.loads(open(args.noise_schedule).read())["progress"]}
                      if args.noise_schedule else {})},
            provenance={"mta": mta_train._git_provenance(), "rnn_sysid": "not a git repository",
                        "packages": mta_train._package_versions(), "slurm": mta_train._slurm_provenance(), "argv": sys.argv})
        (run_dir / "config.json").write_text(json.dumps(config, indent=2, default=str))
        run_dirs.append(run_dir)
    print(f"run_dirs={[str(d) for d in run_dirs]}\nargs={vars(args)}\ndevices={jax.devices()}", flush=True)

    def save(name):
        host = jax.device_get((state["normalizer"], state["policy"]))
        for i, run_dir in enumerate(run_dirs):
            with open(run_dir / name, "wb") as f:
                pickle.dump((index(host[0], i), index(host[1], i), values[i]), f)

    save("params_init.pkl")
    fields, rows, t0 = None, None, time.time()
    for it in range(args.eval_every, args.updates + 1, args.eval_every):
        state, m = chunk_v(state)
        ev = evaluate_v(state)
        m, ev = jax.device_get((m, ev))
        elapsed = time.time() - t0
        rows = []
        for i, run_dir in enumerate(run_dirs):
            row = {"update": it, "time": elapsed, "trials": it * args.batch,
                   **{k: float(v[i]) for k, v in m.items()}, **{k: float(v[i]) for k, v in ev.items()}}
            row["episode_reward"] = row["reward"] * T        # comparable to the RL logs' eval/episode_reward
            if fields is None:
                fields = list(row)
            if it == args.eval_every:
                with open(run_dir / "metrics.csv", "w", newline="") as f:
                    csv.DictWriter(f, fields).writeheader()
            with open(run_dir / "metrics.csv", "a", newline="") as f:
                csv.DictWriter(f, fields).writerow(row)
            rows.append(row)
        print(f"update={it} time={elapsed:.0f}s " + " | ".join(
            f"s{s}: R={r['reward']:.3f} test_R={r['test_reward']:.0f} succ={r['test_success']:.2f} "
            f"d={100 * r['test_final_dist']:.2f}cm skip={r['skipped']:.0f}/{r['skipped_large']:.0f} "
            f"gmax={r['grad_norm_max']:.3g}" for s, r in zip(seeds, rows)), flush=True)
        if it % args.ckpt_every == 0:
            save(f"params_step_{it}.pkl")
    save("params_final.pkl")
    stats = jax.devices()[0].memory_stats() or {}
    for run_dir, row in zip(run_dirs, rows):
        (run_dir / "summary.json").write_text(json.dumps(
            {"training_time_s": time.time() - t0, "networks_trained_together": len(seeds),
             "peak_gpu_bytes": stats.get("peak_bytes_in_use"), "final": row,
             "end_time": datetime.now().isoformat()}, indent=2))
    print(f"done in {time.time() - t0:.0f}s, peak GPU memory {stats.get('peak_bytes_in_use', 0) / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
