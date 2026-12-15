"""Feedback-reliance controller training (Experiment 1 arm route; doc section 4.4).

Wraps the MTA recurrent-PPO trainer (`motor_task_alignment.train.main`; recurrent PPO from ../brax). The
plant is the JAX MotorNet arm (`mn_env.MotorNetReachingEnv`, exp_36), swapped in for MTA's MuJoCo env, and
MTA's `training_wrapper` is swapped so the training env exposes the policy to one disturbance regime:

  base    no extra disturbance (the v3 recipe; used for GRU-64 baselines)
  lowfb   white Gaussian noise on the sensory observation channels (feedback is unreliable)
  highfb  random hand force pulses (unpredictable mechanical disturbances to correct)
  varbody a different body every training episode (`mn_env.BodyVariationEnv`; exp_36); eval on the nominal body

Architecture, reward, effort cost and observation channels are identical across regimes.
Feedback reliance is measured after training from perturbation responses; the regime label
alone does not establish it.

`--task codol` trains on the second task, the random reach of Codol et al. (`mn_codol.CodolReachEnv`;
docs/codol_task_spec.md), with `--regime base` only; the run's regime name is `codol` and its checkpoint
directory `checkpoints/motornet/2link_muscle_mn/codol_reach/`. The PPO recipe is the same as for the existing task.
`--codol-init paper` starts from the paper's initialization (recurrent gain 2, all six command biases -10;
`mn_codol.PAPER_INIT_PPO`, `mn_codol.paper_init_networks`); the regime name is then `codol-pinit`.
`--task codol --delay d` (exp_55): the policy's whole observation (all 19 channels) is the one from d control steps
ago (`DisturbanceEnv`; obs[0] for the first d steps; the critic's privileged observation is not delayed), in the
training and the evaluation env; regime name `codol-d<d>`, `sensory_delay_steps` in config.json `study`, which
`mn_env.load_checkpoint` reads to apply the same delay at evaluation and recording.
`--task codol --sensory-noise L --sensory-noise-sd FILE` (exp_57): training-time Gaussian noise, redrawn every step, on
the arm-state channels of the policy observation (`rnn_sysid.sensory_noise`), training env only (brax's evaluation env
and the critic's privileged observation are clean); regime name gets -sn<L>; meta keys sn / sn_sd (evaluation and
recording ignore them).

Usage:
  python -m rnn_sysid.train_variants --regime lowfb --hidden 64 --seed 0 [--total-steps N]
  python -m rnn_sysid.train_variants --task codol --regime base --seed 0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jp
import numpy as np

MTA_ROOT = Path(__file__).resolve().parents[3] / "motor-task-alignment"
CKPT_ROOT = Path(__file__).resolve().parents[2] / "checkpoints" / "motornet"   # networks trained on the JAX arm
BODY = "2link_muscle_mn"

# Sensory-noise std per observation channel for lowfb (physical units, pre-normalization):
# qpos (rad), qvel (rad/s), target-finger xy (m). Index map for the reacher obs is
# [qpos(2), qvel(2), target-finger(3: x, y, z), go_cue(1)].
LOWFB_NOISE = {"qpos": 0.03, "qvel": 0.3, "tf": 0.015}
# highfb force pulses: Poisson onsets at this rate, duration uniform in steps, magnitude
# uniform in [0, frac * force radius], uniformly random direction in the plane.
HIGHFB_RATE_HZ = 1.5
HIGHFB_LEN_STEPS = (5, 10)
HIGHFB_FORCE_FRAC = 0.5


# exp_41 rung 3 (--a2c): the recipe's number of parallel envs (MTA default for this body), one minibatch of all of them
A2C_NUM_ENVS = 8192


# Exp 32: noise on one sense only, twice the lowfb level, so the network learns to rely on the other sense.
# lowprop: noisy joint angles/velocities (relies on vision); lowvis: noisy target-hand offset (relies on proprioception).
SINGLE_SENSE_GAIN = 2.0
NOISY_REGIMES = ("lowfb", "lowprop", "lowvis")


def obs_noise_std(n_obs: int, regime: str = "lowfb", gain: float | None = None) -> np.ndarray:
    std = np.zeros(n_obs, np.float32)
    g = 1.0 if regime == "lowfb" else (SINGLE_SENSE_GAIN if gain is None else gain)
    if regime in ("lowfb", "lowprop"):
        std[0:2] = g * LOWFB_NOISE["qpos"]
        std[2:4] = g * LOWFB_NOISE["qvel"]
    if regime in ("lowfb", "lowvis"):
        std[4:6] = g * LOWFB_NOISE["tf"]
    return std


class DisturbanceEnv:
    """Wrapper of `mn_env.MotorNetReachingEnv` adding the training-time disturbance for one regime.

    Randomness is derived from the per-episode `info["rng"]` folded with the step count, so
    every episode (full_reset=True) draws a new disturbance sequence."""

    def __init__(self, env, regime: str, force_radius: float, delay: int = 0, noise_gain: float | None = None):
        self.env = env
        self.regime = regime
        self.delay = int(delay)                 # sensory delay in control steps (whole observation)
        self.force_radius = float(force_radius)
        self.noise_std = jp.asarray(obs_noise_std(env.observation_size["state"], regime, noise_gain))
        self.p_onset = HIGHFB_RATE_HZ * env.dt

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _noisy(self, obs, rng):
        if self.regime not in NOISY_REGIMES:
            return obs
        state = obs["state"] + self.noise_std * jax.random.normal(rng, obs["state"].shape)
        return {**obs, "state": state}

    def reset(self, rng):
        state = self.env.reset(rng)
        info = {**state.info, "dist_left": jp.array(0, jp.int32), "dist_force": jp.zeros(2)}
        key = jax.random.fold_in(info["rng"], 10_000)
        obs = self._noisy(state.obs, key)
        if self.delay:
            info["obs_buf"] = jp.broadcast_to(obs["state"], (self.delay,) + obs["state"].shape)
        return state.replace(info=info, obs=obs)

    def _delayed(self, obs, info):
        """Push the current observation, return the one from `delay` steps ago."""
        if not self.delay:
            return obs, info
        buf = info["obs_buf"]
        out = buf[0]
        info = {**info, "obs_buf": jp.concatenate([buf[1:], obs["state"][None]], 0)}
        return {**obs, "state": out}, info

    def step(self, state, action):
        info = dict(state.info)
        key = jax.random.fold_in(info["rng"], info["step_count"] + 20_000)
        k_on, k_len, k_mag, k_dir, k_obs = jax.random.split(key, 5)
        data = state.data
        if self.regime == "highfb":
            start = (info["dist_left"] == 0) & (jax.random.uniform(k_on) < self.p_onset)
            length = jax.random.randint(k_len, (), HIGHFB_LEN_STEPS[0], HIGHFB_LEN_STEPS[1] + 1)
            mag = jax.random.uniform(k_mag) * HIGHFB_FORCE_FRAC * self.force_radius
            ang = jax.random.uniform(k_dir) * 2 * jp.pi
            f_new = mag * jp.array([jp.cos(ang), jp.sin(ang)])
            info["dist_force"] = jp.where(start, f_new, info["dist_force"])
            info["dist_left"] = jp.where(start, length, info["dist_left"])
            on = info["dist_left"] > 0
            data = data.replace(hand_force=jp.where(on, info["dist_force"], jp.zeros(2)))
            info["dist_left"] = jp.maximum(info["dist_left"] - 1, 0)
        new = self.env.step(state.replace(data=data, info=info), action)
        new_info = {**new.info, "dist_left": info["dist_left"], "dist_force": info["dist_force"]}
        if self.delay:
            new_info["obs_buf"] = info["obs_buf"]
        obs, new_info = self._delayed(self._noisy(new.obs, k_obs), new_info)
        return new.replace(info=new_info, obs=obs)


class CriticInfoEnv:
    """Appends to the critic's observation (`privileged_state`; the policy's `state` is unchanged) the time in the
    trial (step_count / episode length) and, with `body=True`, the episode's body draw of `mn_env.BodyVariationEnv`
    (log inertia scale, damping / 0.3, log muscle-strength factors; zeros = nominal body when `info` has no draw).
    The MTA critic is a feedforward MLP and otherwise does not see the time in the trial or the body."""

    def __init__(self, env, episode_length: int, body: bool):
        self.env, self.episode_length, self.body = env, float(episode_length), body

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _aug(self, state):
        info = state.info
        extra = [jp.reshape(info["step_count"] / self.episode_length, (1,)).astype(jp.float32)]
        if self.body:
            b = info.get("body")
            if b is None:
                extra.append(jp.zeros(8, jp.float32))
            else:
                extra.append(jp.concatenate([jp.log(b["inertia_scale"])[None], (b["damping"] / 0.3)[None],
                                             jp.log(b["f0_scale"])]).astype(jp.float32))
        priv = jp.concatenate([state.obs["privileged_state"]] + extra)
        return state.replace(obs={**state.obs, "privileged_state": priv})

    def reset(self, rng):
        return self._aug(self.env.reset(rng))

    def step(self, state, action):
        return self._aug(self.env.step(state, action))

    @property
    def observation_size(self):
        size = dict(self.env.observation_size)
        size["privileged_state"] += 1 + (8 if self.body else 0)
        return size


def parse_ppo_overrides(items, cls):
    """["learning_rate=1e-4", "lr_schedule=LINEAR", ...] -> dict of PPOOverrides fields (numbers parsed; "none" -> None)."""
    import dataclasses
    fields = {f.name for f in dataclasses.fields(cls)}
    out = {}
    for item in items:
        key, _, text = item.partition("=")
        if key not in fields:
            raise SystemExit(f"--ppo: {key!r} is not a PPOOverrides field")
        if text.lower() == "none":
            val = None
        else:
            try:
                val = int(text)
            except ValueError:
                try:
                    val = float(text)
                except ValueError:
                    val = text
        out[key] = val
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["center_out", "codol", "codol_pm"], default="center_out",
                    help="center_out: the existing delayed centre-out task; codol: the random reach of Codol et al. "
                         "(mn_codol; --regime base only); codol_pm: the same task on the point mass "
                         "(mn_pointmass, exp_39; regime name codolpm)")
    ap.add_argument("--codol-init", choices=["project", "paper"], default="project",
                    help="--task codol: the project's initialization or the paper's (recurrent gain 2, command "
                         "biases -10; regime name codol-pinit)")
    ap.add_argument("--regime", choices=["base", "varbody", "lowfb", "highfb", "lowprop", "lowvis"], required=True)
    ap.add_argument("--arm-scale", type=float, default=1.0,
                    help="--task codol: train (and evaluate) on mn_codol.scaled_arm(s), both link masses and inertias "
                         "x s (exp_53; regime name gets -m<s>; default 1 = the standard arm)")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--total-steps", type=int, default=1_500_000_000)
    ap.add_argument("--tag", default="")
    ap.add_argument("--delay", type=int, default=0, help="sensory delay in 10 ms control steps")
    ap.add_argument("--sensory-noise", type=float, default=0.0,
                    help="--task codol: training-time sensory noise level on the arm-state channels (exp_57; "
                         "rnn_sysid.sensory_noise; regime name gets -sn<L>; default 0 = none)")
    ap.add_argument("--sensory-noise-sd", default=None,
                    help="per-channel SD file for --sensory-noise (scripts/exp57_sensory_noise.py obs_sd)")
    ap.add_argument("--noise-gain", type=float, default=None, help="single-sense noise as a multiple of the lowfb level (lowprop/lowvis; default 2)")
    ap.add_argument("--activity-cost", type=float, default=0.01, help="L2 penalty on hidden activity (v3 recipe: 0.01)")
    ap.add_argument("--fixed-timing", action="store_true",
                    help="train with the test timing (target at 0.5 s, go cue at 1.0 s) instead of sampled delays")
    ap.add_argument("--recurrent-gain", type=float, default=1.0, help="init gain of hidden->hidden weights (v3 recipe: 1.0)")
    ap.add_argument("--activity-derivative-cost", type=float, default=0.1, help="penalty on activity change (v3 recipe: 0.1)")
    ap.add_argument("--entropy-final", type=float, default=None,
                    help="anneal the entropy bonus linearly from ent_coef (0.005) to this value (default: constant)")
    ap.add_argument("--ppo", nargs="*", default=[], metavar="FIELD=VALUE",
                    help="further PPOOverrides fields, e.g. --ppo learning_rate=1e-4 lr_final=1e-6 num_envs=16384 "
                         "(override the recipe values below)")
    ap.add_argument("--critic-info", action="store_true",
                    help="append the time in the trial (and in varbody the body draw) to the critic's observation")
    ap.add_argument("--center-pull", type=float, default=0.0,
                    help="centre-pull reward inside the target after the go cue, as a fraction of the per-step "
                         "inside-target reward (mn_env.MotorNetReachingEnv center_pull; 0: off)")
    ap.add_argument("--fixed-std", type=float, default=None,
                    help="sample actions with this constant pre-sigmoid SD instead of the learned noise scale "
                         "(rl_noise.fixed_std_networks; regime name gets -fs<std>; default: learned)")
    ap.add_argument("--a2c", action="store_true",
                    help="exp_41 rung 3: one gradient step per batch (update_epochs 1, num_minibatches 1, batch_size = "
                         "num_envs) and no ratio clipping (clip_eps 1e9); critic, GAE and the rest of the recipe "
                         "unchanged; regime name gets -a2c")
    ap.add_argument("--regime-suffix", default="",
                    help="appended to the regime name (e.g. -noclip) when --ppo overrides change the learner, so the "
                         "variant gets a cell name of its own (exp_41 rung 3.5; default: none)")
    ap.add_argument("--log-policy-change", action="store_true",
                    help="exp_42: also log per-batch policy change (approx KL, fraction of clipped ratios; "
                         "rnn_sysid.ppo_diag) into metrics_history.pkl; the loss and its gradients are unchanged")
    ap.add_argument("--critic-lr", nargs=2, type=float, default=None, metavar=("LR0", "LR_FINAL"),
                    help="exp_51: the critic's own linear learning-rate schedule LR0 -> LR_FINAL; the policy keeps "
                         "learning_rate -> lr_final (rnn_sysid.split_lr; needs lr_schedule LINEAR). Default: one "
                         "learning rate for policy and critic, as brax")
    ap.add_argument("--weight-l2-cost", type=float, default=0.0,
                    help="exp_52: + this x R_L2 (sum of squares of the GRU input kernels and the command readout "
                         "kernel; rnn_sysid.sussillo_reg) in the PPO loss (default 0: off)")
    ap.add_argument("--jacobian-cost", type=float, default=0.0,
                    help="exp_52: + this x R_J (mean ||dF/dh||_F^2 over the minibatch's states, Hutchinson estimate; "
                         "rnn_sysid.sussillo_reg) in the PPO loss (default 0: off)")
    ap.add_argument("--jacobian-probes", type=int, default=4, help="exp_52: random probes per state for R_J")
    ap.add_argument("--reg-measure", action="store_true",
                    help="exp_52: log the regularizer values and the gradient norms of each loss term (slow; for "
                         "setting the coefficients)")
    args = ap.parse_args()
    pm = args.task == "codol_pm"
    if pm and args.codol_init != "project":
        raise SystemExit("--task codol_pm takes --codol-init project only")
    codol = args.task in ("codol", "codol_pm")
    if codol and (args.regime != "base" or args.noise_gain is not None or args.fixed_timing
                  or args.critic_info or args.center_pull):
        raise SystemExit("--task codol takes --regime base and none of --noise-gain, --fixed-timing, "
                         "--critic-info (its critic already sees the time in the trial), --center-pull")
    if args.delay and args.task != "codol" and codol:
        raise SystemExit("--delay with a Codol task is for --task codol (the arm) only")
    paper_init = args.codol_init == "paper"
    if paper_init and (not codol or args.recurrent_gain != 1.0):
        raise SystemExit("--codol-init paper is for --task codol and sets the recurrent gain itself")
    if args.arm_scale != 1.0 and args.task != "codol":
        raise SystemExit("--arm-scale is for --task codol")
    if args.sensory_noise and (args.task != "codol" or not args.sensory_noise_sd):
        raise SystemExit("--sensory-noise is for --task codol and needs --sensory-noise-sd")

    from motor_task_alignment import train as mta_train
    from rnn_sysid import mn_arm, mn_codol, mn_env

    force_radius = mn_env.force_radius_N(mn_arm.Arm())
    task_name = mn_codol.TASK if codol else "train_center_out"
    if pm:
        from rnn_sysid import mn_pointmass
        task_name = mn_pointmass.TASK

    # MTA's trainer builds its env as env_module.ReachingEnv(body_model=, task=, config_overrides=)
    def make_env(body_model, task, config_overrides=None):
        if pm and task == task_name:
            return mn_pointmass.CodolPointMassEnv(config_overrides=config_overrides)
        if task == mn_codol.TASK:
            arm = mn_codol.scaled_arm(args.arm_scale) if args.arm_scale != 1.0 else None
            return mn_codol.CodolReachEnv(arm=arm, config_overrides=config_overrides)
        return mn_env.MotorNetReachingEnv(task, config_overrides=config_overrides, center_pull=args.center_pull)

    mta_train.env_module.ReachingEnv = make_env
    if paper_init:   # all six command biases -10 (MTA's output_bias_init sets only three; see mn_codol)
        orig_factory = mta_train.make_network_factory
        mta_train.make_network_factory = lambda **kw: (
            lambda *a, **k: mn_codol.paper_init_networks(orig_factory(**kw)(*a, **k)))
    if args.fixed_std is not None:   # constant sampling SD; the network and its starting weights are unchanged
        from rnn_sysid import rl_noise
        fs_factory = mta_train.make_network_factory
        mta_train.make_network_factory = lambda **kw: (
            lambda *a, **k: rl_noise.fixed_std_networks(fs_factory(**kw)(*a, **k), args.fixed_std))
    orig_wrapper = mta_train.training_wrapper
    n_wrapped = [0]

    def wrapper(env, episode_length, action_repeat=1, randomization_fn=None):
        # brax recurrent_ppo.train wraps the training env first, then the eval env (train.py:597, :1050)
        n_wrapped[0] += 1
        if args.regime == "varbody":
            if n_wrapped[0] == 1:          # body draws in training only; eval runs on the nominal body
                env = mn_env.BodyVariationEnv(env)
            if args.critic_info:
                env = CriticInfoEnv(env, episode_length, body=True)
            return orig_wrapper(env, episode_length, action_repeat, randomization_fn)
        if args.fixed_timing:   # predictable cue timing: room for anticipatory (preparatory) dynamics
            env._task.delay_tg_range_s = (0.5, 0.5)
            env._task.delay_go_range_s = (1.0, 1.0)
        if args.regime != "base" or args.delay:
            env = DisturbanceEnv(env, args.regime, force_radius, args.delay, args.noise_gain)
        if args.sensory_noise and n_wrapped[0] == 1:   # exp_57: training env only; brax's eval env stays clean
            from rnn_sysid import sensory_noise
            env = sensory_noise.wrap(env, args.sensory_noise, args.sensory_noise_sd)
        if args.critic_info:
            env = CriticInfoEnv(env, episode_length, body=False)
        return orig_wrapper(env, episode_length, action_repeat, randomization_fn)

    mta_train.training_wrapper = wrapper

    regime_name = (("codolpm" if pm else "codol") if codol else args.regime) + (
        f"-m{args.arm_scale:g}" if args.arm_scale != 1.0 else "") + ("-pinit" if paper_init else "") + (
        f"-d{args.delay}" if args.delay else "") + (
        f"-sn{args.sensory_noise:g}" if args.sensory_noise else "") + (
        f"-ac{args.activity_cost:g}" if args.activity_cost != 0.01 else "") + (
        f"-rg{args.recurrent_gain:g}" if args.recurrent_gain != 1.0 else "") + (
        f"-adc{args.activity_derivative_cost:g}" if args.activity_derivative_cost != 0.1 else "") + (
        "-fixed" if args.fixed_timing else "") + (
        f"-g{args.noise_gain:g}" if args.noise_gain is not None else "") + (
        f"-fs{args.fixed_std:g}" if args.fixed_std is not None else "") + ("-a2c" if args.a2c else "") + args.regime_suffix
    # noise_gain is recorded in the run name (-g suffix), not in meta: MTA passes meta as a string and
    # first tests it as a file path, which fails above 255 characters.
    run_name = f"{BODY}__gru{args.hidden}__{regime_name}__s{args.seed}{args.tag}"
    meta = {"plant": "mn_arm", "regime": args.regime, "sensory_delay_steps": args.delay, "activity_cost": args.activity_cost, "fixed_timing": args.fixed_timing, "force_radius_N": round(force_radius, 3),
            "lowfb_noise": LOWFB_NOISE, "highfb": {"rate_hz": HIGHFB_RATE_HZ, "len_steps": HIGHFB_LEN_STEPS,
                                                   "force_frac": HIGHFB_FORCE_FRAC}}
    if args.center_pull:
        meta["center_pull"] = args.center_pull
    if args.regime == "varbody":    # the disturbance settings do not apply; the body ranges do
        del meta["lowfb_noise"], meta["highfb"]
        meta["varbody"] = [mn_env.VARBODY_INERTIA_SCALE, mn_env.VARBODY_DAMPING, mn_env.VARBODY_F0_SCALE]
    if codol:                       # no disturbance; the task is recorded instead
        del meta["lowfb_noise"], meta["highfb"], meta["fixed_timing"], meta["sensory_delay_steps"]
        meta["task"] = task_name
        if pm:
            meta["plant"] = "mn_pointmass"
        if paper_init:
            meta["init"] = "paper"
        if args.arm_scale != 1.0:
            meta["arm_scale"] = args.arm_scale
        if args.delay:              # exp_55: whole policy observation delayed (DisturbanceEnv); critic sees the present
            meta["sensory_delay_steps"] = args.delay
        if args.sensory_noise:      # exp_57: training-time sensory noise (training env only)
            meta["sn"] = args.sensory_noise
            meta["sn_sd"] = args.sensory_noise_sd
    if args.fixed_std is not None:
        meta["fixed_std"] = args.fixed_std
    if args.a2c:
        meta["learner"] = "a2c"
    if args.critic_lr is not None:
        meta["critic_lr"] = args.critic_lr
    sussillo = args.weight_l2_cost or args.jacobian_cost or args.reg_measure
    if sussillo:
        meta["sus"] = [args.weight_l2_cost, args.jacobian_cost, args.jacobian_probes]
    study_meta = json.dumps(meta, separators=(",", ":"))
    assert len(study_meta) < 255, f"study_meta is {len(study_meta)} characters; MTA tests it as a file path first"
    ppo = dict(hidden_dim=args.hidden, rnn_type="gru", orthogonal_gain=2.0,
               recurrent_gain=args.recurrent_gain, activity_cost=args.activity_cost,
               activity_derivative_cost=args.activity_derivative_cost,
               num_evals=31, ent_coef=0.005, output_bias_init=0.0,
               lr_schedule="LINEAR", lr_final=1e-5,
               **({"entropy_schedule": "linear", "entropy_final": args.entropy_final}
                  if args.entropy_final is not None else {}))
    if paper_init:
        ppo.update(mn_codol.PAPER_INIT_PPO)
    if args.a2c:   # the batch of one iteration (num_envs x num_steps) is used once, in one minibatch
        ppo.update(update_epochs=1, num_minibatches=1, batch_size=A2C_NUM_ENVS, clip_eps=1e9)
    ppo.update(parse_ppo_overrides(args.ppo, mta_train.PPOOverrides))
    if args.a2c:
        assert ppo["batch_size"] == ppo.get("num_envs", A2C_NUM_ENVS) and ppo["num_minibatches"] == 1, ppo
    cfg = mta_train.TrainConfig(
        body_model=BODY, task=task_name, seed=args.seed, total_timesteps=args.total_steps,
        run_name=run_name, output_root=CKPT_ROOT, study_meta=study_meta, render_final=False,
        # v3 recipe (MTA frozen/recipe_decisions_v3.json; argv of gru256__s20/config.json)
        ppo=mta_train.PPOOverrides(**ppo),
        # the inside-target bonus belongs to the existing task's reward; the Codol env takes no overrides
        env=mta_train.EnvOverrides() if codol else mta_train.EnvOverrides(inside_bonus_weight=1.0),
    )
    print(f"regime={args.regime} hidden={args.hidden} seed={args.seed} force_radius={force_radius:.2f} N "
          f"center_pull={args.center_pull}" + (f" task={task_name}" if codol else ""))
    # MTA's trainer appends to metrics.csv; a restarted run would concatenate two training curves
    (CKPT_ROOT / BODY / task_name / run_name / "metrics.csv").unlink(missing_ok=True)
    if args.log_policy_change:
        from rnn_sysid import ppo_diag
        ppo_diag.install()
        ppo_diag.install_print()
    if args.critic_lr is not None:
        import dataclasses
        from motor_task_alignment import defaults
        from rnn_sysid import split_lr
        res = defaults.resolve_ppo_kwargs(BODY, dataclasses.asdict(cfg.ppo))
        assert res["lr_schedule"] == "LINEAR", res["lr_schedule"]
        actor = (res["learning_rate"], res["lr_final"])
        print(f"split learning rates: actor {actor[0]:g} -> {actor[1]:g}, critic {args.critic_lr[0]:g} -> "
              f"{args.critic_lr[1]:g}", flush=True)
        split_lr.install(actor, args.critic_lr)
    if sussillo:
        from rnn_sysid import sussillo_reg
        print(f"sussillo regularizers: weight_l2_cost {args.weight_l2_cost:g} jacobian_cost {args.jacobian_cost:g} "
              f"probes {args.jacobian_probes} activity_cost {args.activity_cost:g} measure {args.reg_measure}", flush=True)
        sussillo_reg.install(args.weight_l2_cost, args.jacobian_cost, args.jacobian_probes, args.reg_measure)
        sussillo_reg.install_print()
    mta_train.main(cfg)


if __name__ == "__main__":
    main()
