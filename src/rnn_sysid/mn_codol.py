"""Random point-to-point reach of Codol, Krishna, Lajoie, Perich (bioRxiv 10.1101/2024.10.04.616712, July 2025) on
the JAX MotorNet arm (`mn_arm`): the project's second task, beside `mn_env.MotorNetReachingEnv`.
Specification, sources and every difference from the paper: `docs/codol_task_spec.md`.

    start, target  hand positions of joint angles drawn uniformly within the joint limits (independently)
    go cue         at 200 ms (step 20); no catch trials; start and target are shown from the first step
    episode        5 s (500 steps of 10 ms); ends (done = 1) once the hand has been inside the target for
                   800 ms (80 steps) in a row after the go cue; afterwards the reward is 0
    reward         R_t = -g_pos ||x_t - x*_t||_1 - g_ctrl sum_i (u_i f_i / ||f||)^2
                   x*_t = start before the go cue, target after; inside = ||x_t - x*_t|| < 1 cm;
                   g_pos = 0 inside, 1 outside; g_ctrl = 1 inside, 0.03 outside; f = maximum isometric forces
    obs["state"]   [go cue, hand x, y, start x, y, target x, y (m, shoulder frame),
                    6 muscle lengths / optimal length, 6 musculotendon velocities / vmax (MotorNet's scaling)]
    obs["privileged_state"]  state + [x*_t - hand (m), steps held in the target / 80, step / 500] (critic only)

The arm is `mn_arm.Arm` with the paper's muscle settings (no passive force, lmin 0.3, lmax 1.8). `state.data` is
`mn_env.ArmData`; a force written to `data.hand_force` acts on the hand until overwritten, as in the existing env.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import jax
import jax.numpy as jp
import numpy as np
from ml_collections import config_dict
from mujoco_playground._src import mjx_env

from rnn_sysid import mn_arm
from rnn_sysid.mn_env import ArmData, safe_norm

TASK = "codol_reach"            # task name in config.json and the checkpoint directory
CODOL_ARM = mn_arm.Arm(passive=0.0, lmin=0.3, lmax=1.8)


def scaled_arm(s: float) -> mn_arm.Arm:
    """CODOL_ARM with both link masses and both link inertias multiplied by s (exp_53 training arms; the same arms
    experiment 48 tested on, scripts/exp48_task2_four_arms.py::scaled_arm, and arm.with_mechanics of exp_36)."""
    a = CODOL_ARM
    return a if s == 1.0 else a._replace(m1=a.m1 * s, m2=a.m2 * s, i1=a.i1 * s, i2=a.i2 * s)
EPISODE_STEPS = 500             # 5 s
GO_STEP = 20                    # 200 ms
HOLD_STEPS = 80                 # 800 ms inside the target ends the episode
TARGET_RADIUS = 0.01            # m
GAMMA_CTRL_OUT = 0.03           # effort weight outside the target (1 inside)

# Action noise of the paper's supervised learner (variance 0.1 / (1 + e^5) = 6.69e-4, the floor of the RL annealing)
# and the top of the RL annealing (variance 0.1), added to the muscle command and held for U{16..24} steps.
NOISE_STD_PAPER = float(np.sqrt(0.1 / (1.0 + np.exp(5.0))))
NOISE_STD_RL = float(np.sqrt(0.1))
NOISE_HOLD = (16, 24)


# Paper initialization (`--codol-init paper` in both trainers): orthogonal gain 2 on the input, recurrent and output
# weights (the project's recipe already has gain 2 on input and output), output (command) bias -10, other biases 0.
# PAPER_INIT_PPO goes into the PPO kwargs (recorded in config.json; recurrent gain 2); `paper_init_networks` sets the
# bias, because MTA's output_bias_init, under brax's split of the output layer into command and noise-scale halves,
# sets only 3 of the 6 command biases.
PAPER_INIT_PPO = {"recurrent_gain": 2.0, "output_bias_init": -10.0}
PAPER_OUTPUT_BIAS = -10.0


def set_command_bias(policy_params, value: float = PAPER_OUTPUT_BIAS, n: int = 6):
    """policy params with the first n biases of the output layer (the command means) set to `value`."""
    leaves, treedef = jax.tree_util.tree_flatten_with_path(policy_params)
    hits = [i for i, (path, _) in enumerate(leaves)
            if "mean_layer" in jax.tree_util.keystr(path) and jax.tree_util.keystr(path).endswith("['bias']")]
    assert len(hits) == 1, [jax.tree_util.keystr(p) for p, _ in leaves]
    vals = [x for _, x in leaves]
    vals[hits[0]] = vals[hits[0]].at[:n].set(value)
    return jax.tree_util.tree_unflatten(treedef, vals)


def paper_init_networks(networks):
    """`networks` whose policy init sets all six command biases to -10 (`set_command_bias`); apply is unchanged."""
    import dataclasses
    init = networks.policy_network.init
    policy_network = dataclasses.replace(networks.policy_network, init=lambda key: set_command_bias(init(key)))
    return networks.replace(policy_network=policy_network)


def held_noise(key: jax.Array, T: int, n: int, std: float) -> jax.Array:
    """[T, n] Gaussian noise of std `std`, redrawn (all channels at once) after segments of U{16..24} steps."""
    k_len, k_val = jax.random.split(key)
    n_seg = T // NOISE_HOLD[0] + 1
    ends = jp.cumsum(jax.random.randint(k_len, (n_seg,), NOISE_HOLD[0], NOISE_HOLD[1] + 1))
    seg = jp.searchsorted(ends, jp.arange(T), side="right")
    return std * jax.random.normal(k_val, (n_seg, n))[seg]


class CodolReachEnv(mjx_env.MjxEnv):
    """Same interface as `mn_env.MotorNetReachingEnv` (reset/step -> playground State, observation_size,
    action_size, _config, _control_effort, _success_radius, arm). `arm` replaces `CODOL_ARM` entirely."""

    def __init__(self, arm: Optional[mn_arm.Arm] = None, config_overrides: Optional[Dict[str, Any]] = None):
        config = config_dict.create(task=TASK, ctrl_dt=0.01, sim_dt=0.002, episode_length=EPISODE_STEPS,
                                    action_repeat=1)
        super().__init__(config, config_overrides)
        n_ministeps = int(round(self._config.ctrl_dt / self._config.sim_dt))
        self.arm = (arm or CODOL_ARM)._replace(dt=float(self._config.ctrl_dt), n_ministeps=n_ministeps)
        self._success_radius = TARGET_RADIUS
        f0 = np.asarray(self.arm.f0)
        self._force_unit = jp.array(f0 / np.linalg.norm(f0))
        self._q_lo, self._q_hi = jp.asarray(self.arm.q_lo), jp.asarray(self.arm.q_hi)

    # ---- task pieces ----

    def hand_xy(self, data: ArmData) -> jax.Array:
        return mn_arm.hand(self.arm, data.qpos, data.qvel)[0]

    def _control_effort(self, action: jax.Array) -> jax.Array:
        return jp.sum((action * self._force_unit) ** 2)

    def objective_xy(self, info: Dict[str, Any]) -> jax.Array:
        return jp.where(info["step_count"] >= GO_STEP, info["target_xy"], info["start_xy"])

    def task_reward(self, data: ArmData, action: jax.Array, info: Dict[str, Any]) -> jax.Array:
        """R_t before the termination mask (see the module doc)."""
        err = self.hand_xy(data) - self.objective_xy(info)
        inside = safe_norm(err) < TARGET_RADIUS
        return (-jp.where(inside, 0.0, 1.0) * jp.sum(jp.abs(err))
                - jp.where(inside, 1.0, GAMMA_CTRL_OUT) * self._control_effort(action))

    def _obs(self, data: ArmData, info: Dict[str, Any]) -> Dict[str, jax.Array]:
        hand = self.hand_xy(data)
        length, velocity, _ = mn_arm.geometry(self.arm, data.qpos, data.qvel)
        norm_length = mn_arm.muscle_curves(self.arm, length, velocity)[0]     # fibre length / optimal length
        go = (info["step_count"] >= GO_STEP).astype(hand.dtype)
        state = jp.concatenate([go[None], hand, info["start_xy"], info["target_xy"], norm_length,
                                velocity / self.arm.vmax])
        extra = jp.stack([info["held"] / HOLD_STEPS, info["step_count"] / EPISODE_STEPS]).astype(hand.dtype)
        return {"state": state, "privileged_state": jp.concatenate([state, self.objective_xy(info) - hand, extra])}

    # ---- env API ----

    def reset(self, rng: jax.Array) -> mjx_env.State:
        k_start, k_target, k_info = jax.random.split(rng, 3)
        draw = lambda k: jax.random.uniform(k, (2,), minval=self._q_lo, maxval=self._q_hi)
        q_start, q_target = draw(k_start), draw(k_target)
        s = mn_arm.rest_state(self.arm, q_start)
        data = ArmData(qpos=s.q, qvel=s.qd, act=s.act, hand_force=jp.zeros(2, s.q.dtype))
        info = {"rng": k_info, "start_xy": self.hand_xy(data),
                "target_xy": mn_arm.hand(self.arm, q_target, jp.zeros(2))[0],
                "step_count": jp.array(0, jp.int32), "held": jp.array(0, jp.int32),
                "terminated": jp.array(False)}
        metrics = {k: jp.array(0.0) for k in ("success", "objective_distance", "go_cue", "nan")}
        return mjx_env.State(data, self._obs(data, info), jp.array(0.0), jp.array(0.0), metrics, info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        s = mn_arm.step(self.arm, state.data.arm, action, state.data.hand_force)
        data = state.data.replace(qpos=s.q, qvel=s.qd, act=s.act)
        info = dict(state.info)
        info["step_count"] = info["step_count"] + 1
        go = info["step_count"] >= GO_STEP
        dist = safe_norm(self.hand_xy(data) - self.objective_xy(info))
        info["held"] = jp.where(go & (dist < TARGET_RADIUS), info["held"] + 1, 0).astype(jp.int32)
        reward = jp.where(state.info["terminated"], 0.0, self.task_reward(data, action, info))
        info["terminated"] = state.info["terminated"] | (info["held"] >= HOLD_STEPS)
        nan = jp.isnan(data.qpos).any() | jp.isnan(data.qvel).any()
        reward = jp.where(nan, 0.0, reward)
        # keep the keys wrappers add (brax's EpisodeWrapper adds "reward" at reset)
        metrics = {**state.metrics, "success": info["terminated"].astype(jp.float32),
                   "objective_distance": jp.where(nan, 0.0, dist), "go_cue": go.astype(jp.float32),
                   "nan": nan.astype(jp.float32)}
        return mjx_env.State(data, self._obs(data, info), reward, (info["terminated"] | nan).astype(jp.float32),
                             metrics, info)

    # ---- properties ----

    @property
    def observation_size(self) -> Dict[str, int]:
        return {"state": 19, "privileged_state": 23}

    @property
    def action_size(self) -> int:
        return 6

    @property
    def xml_path(self) -> str:
        """The task source file (MTA's trainer hashes it where it hashes the MuJoCo XML)."""
        return str(Path(__file__))

    @property
    def mj_model(self):
        return None

    @property
    def mjx_model(self):
        return None
