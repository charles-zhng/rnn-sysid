"""JAX port of MotorNet's point-mass effector (ReluPointMass24 = PointMass skeleton + 4 ReluMuscle actuators in an
"X"), with the settings of Codol et al. (bioRxiv 10.1101/2024.10.04.616712, v3 Methods), and task 2 (their random
reaches, `mn_codol`) on it.

Ported from MotorNet v0.3.0 (motornet/{effector,skeleton,muscle}.py, commit ad60674). Pure functions of one body
(no batch axis), differentiable in reverse mode.

    state = ArmState-like (q[2] position (m), qd[2] velocity (m/s), act[4] activations)
    step(p, state, u[4] in [0, 1], hand_force[2] (N)) -> state after one control step (n_ministeps Euler steps)

Muscle order (MotorNet): upper right, upper left, lower right, lower left; muscle i pulls the mass toward its anchor.
Paper settings: mass 3.25 kg, maximum isometric force 1000 N, time constants 10 / 40 ms, anchors at [+-4, +-4] m,
the mass constrained to [-1, 1] m in x and y. MotorNet's ReluPointMass24 class puts the anchors at +-2 m; the
paper states +-4 m, used here. With ReluMuscle the force is activation x f0 exactly (MotorNet computes it from the
new activation, so there is no lag) and l0_ce = vmax = 1, so proprioception is in metres and m/s.
Integration: Euler with 5 ministeps of 2 ms, as the project's arm port (MotorNet's default is one 10 ms step).

`CodolPointMassEnv` is `mn_codol.CodolReachEnv` with this body: start and target drawn uniformly in the 2 x 2 m
space; obs["state"] = [go cue, position x y, start x y, target x y, 4 muscle lengths (m), 4 lengthening velocities
(m/s)] (15); privileged_state adds objective - position, hold count / 80, step / 500 (19); 4 commands.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional

import jax
import jax.numpy as jp
import numpy as np
from ml_collections import config_dict
from mujoco_playground._src import mjx_env

from rnn_sysid import mn_codol
from rnn_sysid.mn_arm import ArmState
from rnn_sysid.mn_env import ArmData, safe_norm

TASK = "codol_reach_pm"


class PointMass(NamedTuple):
    mass: float = 3.25                                       # kg (paper: 1.82 + 1.43)
    anchors: tuple = ((4.0, 4.0), (-4.0, 4.0), (4.0, -4.0), (-4.0, -4.0))   # m: UR, UL, LR, LL
    f0: tuple = (1000.0, 1000.0, 1000.0, 1000.0)             # maximum isometric force (N)
    q_lo: tuple = (-1.0, -1.0)                               # position bounds (m)
    q_hi: tuple = (1.0, 1.0)
    tau_act: float = 0.01
    tau_deact: float = 0.04
    min_act: float = 0.0
    dt: float = 0.01
    n_ministeps: int = 5


PAPER = PointMass()


def geometry(p: PointMass, q, qd):
    """Musculotendon length (4,), lengthening velocity (4,), moment arms (2, 4) = d length / d q."""
    d = q[None, :] - jp.asarray(p.anchors)                     # (4, 2) anchor -> mass
    length = jp.sqrt(jp.sum(d ** 2, 1))
    moment = (d / length[:, None]).T
    return length, qd @ moment, moment


def activation_rate(p: PointMass, u, act):
    u, act = jp.clip(u, p.min_act, 1.0), jp.clip(act, p.min_act, 1.0)
    scale = 0.5 + 1.5 * act
    return (u - act) / jp.where(u > act, p.tau_act * scale, p.tau_deact / scale)


def ministep(p: PointMass, s, u, hand_force, dt) -> ArmState:
    """One Euler step in MotorNet's order: force from the current activation; position moves with the old velocity;
    velocity into a wall is set to 0 (tested on the new position), then the position is clipped."""
    _, _, moment = geometry(p, s.q, s.qd)
    force = -moment @ (s.act * jp.asarray(p.f0)) + hand_force
    qd = s.qd + dt * force / p.mass
    q = s.q + dt * s.qd
    lo, hi = jp.asarray(p.q_lo), jp.asarray(p.q_hi)
    qd = jp.where(((qd < 0) & (q <= lo)) | ((qd > 0) & (q >= hi)), 0.0, qd)
    act = jp.clip(s.act + dt * activation_rate(p, u, s.act), p.min_act, 1.0)
    return ArmState(jp.clip(q, lo, hi), qd, act)


def step(p: PointMass, s, u, hand_force=None) -> ArmState:
    hand_force = jp.zeros(2) if hand_force is None else hand_force
    u = jp.clip(u, p.min_act, 1.0)
    for _ in range(p.n_ministeps):
        s = ministep(p, s, u, hand_force, p.dt / p.n_ministeps)
    return s


def rest_state(p: PointMass, q) -> ArmState:
    q = jp.asarray(q, dtype=jp.result_type(float))
    return ArmState(q, jp.zeros(2, q.dtype), jp.full(4, p.min_act, q.dtype))


def hand(p: PointMass, q, qd):
    """Same signature as mn_arm.hand: (position, velocity)."""
    return q, qd


def force_radius_N(p: PointMass, q=(0.0, 0.0)) -> float:
    """Largest force (N) the muscles can produce in every direction at position q (as mn_env.force_radius_N)."""
    _, _, moment = geometry(p, jp.asarray(q, jp.float32), jp.zeros(2))
    per_muscle = np.asarray(-moment * jp.asarray(p.f0)).T                 # [4, 2]
    th = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    return float(np.maximum(per_muscle @ np.stack([np.cos(th), np.sin(th)]), 0.0).sum(0).min())


class CodolPointMassEnv(mn_codol.CodolReachEnv):
    """Task 2 on the point mass; same interface as `mn_codol.CodolReachEnv` (`arm` holds the PointMass)."""

    def __init__(self, arm: Optional[PointMass] = None, config_overrides: Optional[Dict[str, Any]] = None):
        config = config_dict.create(task=TASK, ctrl_dt=0.01, sim_dt=0.002, episode_length=mn_codol.EPISODE_STEPS,
                                    action_repeat=1)
        mjx_env.MjxEnv.__init__(self, config, config_overrides)
        n_ministeps = int(round(self._config.ctrl_dt / self._config.sim_dt))
        self.arm = (arm or PAPER)._replace(dt=float(self._config.ctrl_dt), n_ministeps=n_ministeps)
        self._success_radius = mn_codol.TARGET_RADIUS
        f0 = np.asarray(self.arm.f0)
        self._force_unit = jp.array(f0 / np.linalg.norm(f0))
        self._q_lo, self._q_hi = jp.asarray(self.arm.q_lo), jp.asarray(self.arm.q_hi)

    def hand_xy(self, data: ArmData) -> jax.Array:
        return data.qpos

    def _obs(self, data: ArmData, info: Dict[str, Any]) -> Dict[str, jax.Array]:
        pos = data.qpos
        length, velocity, _ = geometry(self.arm, data.qpos, data.qvel)
        go = (info["step_count"] >= mn_codol.GO_STEP).astype(pos.dtype)
        state = jp.concatenate([go[None], pos, info["start_xy"], info["target_xy"], length, velocity])
        extra = jp.stack([info["held"] / mn_codol.HOLD_STEPS,
                          info["step_count"] / mn_codol.EPISODE_STEPS]).astype(pos.dtype)
        return {"state": state, "privileged_state": jp.concatenate([state, self.objective_xy(info) - pos, extra])}

    def reset(self, rng: jax.Array) -> mjx_env.State:
        k_start, k_target, k_info = jax.random.split(rng, 3)
        draw = lambda k: jax.random.uniform(k, (2,), minval=self._q_lo, maxval=self._q_hi)
        s = rest_state(self.arm, draw(k_start))
        data = ArmData(qpos=s.q, qvel=s.qd, act=s.act, hand_force=jp.zeros(2, s.q.dtype))
        info = {"rng": k_info, "start_xy": s.q, "target_xy": draw(k_target),
                "step_count": jp.array(0, jp.int32), "held": jp.array(0, jp.int32),
                "terminated": jp.array(False)}
        metrics = {k: jp.array(0.0) for k in ("success", "objective_distance", "go_cue", "nan")}
        return mjx_env.State(data, self._obs(data, info), jp.array(0.0), jp.array(0.0), metrics, info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        s = step(self.arm, state.data.arm, action, state.data.hand_force)
        data = state.data.replace(qpos=s.q, qvel=s.qd, act=s.act)
        info = dict(state.info)
        info["step_count"] = info["step_count"] + 1
        go = info["step_count"] >= mn_codol.GO_STEP
        dist = safe_norm(self.hand_xy(data) - self.objective_xy(info))
        info["held"] = jp.where(go & (dist < mn_codol.TARGET_RADIUS), info["held"] + 1, 0).astype(jp.int32)
        reward = jp.where(state.info["terminated"], 0.0, self.task_reward(data, action, info))
        info["terminated"] = state.info["terminated"] | (info["held"] >= mn_codol.HOLD_STEPS)
        nan = jp.isnan(data.qpos).any() | jp.isnan(data.qvel).any()
        reward = jp.where(nan, 0.0, reward)
        metrics = {**state.metrics, "success": info["terminated"].astype(jp.float32),
                   "objective_distance": jp.where(nan, 0.0, dist), "go_cue": go.astype(jp.float32),
                   "nan": nan.astype(jp.float32)}
        return mjx_env.State(data, self._obs(data, info), reward, (info["terminated"] | nan).astype(jp.float32),
                             metrics, info)

    @property
    def observation_size(self) -> Dict[str, int]:
        return {"state": 15, "privileged_state": 19}

    @property
    def action_size(self) -> int:
        return 4

    @property
    def xml_path(self) -> str:
        return str(Path(__file__))
