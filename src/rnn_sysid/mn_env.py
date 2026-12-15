"""MTA's delayed-reach tasks on the JAX MotorNet arm (`mn_arm`): no MuJoCo physics.

`MotorNetReachingEnv` has the interface of `motor_task_alignment.env.ReachingEnv` (reset/step returning a
playground `State`, `observation_size`, `action_size`, `_config`, `_task`) and reuses MTA's task objects
unchanged, so trial timing, catch trials, reward, observations and metrics are MTA's own code:

    obs["state"] = [shoulder, elbow angle (rad), their velocities (rad/s), target - hand (x, y, z = 0; m), go cue]

`state.data` is an `ArmData` (joint angles, velocities, muscle activations, force on the hand). A force
written to `data.hand_force` acts on the hand during the following control steps until it is overwritten.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, Optional

import flax
import jax
import jax.numpy as jp
import numpy as np
from mujoco_playground._src import mjx_env

from motor_task_alignment import constants, env as mta_env, models as mta_models, proprio

from rnn_sysid import mn_arm

BODY = "2link_muscle_mn"      # MTA body whose task settings are reused (home posture, target radius, effort weights)


@jax.custom_jvp
def safe_norm(v: jax.Array) -> jax.Array:
    """jp.linalg.norm (the value is computed by the same call), with derivative 0 instead of NaN at v = 0."""
    return jp.linalg.norm(v)


@safe_norm.defjvp
def _safe_norm_jvp(primals, tangents):
    (v,), (t,) = primals, tangents
    d = jp.linalg.norm(v)
    pos = d > 0
    return d, jp.where(pos, jp.dot(v, t) / jp.where(pos, d, 1.0), 0.0)


@flax.struct.dataclass
class ArmData:
    qpos: jax.Array           # [shoulder, elbow] (rad)
    qvel: jax.Array           # (rad/s)
    act: jax.Array            # muscle activations, 6
    hand_force: jax.Array     # external force on the hand (N), x and y

    @property
    def arm(self) -> mn_arm.ArmState:
        return mn_arm.ArmState(self.qpos, self.qvel, self.act)


class MotorNetReachingEnv(mjx_env.MjxEnv):
    """`task` is "train_center_out" (sampled cue times, catch trials) or "test_center_out" (fixed times).

    `center_pull` f > 0 adds to MTA's reward, per control step, w * (1 - d / r) while the go cue is active (after go,
    not on catch trials) and the hand is inside the target (d < r): d = hand-to-final-target distance, r = success
    radius (2 cm), w = f * (reward_scale + inside_bonus_weight), i.e. f times the per-step reward for being inside the
    target before the effort cost (1 + 1 = 2 in the exp_36 recipe). A pull toward the target centre inside the
    otherwise flat target, modelled on MTA's linear pre-go hold term. It is a constructor argument, not a config field,
    so `load_checkpoint` always builds the env with the original reward. 0 (default) leaves the reward computation
    unchanged."""

    def __init__(self, task: str, arm: Optional[mn_arm.Arm] = None, config_overrides: Optional[Dict[str, Any]] = None,
                 center_pull: float = 0.0):
        if task not in (mta_env.TASK_TRAIN_CO, mta_env.TASK_TEST_CO):
            raise ValueError(f"task must be train_center_out or test_center_out, got {task!r}")
        super().__init__(mta_env.default_config(task), config_overrides)
        constants.assert_control_dt(self._config.ctrl_dt, self._config.action_repeat)
        n_ministeps = int(round(self._config.ctrl_dt / self._config.sim_dt))
        self.arm = (arm or mn_arm.Arm())._replace(dt=float(self._config.ctrl_dt), n_ministeps=n_ministeps)

        self._model_name, self._task_name = BODY, task
        self._model_config = mta_models.MODEL_CONFIGS[BODY]
        self._sensory_channels = proprio.normalize(self._config.sensory_channels)
        if self._sensory_channels != ("joint_qpos", "joint_qvel"):
            raise NotImplementedError(f"sensory channels {self._sensory_channels} are not implemented on the JAX arm")
        self._target_axes = (0, 1, 2)                       # as on the MuJoCo arm: the z component is always 0
        self._success_radius = float(self._model_config.get("success_radius", self._config.get("success_radius", 0.02)))
        self._obs_qpos_indices = self._obs_qvel_indices = jp.arange(2)
        self._proprio_dim, self._vel_sensor_indices = 4, None
        f0 = np.asarray(self.arm.f0)
        self._actuator_force_unit = jp.array(f0 / np.linalg.norm(f0))

        self._task = mta_env._TASK_REGISTRY[task]()
        self._task.attach(self)
        self.center_pull_w = float(center_pull) * (self._task.reward_scale + self._task.inside_bonus_weight)
        # MTA's distance is jp.linalg.norm, whose gradient is NaN at exactly 0 (a trained supervised network brings
        # the hand back to exactly the start in float32 during the hold, and every gradient of that batch is NaN).
        # Same value; zero gradient at 0.
        task = self._task
        self._task._objective_distance = lambda env, data, info: safe_norm(
            task._objective_target_xy(info) - env._finger_xy(data))

    # ---- what MTA's task objects call on the env ----

    def _home_qpos(self) -> jax.Array:
        return jp.array(self._model_config["home_qpos"])

    def _data_from_qpos(self, qpos: jax.Array) -> ArmData:
        s = mn_arm.rest_state(self.arm, qpos)
        return ArmData(qpos=s.q, qvel=s.qd, act=s.act, hand_force=jp.zeros(2, s.q.dtype))

    def _finger_xy(self, data: ArmData) -> jax.Array:
        pos, _ = mn_arm.hand(self.arm, data.qpos, data.qvel)
        return jp.concatenate([pos, jp.zeros(1, pos.dtype)])

    def _control_effort(self, action: jax.Array) -> jax.Array:
        return jp.sum((action * self._actuator_force_unit) ** 2)

    # ---- env API ----

    def reset(self, rng: jax.Array) -> mjx_env.State:
        start_qpos, info = self._task.initial_info(self, rng)
        data = self._data_from_qpos(start_qpos)
        reward_value, done = jp.zeros(2)
        return mjx_env.State(data, self._task.get_obs(self, data, info), reward_value, done,
                             self._task.initial_metrics(), info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        # a per-episode body draw (`BodyVariationEnv`) in state.info replaces the nominal arm for this step
        arm = body_arm(self.arm, state.info["body"]) if "body" in state.info else self.arm
        s = mn_arm.step(arm, state.data.arm, action, state.data.hand_force)
        data = state.data.replace(qpos=s.q, qvel=s.qd, act=s.act)
        info = self._task.step_info(self, state.info, data)
        reward_value = self._task.reward(self, data, action, info)
        if self.center_pull_w > 0:
            reward_value = reward_value + self.center_pull_term(data, info)
        nan_detected = jp.isnan(data.qpos).any() | jp.isnan(data.qvel).any()
        reward_value = jp.where(nan_detected, 0.0, reward_value)
        metrics = self._task.update_metrics(self, data, action, info, state.metrics, reward_value, nan_detected)
        return mjx_env.State(data, self._task.get_obs(self, data, info), reward_value,
                             nan_detected.astype(jp.float32), metrics, info)

    def center_pull_term(self, data: ArmData, info: Dict[str, Any]) -> jax.Array:
        """w * (1 - d / r) inside the target after the go cue (not on catch trials), else 0; see the class doc."""
        d = safe_norm(info["final_target_xy"] - self._finger_xy(data))
        r = self._success_radius
        on = self._task._go_active(info) & (d < r)
        return jp.where(on, self.center_pull_w * (1.0 - d / r), 0.0)

    # ---- properties ----

    @property
    def observation_size(self) -> Dict[str, int]:
        return self._task.observation_size(self)

    @property
    def action_size(self) -> int:
        return 6

    @property
    def xml_path(self) -> str:
        """The physics source file (MTA's trainer records its hash where it records the MuJoCo XML's)."""
        return str(Path(mn_arm.__file__))

    @property
    def mj_model(self):
        return None

    @property
    def mjx_model(self):
        return None


# `varbody` training condition (exp_36): one body per episode, factors drawn independently.
VARBODY_INERTIA_SCALE = (0.5, 2.0)    # m1, m2, i1, i2 times one factor, log-uniform
VARBODY_DAMPING = (0.0, 0.3)          # joint damping (N m s / rad), uniform; nominal 0
VARBODY_F0_SCALE = (0.67, 1.5)        # each muscle's maximum isometric force times its own factor, log-uniform


def draw_body(key: jax.Array) -> Dict[str, jax.Array]:
    k_s, k_d, k_f = jax.random.split(key, 3)
    log_uniform = lambda k, lo_hi, shape=(): jp.exp(jax.random.uniform(k, shape, minval=np.log(lo_hi[0]),
                                                                      maxval=np.log(lo_hi[1])))
    return {"inertia_scale": log_uniform(k_s, VARBODY_INERTIA_SCALE),
            "damping": jax.random.uniform(k_d, (), minval=VARBODY_DAMPING[0], maxval=VARBODY_DAMPING[1]),
            "f0_scale": log_uniform(k_f, VARBODY_F0_SCALE, (6,))}


def body_arm(arm: mn_arm.Arm, body: Dict[str, jax.Array]) -> mn_arm.Arm:
    """`arm` with a body draw applied: masses and link inertias scaled, damping set, muscle strengths scaled."""
    s = body["inertia_scale"]
    return arm._replace(m1=arm.m1 * s, m2=arm.m2 * s, i1=arm.i1 * s, i2=arm.i2 * s, damping=body["damping"],
                        f0=jp.asarray(arm.f0) * body["f0_scale"])


class BodyVariationEnv:
    """Wrapper drawing a body at every reset (from the episode's `info["rng"]`) into `info["body"]`; the wrapped
    `MotorNetReachingEnv` applies it in `step`. The reward and observations are unchanged (the effort cost keeps
    the nominal muscle-force weighting)."""

    def __init__(self, env):
        self.env = env

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, rng):
        state = self.env.reset(rng)
        body = draw_body(jax.random.fold_in(state.info["rng"], 30_000))
        return state.replace(info={**state.info, "body": body})

    def step(self, state, action):
        return self.env.step(state, action)


def force_radius_N(arm: mn_arm.Arm, q=None) -> float:
    """Largest hand force (N) that the muscles can produce in every direction, at rest at posture q (default home).

    Same definition as MTA's `perturb.force_radius_N`: inscribed radius of the set of static hand forces, with
    each muscle contributing anywhere between zero and its full isometric force at that posture.
    """
    q = jp.asarray(mta_models.MODEL_CONFIGS[BODY]["home_qpos"] if q is None else q)
    length, velocity, moment = mn_arm.geometry(arm, q, jp.zeros(2))
    fmax = mn_arm.muscle_force(arm._replace(passive=0.0), jp.ones(6), length, velocity)
    per_muscle = np.asarray(jp.linalg.solve(mn_arm.hand_jacobian(arm, q).T, -moment * fmax)).T      # [6, 2] hand force
    th = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    reach = np.maximum(per_muscle @ np.stack([np.cos(th), np.sin(th)]), 0.0).sum(0)
    return float(reach.min())


def load_checkpoint(checkpoint_dir, task: str = "test_center_out", params_file: str = "params_final.pkl",
                    arm: Optional[mn_arm.Arm] = None):
    """(params, networks, env, config) of a run trained on the JAX arm; params = (normalizer, policy, value).
    A run of the Codol task (config task "codol_reach") gets `mn_codol.CodolReachEnv(arm)`; `task` is then unused
    and `arm`, if given, replaces `mn_codol.CODOL_ARM` (build it from that arm to keep the task's muscle settings).
    A Codol run whose config `study` has `sensory_delay_steps` d > 0 (exp_55) gets that env wrapped in
    `train_variants.DisturbanceEnv(env, "base", 0, d)`, the wrapper both trainers used (policy reads obs from d steps ago)."""
    from motor_task_alignment import rollout as mta_rollout
    from rnn_sysid import mn_codol
    checkpoint_dir = Path(checkpoint_dir)
    config = mta_rollout.load_config(checkpoint_dir)
    if config["task"] == "codol_reach_pm":       # task 2 on the point mass (mn_pointmass; `arm` = a PointMass)
        from rnn_sysid import mn_pointmass
        env = mn_pointmass.CodolPointMassEnv(arm=arm)
    elif config["task"] == mn_codol.TASK:
        # a run trained on a scaled arm (exp_53, --arm-scale) is loaded on that arm unless `arm` is given
        s = float((config.get("study") or {}).get("arm_scale", 1.0))
        env = mn_codol.CodolReachEnv(arm=arm if arm is not None or s == 1.0 else mn_codol.scaled_arm(s))
    else:
        env = MotorNetReachingEnv(task, arm=arm, config_overrides=dict(config.get("env_overrides", {})) or None)
    networks = mta_rollout.create_networks(config, env)
    delay = int((config.get("study") or {}).get("sensory_delay_steps", 0)) if config["task"] == mn_codol.TASK else 0
    if delay:   # exp_55: a Codol run trained with a sensory delay is evaluated and recorded with the same delay
        from rnn_sysid.train_variants import DisturbanceEnv
        env = DisturbanceEnv(env, "base", 0.0, delay)
    with open(checkpoint_dir / params_file, "rb") as f:
        params = pickle.load(f)
    return params, networks, env, config
