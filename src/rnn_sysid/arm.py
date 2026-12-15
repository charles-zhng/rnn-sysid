"""Two-link six-muscle arm (JAX port of MotorNet's arm, `mn_arm` / `mn_env`) with a trained GRU controller: closed-loop
rollouts with sensory probes, cursor displacements, force pulses, upstream drive and replay,
plus ground-truth derivatives and equilibrium solving.

Index convention (matches MTA zero-delay order, brax networks.py RecurrentMLP):
    obs_t = O(z_t, context_t);   s_t = obs_t[SENS] + p_t + cursor_t (what the controller receives)
    h_{t+1} = F(h_t, s_t) + G q_t + eps_t;   u_t = H(h_{t+1});   z_{t+1} = P(z_t, u_t, f_t)
Arrays: h [T+1, n] (h[0] = 0), s/p [T, 6], u [T, 6]. The regression is h[t+1] ~ [h[t], s[t]].
Note MTA's own rollout logs `hidden_before` = h[t]; ours logs the full sequence.

Sensory channels (m = 6): qpos (shoulder, elbow; rad), qvel (rad/s), target-minus-hand x, y (m).
The target-minus-finger z component and the go cue are context, never probed.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from rnn_sysid import mn_arm, mn_env

# Batched float32 matmuls default to TF32 on the GPUs (10-bit mantissa): small perturbations in
# vmapped rollouts were rounded away (10-100 % kernel errors). All arm simulation uses full float32.
jax.config.update("jax_default_matmul_precision", "highest")

CKPT = Path(__file__).resolve().parents[2] / "checkpoints" / "motornet" / "2link_muscle_mn" / "train_center_out"
SENS = np.arange(6)            # obs indices of [qpos(2), qvel(2), tf_x, tf_y]
TF = np.array([4, 5])          # target-minus-finger xy indices
M_SENS = 6
# fixed probe normalization scales (doc 3.2): qpos rad, qvel rad/s, tf m
PROBE_SCALE = np.array([0.02, 0.02, 0.2, 0.2, 0.01, 0.01])
GO_STEP = 100                  # MTA test_center_out go cue at 1.0 s
TG_STEP = 50


# Additional sets whose runs carry a tag after the seed (exp_36): set name -> (regime, run tag).
REGIME_TAGS = {"varbody-u300": ("varbody", "_t4u300mb32_6e9")}


def checkpoint_dir(size: int, regime: str, seed: int) -> Path:
    if regime in REGIME_TAGS:
        r, tag = REGIME_TAGS[regime]
        return CKPT / f"2link_muscle_mn__gru{size}__{r}__s{seed}{tag}"
    return CKPT / f"2link_muscle_mn__gru{size}__{regime}__s{seed}"


@dataclass
class GRUController:
    """Pure-function view of an MTA recurrent PPO policy (deterministic mode)."""
    params: Any
    networks: Any
    env: Any
    config: dict

    @classmethod
    def load(cls, ckpt: Path):
        params, networks, env, config = mn_env.load_checkpoint(Path(ckpt), "test_center_out")
        return cls(params=params, networks=networks, env=env, config=config)

    delay: int = 0                      # sensory delay (control steps) the controller was trained with

    @property
    def n(self) -> int:
        return int(self.networks.rnn_hidden_size)

    def F(self, h, obs):
        """h_next = F(h, obs_raw) (pre-normalization obs)."""
        _, h_new = self.networks.policy_network.apply(self.params[0], self.params[1], {"state": obs}, h)
        return h_new

    def logits_from_hidden(self, h):
        p = self.params[1]["params"]
        k, b = p["mean_layer"]["kernel"], p["mean_layer"]["bias"]
        return h @ k + b

    def H(self, h):
        """Muscle excitation u = sigmoid(loc) (deterministic mode) from the post-update hidden."""
        # mean_layer emits [loc, scale] (state-dependent std head); mode() uses loc only
        return self.networks.parametric_action_distribution.mode(self.logits_from_hidden(h))

    def FH(self, h, obs):
        """Reference path through the full policy apply (used to validate H)."""
        logits, h_new = self.networks.policy_network.apply(self.params[0], self.params[1], {"state": obs}, h)
        return h_new, self.networks.parametric_action_distribution.mode(logits)


def with_mechanics(env, damping: float | None = None, inertia_scale: float | None = None):
    """Copy of the env with a physically consistent mechanics override: joint viscous damping
    (N m s/rad, both joints) and/or uniform density scaling of the two segments (masses and
    rotational inertias times inertia_scale; the mass matrix is linear in them). Muscle geometry
    and force laws are unchanged."""
    p = env.arm
    if damping is not None:
        p = p._replace(damping=float(damping))
    if inertia_scale is not None:
        s = float(inertia_scale)
        p = p._replace(m1=p.m1 * s, m2=p.m2 * s, i1=p.i1 * s, i2=p.i2 * s)
    new = copy.copy(env)
    new.arm = p
    return new


def arm_state(data):
    return jnp.concatenate([data.qpos, data.qvel, data.act])


def set_arm_state(data, x, nq, nv):
    return data.replace(qpos=x[:nq], qvel=x[nq:nq + nv], act=x[nq + nv:])


NQ = NV = 2      # joint angles, velocities; the arm state x = [qpos, qvel, act] has 2 + 2 + 6 = 10 entries
NX = 10


def muscle_length(env, data):
    """Musculotendon length of the 6 muscles (m) at the current posture."""
    return mn_arm.geometry(env.arm, data.qpos, data.qvel)[0]


def regime_delay(regime: str) -> int:
    """Sensory delay encoded in a regime name ('base-d5' -> 5 steps)."""
    for part in regime.split("-")[1:]:
        if part.startswith("d") and part[1:].isdigit():
            return int(part[1:])
    return 0


REFLEX_D = 2     # spinal stretch-reflex latency in control steps (20 ms)


def make_rollout(ctrl: GRUController, env, T: int):
    """Returns rollout(reset_key, spec) -> logs, vmappable over spec/key.

    spec keys (all per-trial, time-major [T, ...]):
      angle_index ()        reach direction (0..7)
      p [T, 6]              sensory probes (instruments)
      cursor [T, 2]         cursor displacement (perceived finger offset, m)
      force [T, 2]          external hand force (N, plane axes)
      q [T, k], G [n, k]    upstream drive
      eps [T, n]            white neural noise
      replay_obs [T, obs]   if use_replay_s: controller receives replay_obs + fb_gain * (obs - replay_obs) (+p, cursor);
                            fb_gain 0 (default) is pure replay, i.e. open loop; 1 is the normal closed loop
      replay_u [T, 6]       if use_replay_u: body receives replay_u
      use_replay_s, use_replay_u  bool scalars
      h0 [n], x0 [nx], use_x0     optional initial controller / arm state (equilibrium starts)
      reflex_gain ()        spinal stretch reflex: each muscle's excitation rises by gain * (its lengthening
                            velocity, m/s, REFLEX_D steps ago, rectified); u_body = clip(u + reflex, 0, 1). 0 = off.
      motor [T, 6], motor_add (), motor_mult ()   motor noise: u_body gets motor[t] * (motor_add + motor_mult * u),
                            with motor standard normal; additive SD motor_add, signal-dependent SD motor_mult * u.
    """
    nq, nv = NQ, NV
    n = ctrl.n

    def rollout(key, spec):
        state = env.reset(key)
        info = dict(state.info)
        tgt = info["start_xy"] + env._task.center_out_distance * jnp.stack(
            [jnp.cos(env._task.angles_rad[spec["angle_index"]]), jnp.sin(env._task.angles_rad[spec["angle_index"]])]
            + [jnp.zeros(())] * (len(env._target_axes) - 2))
        info.update(angle_index=spec["angle_index"], final_target_xy=tgt,
                    tg_step=jnp.array(TG_STEP, jnp.int32), go_step=jnp.array(GO_STEP, jnp.int32))
        data = state.data
        data = jax.tree_util.tree_map(lambda a, b: jnp.where(spec["use_x0"], a, b),
                                      set_arm_state(data, spec["x0"], nq, nv), data)
        info["step_count"] = jnp.where(spec["use_x0"], spec["t0"], info["step_count"])
        obs = env._task.get_obs(env, data, info)
        state = state.replace(data=data, info=info, obs=obs)
        h0 = jnp.where(spec["use_x0"], spec["h0"], jnp.zeros(n))
        D = ctrl.delay
        buf0 = jnp.broadcast_to(obs["state"], (max(D, 1),) + obs["state"].shape)
        rbuf0 = jnp.zeros((REFLEX_D, env.action_size))
        dt = 0.01     # control step (s)

        def step(carry, xs):
            st, h, buf, len_prev, rbuf = carry
            p_t, c_t, f_t, q_t, e_t, ro_t, ru_t, m_t = xs
            obs_raw = st.obs["state"]
            obs_in = jnp.where(spec["use_replay_s"], ro_t + spec["fb_gain"] * (obs_raw - ro_t), obs_raw)
            obs_in = obs_in.at[SENS].add(p_t).at[TF].add(-c_t)
            if D:   # the controller receives the observation from D steps ago; s logs the current one
                obs_ctrl, buf = buf[0], jnp.concatenate([buf[1:], obs_in[None]], 0)
            else:
                obs_ctrl = obs_in
            h_new = ctrl.F(h, obs_ctrl) + spec["G"] @ q_t + e_t
            u = ctrl.H(h_new)
            mlen = muscle_length(env, st.data)
            rbuf = jnp.concatenate([rbuf[1:], ((mlen - len_prev) / dt)[None]], 0)
            noise = m_t * (spec["motor_add"] + spec["motor_mult"] * u)
            u_tot = jnp.clip(u + spec["reflex_gain"] * jax.nn.relu(rbuf[0]) + noise, 0.0, 1.0)
            u_body = jnp.where(spec["use_replay_u"], ru_t, u_tot)
            d = st.data.replace(hand_force=f_t)
            st2 = env.step(st.replace(data=d), u_body)
            out = dict(h=h_new, obs=obs_raw, s=obs_in[SENS], u=u, x=arm_state(st.data),
                       finger=env._finger_xy(st.data)[:2], u_body=u_body, s_body=obs_raw[SENS])
            return (st2, h_new, buf, mlen, rbuf), out

        xs = (spec["p"], spec["cursor"], spec["force"], spec["q"], spec["eps"], spec["replay_obs"], spec["replay_u"], spec["motor"])
        (stT, hT, _, _, _), out = jax.lax.scan(step, (state, h0, buf0, muscle_length(env, state.data), rbuf0), xs)
        out["h"] = jnp.concatenate([h0[None], out["h"]], 0)
        out["x"] = jnp.concatenate([out["x"], arm_state(stT.data)[None]], 0)
        out["finger"] = jnp.concatenate([out["finger"], env._finger_xy(stT.data)[:2][None]], 0)
        return out

    return rollout


def default_spec(ctrl: GRUController, env, T: int, k: int = 1, **over):
    n = ctrl.n
    obs_dim = int(env.observation_size["state"])
    nx = NX     # note: x0 = zeros is joint angles (0, 0), on both lower joint limits; pass x0 with use_x0
    spec = dict(angle_index=jnp.array(0, jnp.int32), p=jnp.zeros((T, M_SENS)), cursor=jnp.zeros((T, 2)),
                force=jnp.zeros((T, 2)), q=jnp.zeros((T, k)), G=jnp.zeros((n, k)), eps=jnp.zeros((T, n)),
                replay_obs=jnp.zeros((T, obs_dim)), replay_u=jnp.zeros((T, env.action_size)),
                use_replay_s=jnp.array(False), use_replay_u=jnp.array(False),
                h0=jnp.zeros(n), x0=jnp.zeros(nx), use_x0=jnp.array(False), t0=jnp.array(0, jnp.int32),
                reflex_gain=jnp.array(0.0), motor=jnp.zeros((T, env.action_size)),
                motor_add=jnp.array(0.0), motor_mult=jnp.array(0.0), fb_gain=jnp.array(0.0))
    spec.update(over)
    return spec


def stack_specs(specs):
    return jax.tree_util.tree_map(lambda *a: jnp.stack(a), *specs)


# ---------------------------------------------------------------------------
# Ground-truth derivatives
# ---------------------------------------------------------------------------

def controller_jacobians(ctrl: GRUController, h, obs_in):
    """A = dF/dh, B = dF/ds (s = obs[SENS]) at (h, obs_in). Vmappable."""
    def F_hs(hh, ss):
        return ctrl.F(hh, obs_in.at[SENS].set(ss))
    A, B = jax.jacfwd(F_hs, argnums=(0, 1))(h, obs_in[SENS])
    return A, B


def plant_step_fn(env):
    """x_next = Pfn(x, u, f, data_template) for the arm state x = [qpos, qvel, act] (data_template unused;
    kept so the signature matches the closed-loop code)."""
    def Pfn(x, u, f, data=None):
        s = mn_arm.step(env.arm, mn_arm.ArmState(x[:NQ], x[NQ:NQ + NV], x[NQ + NV:]), u, f)
        return jnp.concatenate([s.q, s.qd, s.act])

    return Pfn


def sensory_fn(env):
    """s = S(x; target) = [qpos, qvel, target - hand] for the arm state x."""
    def Sfn(x, target_xy, data=None):
        pos, _ = mn_arm.hand(env.arm, x[:NQ], x[NQ:NQ + NV])
        return jnp.concatenate([x[:NQ], x[NQ:NQ + 2], target_xy[:2] - pos])

    return Sfn
