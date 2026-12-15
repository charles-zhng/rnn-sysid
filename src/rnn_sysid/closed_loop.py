"""Closed loop of a task 2 (Codol) GRU controller, the arm, its muscles and the sensory delay buffer, as one
discrete-time map z[k+1] = f(z[k], k) (exp_55 dynamics). One step = 10 ms.

State (n = GRU size, d = sensory delay in steps):
    z[k] = [h[k] (n), q[k] (2), qd[k] (2), act[k] (6), x[k-1], ..., x[k-d]]      dim n + 10 + 4 d
where x[j] = (q[j], qd[j]) is the arm's mechanical state after j steps. The task 2 observation depends on the arm only
through (q, qd) (hand position, muscle lengths, muscle velocities; the go cue, start and target are constants of the
trial), so the delay buffer holds the last d mechanical states rather than the last d 19-channel observations. The
nonzero part of the spectrum is the same either way (the omitted channels are functions of the stored ones, so they
only add zero eigenvalues).

One step, as `train_variants.DisturbanceEnv` + `mn_codol.CodolReachEnv` and the recordings (scripts/codol_measure.py):
    s[k]   = obs(x[k-d], go = (max(k - d, 0) >= GO_STEP))       (d = 0: obs(x[k]); for k < d the buffer holds x[0])
    h[k+1] = F(h[k], s[k]);  u[k] = sigmoid(mean head(h[k+1]))  (deterministic policy, dist.mode)
    (q, qd, act)[k+1] = arm step under u[k], no hand force;  buffer shifts by one, x[k] enters.
z[0] = [0, start arm state, x[0] repeated d times] reproduces the env's buffer initialisation (filled with obs[0]).

Jacobians: the network and the observation function by autodiff; the arm step by central differences
(`plant_cd`, a custom JVP), as in armexp.local_operators: the muscle activation time constant switches on
sign(u - act), which is 0 at a hold equilibrium, so autodiff would pick one branch arbitrarily there.
"""
from __future__ import annotations

import jax
import jax.numpy as jp

from rnn_sysid import mn_arm, mn_codol
from rnn_sysid.mn_env import ArmData

N_ARM, N_MECH = 10, 4
CD_EPS = 1e-6          # central-difference step for the arm (use float64)


def plant_cd(arm: mn_arm.Arm, eps: float = CD_EPS):
    """P(x [10], u [6]) -> arm state after one control step [10], with a JVP from central differences."""

    def P(x, u):
        s = mn_arm.step(arm, mn_arm.ArmState(x[:2], x[2:4], x[4:]), u, jp.zeros(2, x.dtype))
        return jp.concatenate([s.q, s.qd, s.act])

    def cd_jac(x, u):
        v = jp.concatenate([x, u])
        E = eps * jp.eye(v.shape[0], dtype=v.dtype)
        g = jax.vmap(lambda w: P(w[:N_ARM], w[N_ARM:]))
        return ((g(v + E) - g(v - E)) / (2 * eps)).T                                   # [10, 16]

    Pc = jax.custom_jvp(P)

    @Pc.defjvp
    def _jvp(primals, tangents):
        x, u = primals
        dx, du = tangents
        J = cd_jac(x, u)
        return P(x, u), J[:, :N_ARM] @ dx + J[:, N_ARM:] @ du

    return Pc, P, cd_jac


class ClosedLoop:
    """Closed-loop map of one task 2 network with sensory delay d (from mn_env.load_checkpoint: env, nets).
    params = (normalizer, policy) in the working dtype. Trial constants ctx = (start_xy, target_xy)."""

    def __init__(self, env, nets, delay: int, cd_eps: float = CD_EPS):
        self.env, self.nets, self.d = env, nets, int(delay)
        self.n = int(nets.rnn_hidden_size)
        self.dim = self.n + N_ARM + N_MECH * self.d
        inner = getattr(env, "env", env)            # CodolReachEnv under the delay wrapper
        self.inner = inner
        self.arm = inner.arm
        self.P, self.P_raw, self.P_jac = plant_cd(self.arm, cd_eps)
        self._apply = nets.policy_network.apply
        self._dist = nets.parametric_action_distribution

    # ---- pieces ----
    def obs(self, xm, go, ctx):
        """19-channel observation of mechanical state xm = (q, qd); go in {0, 1}."""
        start, target = ctx
        data = ArmData(qpos=xm[:2], qvel=xm[2:4], act=jp.zeros(6, xm.dtype), hand_force=jp.zeros(2, xm.dtype))
        info = {"step_count": jp.where(go > 0.5, mn_codol.GO_STEP, 0).astype(jp.int32), "start_xy": start,
                "target_xy": target, "held": jp.array(0, jp.int32)}
        return self.inner._obs(data, info)["state"]

    def F(self, params, h, s):
        return self._apply(params[0], params[1], {"state": s}, h)[1]

    def command(self, params, h, s):
        logits, h2 = self._apply(params[0], params[1], {"state": s}, h)
        return h2, self._dist.mode(logits)

    def read_state(self, z):
        """Mechanical state the network reads at this step (x[k-d])."""
        n, d = self.n, self.d
        return z[n:n + N_MECH] if d == 0 else z[n + N_ARM + N_MECH * (d - 1):n + N_ARM + N_MECH * d]

    def go_of(self, k):
        return (jp.maximum(k - self.d, 0) >= mn_codol.GO_STEP).astype(jp.float32)

    # ---- the map ----
    def step(self, params, z, go, ctx, plant=None):
        """z[k] -> z[k+1]; go = go cue of the observation read at this step (self.go_of(k))."""
        P = self.P if plant is None else plant
        n, d = self.n, self.d
        h, x = z[:n], z[n:n + N_ARM]
        h2, u = self.command(params, h, self.obs(self.read_state(z), go, ctx))
        x2 = P(x, u)
        parts = [h2, x2]
        if d:
            parts += [x[:N_MECH], z[n + N_ARM:n + N_ARM + N_MECH * (d - 1)]]
        return jp.concatenate(parts)

    def z0(self, arm_x0, dtype):
        """Initial state: h = 0, arm state arm_x0 [10], buffer filled with its mechanical part."""
        return jp.concatenate([jp.zeros(self.n, dtype), arm_x0] + [arm_x0[:N_MECH]] * self.d)

    def gos(self, T):
        return self.go_of(jp.arange(T))

    def rollout(self, params, z0, ctx, T):
        """States z[0..T] [T + 1, dim] and commands u[0..T-1]."""
        def body(z, go):
            z2 = self.step(params, z, go, ctx)
            return z2, z2
        _, zs = jax.lax.scan(body, z0, self.gos(T).astype(z0.dtype))
        return jp.concatenate([z0[None], zs], 0)

    def jacobian(self, params, z, go, ctx):
        """Closed-loop Jacobian df/dz [dim, dim] (arm block by central differences)."""
        return jax.jacfwd(lambda zz: self.step(params, zz, go, ctx))(z)

    # ---- hold equilibrium ----
    def reduced_step(self, params, y, ctx):
        """Map of y = (h, q, qd, act) with the network reading the current arm state and the go cue on: the closed loop
        restricted to constant buffers. Its fixed points are exactly the closed-loop fixed points (buffer = x*)."""
        n = self.n
        h2, u = self.command(params, y[:n], self.obs(y[n:n + N_MECH], jp.ones((), y.dtype), ctx))
        return jp.concatenate([h2, self.P(y[n:], u)])

    def fixed_point(self, params, y0, ctx, n_iter=40):
        """Newton on y - g(y) = 0 from y0; returns (y*, |y* - g(y*)|_inf, n_iter)."""
        g = lambda y: self.reduced_step(params, y, ctx)
        I = jp.eye(y0.shape[0], dtype=y0.dtype)

        def body(y, _):
            r = y - g(y)
            y2 = y - jp.linalg.solve(I - jax.jacfwd(g)(y), r)
            return jp.where(jp.all(jp.isfinite(y2)), y2, y), None

        y, _ = jax.lax.scan(body, y0, None, length=n_iter)
        return y, jp.max(jp.abs(y - g(y)))

    def full_state(self, y):
        """Closed-loop state with the buffer at the equilibrium (x* repeated d times)."""
        return jp.concatenate([y] + [y[self.n:self.n + N_MECH]] * self.d)
