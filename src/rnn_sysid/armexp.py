"""Shared machinery for the arm experiments: batched rollouts, equilibrium solving, closed-loop
linearization at the hold equilibrium, and windowed local identification."""

from __future__ import annotations

from dataclasses import dataclass

from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np

from rnn_sysid import arm
from rnn_sysid.estimators import regression as reg

HOLD_T0 = 300           # step counter value used for hold-phase starts (go cue on)


def openloop_path(size, regime, seed):
    return Path(__file__).resolve().parents[2] / "checkpoints" / "openloop" / f"gru{size}_{regime}_s{seed}.npz"


@dataclass
class ArmSystem:
    ctrl: arm.GRUController
    env: object

    @classmethod
    def load(cls, size, regime, seed):
        if regime.startswith(("ol-", "cl-")):   # open- or closed-loop twin of a trained network (exp 22)
            from rnn_sysid import openloop
            orig = cls.load(size, regime[3:], seed)
            path = openloop_path(size, regime[3:], seed)
            if regime.startswith("cl-"):
                path = path.with_name(path.stem + "_cl.npz")
            ctrl = openloop.OpenLoopController.load(path, orig.env)
            return cls(ctrl=ctrl, env=orig.env)
        ctrl = arm.GRUController.load(arm.checkpoint_dir(size, regime, seed))
        ctrl.delay = arm.regime_delay(regime)
        return cls(ctrl=ctrl, env=ctrl.env)

    def with_body(self, damping=None, inertia_scale=None):
        return ArmSystem(ctrl=self.ctrl, env=arm.with_mechanics(self.env, damping, inertia_scale))

    @property
    def n(self):
        return self.ctrl.n

    def spec(self, T, **over):
        return arm.default_spec(self.ctrl, self.env, T, **over)

    def batched(self, T):
        fn = arm.make_rollout(self.ctrl, self.env, T)
        return jax.jit(jax.vmap(fn))


def run_batches(system: ArmSystem, T, specs, keys, batch=512):
    """specs: stacked pytree with leading trial dim. Returns numpy logs."""
    fn = system.batched(T)
    N = keys.shape[0]
    outs = []
    for i in range(0, N, batch):
        sl = slice(i, min(i + batch, N))
        sp = jax.tree_util.tree_map(lambda a: a[sl], specs)
        o = fn(keys[sl], sp)
        outs.append(jax.tree_util.tree_map(np.asarray, o))
    return jax.tree_util.tree_map(lambda *a: np.concatenate(a, 0), *outs)


def broadcast_spec(system, T, N, **per_trial):
    """Base spec broadcast to N trials, with per-trial overrides (arrays with leading N)."""
    base = system.spec(T)
    out = {k: jnp.broadcast_to(v, (N,) + v.shape) for k, v in base.items()}
    out.update({k: jnp.asarray(v) for k, v in per_trial.items()})
    return out


# ---------------------------------------------------------------------------
# Hold equilibrium
# ---------------------------------------------------------------------------

def closed_loop_map(system: ArmSystem, angle_index=0):
    """One control step of the noise-free closed loop at the hold context (go cue on, target shown):
    y = [h, x] -> y'. Built from the env internals so it is differentiable."""
    env, ctrl = system.env, system.ctrl
    nq, nv = arm.NQ, arm.NV
    key = jax.random.PRNGKey(0)
    st = env.reset(key)
    info = dict(st.info)
    ang = env._task.angles_rad[angle_index]
    tgt = info["start_xy"] + env._task.center_out_distance * jnp.stack(
        [jnp.cos(ang), jnp.sin(ang)] + [jnp.zeros(())] * (len(env._target_axes) - 2))
    info.update(final_target_xy=tgt, tg_step=jnp.array(arm.TG_STEP, jnp.int32), go_step=jnp.array(arm.GO_STEP, jnp.int32),
                step_count=jnp.array(HOLD_T0, jnp.int32))
    data0 = st.data
    Pfn = arm.plant_step_fn(env)
    n = ctrl.n

    def obs_of(x):
        d = arm.set_arm_state(data0, x, nq, nv)
        return env._task.get_obs(env, d, info)["state"]

    def M(y):
        h, x = y[:n], y[n:]
        o = obs_of(x)
        h2 = ctrl.F(h, o)
        u = ctrl.H(h2)
        x2 = Pfn(x, u, jnp.zeros(2), data0)
        return jnp.concatenate([h2, x2])

    return M, obs_of, Pfn, data0, info, tgt


def solve_equilibrium(system: ArmSystem, y0, iters=30, angle_index=0):
    M, *_ = closed_loop_map(system, angle_index)
    Mj = jax.jit(M)
    Jf = jax.jit(jax.jacfwd(M))
    y = jnp.asarray(y0)
    for _ in range(iters):
        r = Mj(y) - y
        if float(jnp.max(jnp.abs(r))) < 1e-7:
            break
        J = Jf(y)
        y = y - jnp.linalg.solve(J - jnp.eye(J.shape[0]), r)
    r = float(jnp.max(jnp.abs(Mj(y) - y)))
    J = np.asarray(Jf(y))
    return np.asarray(y), r, J


def central_diff_jacobian(fn, x, eps):
    """Central finite-difference Jacobian of fn at x (vmapped over basis directions). Used for the
    plant: muscle activation dynamics switch time constant on sign(u - act) (10 ms vs 40 ms,
    mn_arm.activation_rate) and u == act at the hold equilibrium, so the plant is not differentiable there
    (the joint-limit clip and the floor on muscle length are further kinks); the central
    difference averages the two one-sided slopes (doc 2.2: carefully checked finite differences)."""
    x = jnp.asarray(x)
    E = jnp.eye(x.shape[0]) * eps
    fp = jax.vmap(lambda e: fn(x + e))(E)
    fm = jax.vmap(lambda e: fn(x - e))(E)
    return ((fp - fm) / (2 * eps)).T


def local_operators(system: ArmSystem, y_eq, angle_index=0, eps=1e-3):
    """Ground-truth local operators at the equilibrium: controller A*, B* (autodiff; the GRU is smooth,
    B w.r.t. the 6 sensory channels), readout R* = dH/dh (autodiff), body Px, Pu, Pf (central
    differences, see central_diff_jacobian), S = ds/dx (autodiff, smooth kinematics), and the
    assembled closed-loop Jacobian J (readout lag 1)."""
    M, obs_of, Pfn, data0, info, tgt = closed_loop_map(system, angle_index)
    ctrl = system.ctrl
    n = ctrl.n
    h, x = jnp.asarray(y_eq[:n]), jnp.asarray(y_eq[n:])
    o = obs_of(x)
    A, B = arm.controller_jacobians(ctrl, h, o)
    h2 = ctrl.F(h, o)
    R = jax.jacfwd(ctrl.H)(h2)
    u = ctrl.H(h2)
    zf = jnp.zeros(2)
    Px = central_diff_jacobian(lambda xx: Pfn(xx, u, zf, data0), x, eps)
    Pu = central_diff_jacobian(lambda uu: Pfn(x, uu, zf, data0), u, eps)
    Pf = central_diff_jacobian(lambda ff: Pfn(x, u, ff, data0), zf, 0.1)
    S = jax.jacfwd(lambda xx: obs_of(xx)[arm.SENS])(x)
    A, B, R, Px, Pu, Pf, S = (np.asarray(v, np.float64) for v in (A, B, R, Px, Pu, Pf, S))
    J = np.block([[A, B @ S], [Pu @ R @ A, Px + Pu @ R @ B @ S]])
    return dict(A=A, B=B, R=R, Px=Px, Pu=Pu, Pf=Pf, S=S, J=J, u_eq=np.asarray(u), obs_eq=np.asarray(o))


def irf(A, B, L=30):
    """Open-loop sensory-to-neural impulse response [L, n, m]: A^k B."""
    out, M = [], np.asarray(B)
    for _ in range(L):
        out.append(M)
        M = np.asarray(A) @ M
    return np.stack(out)


def irf_err(A, B, A0, B0, L=30):
    return float(np.linalg.norm(irf(A, B, L) - irf(A0, B0, L)) / np.linalg.norm(irf(A0, B0, L)))


def excited_subspace(dh, frac=0.999):
    """Orthonormal basis of the neural deviation directions holding `frac` of the variance."""
    X = np.asarray(dh).reshape(-1, dh.shape[-1])
    w, V = np.linalg.eigh(np.cov(X.T))
    w, V = w[::-1], V[:, ::-1]
    k = int(np.searchsorted(np.cumsum(w) / w.sum(), frac)) + 1
    return V[:, :k]


def probe_subspace(dh, Z, frac=0.999):
    """Identifiable response subspace: directions of the neural deviation variance explained by the
    injected probe history (first-stage fit of dh on the instruments), holding `frac` of it. Drive-
    or noise-only directions, which probes never excite, are excluded."""
    D = np.asarray(dh, np.float64).reshape(-1, dh.shape[-1])
    Zf = np.asarray(Z, np.float64).reshape(-1, Z.shape[-1])
    G = np.linalg.lstsq(Zf.T @ Zf, Zf.T @ D, rcond=None)[0]
    return excited_subspace((Zf @ G)[None], frac)


def subspace_err(A, A0, Vk):
    return float(np.linalg.norm((A - A0) @ Vk) / np.linalg.norm(A0 @ Vk))


# ---------------------------------------------------------------------------
# Windowed local identification (reach windows / hold)
# ---------------------------------------------------------------------------

def window_fit(h, s, p, groups, t0, t1, lags, train=None, methods=("OLS", "IV", "OLS_sub", "IV_sub"), center_ref=None,
               var_frac=0.999):
    """Local (A, B) for the window [t0, t1) from deviations; h [N, T+1, n], s, p [N, T, m].
    Deviations: per-(condition, time) mean of training trials (default) or a fixed reference
    center_ref = (h_ref [n], s_ref [m]) such as the hold equilibrium. float64 cross-moments.

    `*_sub` methods fit in the probe-identifiable neural subspace V_k (directions holding `var_frac`
    of the probe-explained deviation variance; doc 4.5: report the identifiable response subspace): z = V_k' dh,
    z_{t+1} = A_k z_t + B_k s_t, returned in recorded coordinates as (V A_k V', V B_k). Directions
    that probes never excite are left at zero instead of being filled by a minimum-norm solution.
    Instruments are unchanged, so IV needs m(l+1) >= k + m rather than n + m."""
    h, s, p = np.asarray(h), np.asarray(s), np.asarray(p)
    if center_ref is None:
        dh = np.asarray(reg.center(jnp.asarray(h), groups, train), np.float64)
        ds = np.asarray(reg.center(jnp.asarray(s), groups, train), np.float64)
    else:
        dh = h.astype(np.float64) - center_ref[0]
        ds = s.astype(np.float64) - center_ref[1]
    sel = np.where(np.ones(len(groups), bool) if train is None else train)[0]
    dh, ds, p = dh[sel], ds[sel], p[sel]
    n = h.shape[-1]
    Z = np.concatenate([p[:, t0 - k:t1 - k] for k in range(lags + 1)], -1)
    Vk = probe_subspace(dh[:, t0:t1], Z, var_frac)
    out = {"Vk": Vk}
    for space in ("full", "sub"):
        names = [m for m in methods if (m.endswith("_sub")) == (space == "sub")]
        if not names:
            continue
        dz = dh if space == "full" else dh @ Vk
        k = dz.shape[-1]
        Y = dz[:, t0 + 1:t1 + 1]
        X = np.concatenate([dz[:, t0:t1], ds[:, t0:t1]], -1)
        m = reg.moments(Y, X, Z)
        lift = (lambda th: (th[:, :k], th[:, k:])) if space == "full" else (lambda th: (Vk @ th[:, :k] @ Vk.T, Vk @ th[:, k:]))
        for name in names:
            th = reg.ols_m(m) if name.startswith("OLS") else reg.iv_m(m)
            out[name] = lift(th)
            if name.startswith("IV"):
                out["cc" if space == "full" else "cc_sub"] = reg.canonical_correlations_m(m)
    return out


def readout_fit(h, u, t0, t1, h_ref, u_ref, Vk=None):
    """Readout R (u_t = R h_{t+1}) from recorded commands; optionally restricted to the excited subspace."""
    dh = np.asarray(h, np.float64)[:, t0 + 1:t1 + 1] - h_ref
    du = np.asarray(u, np.float64)[:, t0:t1] - u_ref
    X = dh.reshape(-1, dh.shape[-1])
    if Vk is not None:
        X = X @ Vk
    R = np.linalg.lstsq(X, du.reshape(-1, du.shape[-1]), rcond=None)[0].T
    return R @ Vk.T if Vk is not None else R


def true_window_jacobians(system: ArmSystem, h, obs_in, t0, t1, max_trials=64):
    """Mean ground-truth A_t, B_t over window steps and (a subset of) trials at the visited states.
    h [N, T+1, n] (h[t] -> h[t+1] uses obs_in[t]); obs_in = obs with probes applied [N, T, obs]."""
    f = jax.jit(jax.vmap(jax.vmap(lambda hh, oo: arm.controller_jacobians(system.ctrl, hh, oo))))
    Hs = jnp.asarray(h[:max_trials, t0:t1])
    Os = jnp.asarray(obs_in[:max_trials, t0:t1])
    A, B = f(Hs, Os)
    return np.asarray(A.mean((0, 1))), np.asarray(B.mean((0, 1))), np.asarray(A.std((0, 1)))
