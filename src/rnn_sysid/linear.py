"""Linear point-mass plant and linear-observer controller (doc sections 4.2, 5, 6).

Plant: MTA `point-mass-mn` (xmls/study/point_mass_mn.xml): mass 3.25 kg, viscous damping 2 N s/m
per axis (explicit, eulerdamp disabled), two motors with gear 15 N and ctrl in [-1, 1], MuJoCo
semi-implicit Euler at sim_dt = 2 ms, ctrl held for 5 substeps (ctrl_dt = 10 ms).

Per substep and axis (h = sim_dt):
    v' = v + h (gear*u + f - b v) / m,    x' = x + h v'
Composing 5 substeps gives the exact control-rate map z_{t+1} = P z_t + Q u_t + Qf f_t with
z = [x, y, vx, vy] (position relative to the target). `tests/test_linear_plant.py` verifies
P, Q, Qf against MJX `mjx_env.step` on the actual MTA model. Point-mass experiment scripts enable
jax float64 themselves (`jax.config.update("jax_enable_x64", True)`); this module does not, so it can
be imported alongside float32 MJX arm code.

Controller (doc eq. 4.2), all arrays float64:
    u_t = -K h_t
    h_{t+1} = P h_t + Q u_t + L (s_t - C h_t) + G q_t + eps_t,    s_t = C z_t + p_t (+ cursor_t)
so A_L = P - Q K - L C and B_L = L.  Index convention: h_{t+1} = F(h_t, s_t); the regression is
h[t+1] ~ [h[t], s[t]].
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg as sla

MASS = 3.25
DAMPING = 2.0
GEAR = 15.0
SIM_DT = 0.002
N_SUB = 5
CTRL_DT = SIM_DT * N_SUB
REACH_DIST = 0.10
N_DIRS = 8


def plant_matrices(mass: float = MASS, damping: float = DAMPING, gear: float = GEAR,
                   sim_dt: float = SIM_DT, n_sub: int = N_SUB):
    """Exact control-rate (P, Q, Qf) of the semi-implicit Euler point mass. Q maps ctrl in
    [-1, 1] (force = gear*ctrl); Qf maps an external force in N."""
    h = sim_dt
    a = 1.0 - h * damping / mass
    Ms = np.array([[1.0, h * a], [0.0, a]])            # [x, v] per substep
    bs = np.array([h * h / mass, h / mass])             # per unit force
    M = np.linalg.matrix_power(Ms, n_sub)
    bf = sum(np.linalg.matrix_power(Ms, k) @ bs for k in range(n_sub))
    P = np.zeros((4, 4)); Qf = np.zeros((4, 2))
    for ax in range(2):
        idx = [ax, ax + 2]
        P[np.ix_(idx, idx)] = M
        Qf[idx, ax] = bf
    return P, gear * Qf, Qf


def dlqr(P, Q, Wz, Wu):
    S = sla.solve_discrete_are(P, Q, Wz, Wu)
    return np.linalg.solve(Wu + Q.T @ S @ Q, Q.T @ S @ P)


def observer_gain(P, C, tau_e: float, dt: float = CTRL_DT):
    """L such that the estimation-error dynamics P - L C = lam I, lam = exp(-dt / tau_e)
    (C = I). The error half-life is tau_e ln 2."""
    lam = np.exp(-dt / tau_e)
    return (P - lam * np.eye(P.shape[0])) @ np.linalg.pinv(C)


@dataclass
class LinearLoop:
    P: np.ndarray
    Q: np.ndarray
    Qf: np.ndarray
    K: np.ndarray
    L: np.ndarray
    C: np.ndarray = field(default_factory=lambda: np.eye(4))
    # controller's internal model (defaults to the true plant; Exp 2 changes the body only)
    Pc: np.ndarray | None = None
    Qc: np.ndarray | None = None

    def __post_init__(self):
        if self.Pc is None:
            self.Pc = self.P
        if self.Qc is None:
            self.Qc = self.Q

    @property
    def A(self):
        return self.Pc - self.Qc @ self.K - self.L @ self.C

    @property
    def B(self):
        return self.L

    def with_body(self, P, Q, Qf):
        """Same controller (internal model, K, L), different body."""
        return LinearLoop(P=P, Q=Q, Qf=Qf, K=self.K, L=self.L, C=self.C, Pc=self.Pc, Qc=self.Qc)

    def loop_jacobian(self):
        """Joint (h, z) Jacobian (doc eq. 5.3): [[A, B C], [-Q K, P]]."""
        return np.block([[self.A, self.B @ self.C], [-self.Q @ self.K, self.P]])


def default_K(P, Q):
    """Movement gain: DLQR tuned so a 10 cm reach is within 1 cm of the target at ~0.64 s with
    peak |ctrl| = 0.67 (no saturation of the MJX ctrlrange [-1, 1])."""
    Wz = np.diag([100.0, 100.0, 5.0, 5.0])
    Wu = np.eye(2) * 2.0
    return dlqr(P, Q, Wz, Wu)


def reach_starts(n_dirs: int = N_DIRS, dist: float = REACH_DIST):
    ang = 2 * np.pi * np.arange(n_dirs) / n_dirs
    z0 = np.zeros((n_dirs, 4))
    z0[:, 0] = -dist * np.cos(ang)
    z0[:, 1] = -dist * np.sin(ang)
    return z0


def simulate(loop: LinearLoop, z0, h0, p, f=None, cursor=None, q_drive=None, G=None, eps=None,
             replay_s=None, replay_u=None):
    """Batched closed-loop rollout (jit-friendly; leading batch dim on all per-trial arrays).

    z0, h0: [N, 4]; p: [N, T, m] probes added to s; f: [N, T, 2] external force (N);
    cursor: [N, T, m] sensory offsets (test interventions; logged separately from p);
    q_drive: [N, T, k] upstream drive with G: [4, k]; eps: [N, T, 4] white neural noise;
    replay_s: [N, T, m] if given, the controller receives replay_s + p + cursor instead of
    C z (sensory replay); replay_u: [N, T, 2] if given, the body receives it instead of u.
    Returns dict with h [N, T+1, 4], z [N, T+1, 4], u [N, T, 2], s [N, T, m]."""
    N, T, m = p.shape
    zeros = lambda d: jnp.zeros((N, T, d))
    f = zeros(2) if f is None else f
    cursor = zeros(m) if cursor is None else cursor
    eps = zeros(4) if eps is None else eps
    if q_drive is None:
        q_drive, G = zeros(1), np.zeros((4, 1))
    P, Q, Qf, K, L, C = map(jnp.asarray, (loop.P, loop.Q, loop.Qf, loop.K, loop.L, loop.C))
    Pc, Qc, G = jnp.asarray(loop.Pc), jnp.asarray(loop.Qc), jnp.asarray(G)
    use_rs, use_ru = replay_s is not None, replay_u is not None
    rs = zeros(m) if replay_s is None else replay_s
    ru = zeros(2) if replay_u is None else replay_u

    def step(carry, xs):
        z, h = carry
        p_t, f_t, c_t, q_t, e_t, rs_t, ru_t = xs
        sens = rs_t if use_rs else z @ C.T
        s = sens + p_t + c_t
        u = -h @ K.T
        u_body = ru_t if use_ru else u
        z_next = z @ P.T + u_body @ Q.T + f_t @ Qf.T
        h_next = h @ Pc.T + u @ Qc.T + (s - h @ C.T) @ L.T + q_t @ G.T + e_t
        return (z_next, h_next), (z_next, h_next, u, s)

    xs = tuple(jnp.swapaxes(a, 0, 1) for a in (p, f, cursor, q_drive, eps, rs, ru))
    _, (zs, hs, us, ss) = jax.lax.scan(step, (jnp.asarray(z0), jnp.asarray(h0)), xs)
    sw = lambda a: jnp.swapaxes(a, 0, 1)
    z = jnp.concatenate([jnp.asarray(z0)[:, None], sw(zs)], 1)
    h = jnp.concatenate([jnp.asarray(h0)[:, None], sw(hs)], 1)
    return {"z": z, "h": h, "u": sw(us), "s": sw(ss)}


def ar1_drive(key, N, T, k, tau_s: float, sigma: float, dt: float = CTRL_DT):
    """Stationary AR(1) upstream drive q (doc eq. 6.2): q_{t+1} = a q_t + sqrt(1-a^2) sigma xi,
    q_0 ~ N(0, sigma^2), a = exp(-dt/tau) (tau = 0 -> white)."""
    a = 0.0 if tau_s <= 0 else float(np.exp(-dt / tau_s))
    k0, k1 = jax.random.split(key)
    q0 = sigma * jax.random.normal(k0, (N, k))
    xi = jax.random.normal(k1, (T, N, k))

    def step(q, x):
        qn = a * q + np.sqrt(1 - a * a) * sigma * x
        return qn, q

    _, qs = jax.lax.scan(step, q0, xi)
    return jnp.swapaxes(qs, 0, 1)
