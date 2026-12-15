"""Evaluation: operator errors and closed-loop response prediction from an estimated controller
combined with a known (or linearized) body (doc sections 4.3, 5.4, 8.1).

Linear closed loop in deviation coordinates (body state x, neural h, sensory s, command u):
    s_t     = S x_t + c_t                      (c: cursor / sensory intervention)
    h_{t+1} = A h_t + B s_t (+ stim_t)
    u_t     = R h_t        if readout_lag == 0  (linear observer: u_t = -K h_t)
            = R h_{t+1}    if readout_lag == 1  (MTA GRU: u_t = H(h_{t+1}))
    x_{t+1} = Px x_t + Pu u_t + Pf f_t
Sensory replay sets s_t = c_t (deviations removed, interventions kept); command replay sets u_t = 0
in deviation coordinates.
"""

from __future__ import annotations

import numpy as np


def rel_fro(est, true):
    return float(np.linalg.norm(est - true) / max(np.linalg.norm(true), 1e-12))


def abs_fro(est, true):
    return float(np.linalg.norm(est - true))


def closed_loop_predict(A, B, R, Px, Pu, Pf, S, T, *, f=None, c=None, stim=None, x0=None, h0=None,
                        readout_lag: int = 0, replay_s: bool = False, replay_u: bool = False, C_out=None):
    """Batched linear closed-loop propagation. f [N, T, df], c [N, T, m], stim [N, T, n].
    C_out: for latent-state controller models (PBSID / SubspaceDMDc with order != n) the controller
    state is latent and the recorded neural deviation is C_out @ state (deterministic part of the
    innovation-form model). Returns dict h [N, T+1, n], x [N, T+1, nx], u [N, T, nu], s [N, T, m]."""
    if C_out is not None:
        out = closed_loop_predict(A, B, R @ C_out, Px, Pu, Pf, S, T, f=f, c=c, x0=x0, readout_lag=readout_lag,
                                  replay_s=replay_s, replay_u=replay_u)
        out["h"] = out["h"] @ C_out.T
        return out
    n, nx, nu, m = A.shape[0], Px.shape[0], Pu.shape[1], S.shape[0]
    N = next(a.shape[0] for a in (f, c, stim, x0, h0) if a is not None)
    f = np.zeros((N, T, Pf.shape[1])) if f is None else f
    c = np.zeros((N, T, m)) if c is None else c
    stim = np.zeros((N, T, n)) if stim is None else stim
    x = np.zeros((N, nx)) if x0 is None else np.asarray(x0, float)
    h = np.zeros((N, n)) if h0 is None else np.asarray(h0, float)
    H, X, U, Ss = [h], [x], [], []
    for t in range(T):
        s = c[:, t] if replay_s else x @ S.T + c[:, t]
        h_next = h @ A.T + s @ B.T + stim[:, t]
        u = (h if readout_lag == 0 else h_next) @ R.T
        if replay_u:
            u = np.zeros_like(u)
        x = x @ Px.T + u @ Pu.T + f[:, t] @ Pf.T
        h = h_next
        H.append(h); X.append(x); U.append(u); Ss.append(s)
    return {"h": np.stack(H, 1), "x": np.stack(X, 1), "u": np.stack(U, 1), "s": np.stack(Ss, 1)}


def nrmse(pred, true, axis=None):
    """RMSE normalized by the RMS of the true response (scale-free per variable)."""
    err = np.sqrt(np.mean((pred - true) ** 2, axis=axis))
    scale = np.sqrt(np.mean(true ** 2, axis=axis))
    return err / np.maximum(scale, 1e-12)


def loop_modes(J, dt: float):
    """Eigenvalues of a discrete loop Jacobian -> (decay time constants s, frequencies Hz)."""
    ev = np.linalg.eigvals(J)
    mag = np.abs(ev)
    tau = -dt / np.log(np.clip(mag, 1e-12, 1 - 1e-12))
    freq = np.abs(np.angle(ev)) / (2 * np.pi * dt)
    return ev, tau, freq


TAU_CAP_S = 100.0


def dominant_timescale(A, dt: float):
    """Slowest decay time constant (s); non-decaying modes (|lambda| >= 1) are reported as TAU_CAP_S."""
    mag = np.abs(np.linalg.eigvals(A)).max()
    if mag >= 1.0:
        return TAU_CAP_S
    return float(min(-dt / np.log(mag), TAU_CAP_S))


def bootstrap_ci(samples, q=(2.5, 97.5)):
    s = np.asarray(samples)
    return [float(v) for v in np.percentile(s, q, axis=0)]
