"""Predictor-based subspace identification (PBSID-opt; Chiuso 2007, van Wingerden & Verhaegen 2009).

Closed-loop-consistent identification of the innovation-form model
    x_{k+1} = A x_k + B u_k + K e_k,    y_k = C x_k + e_k
from data where u may depend on past y (feedback). Here y = neural state h (n), u = sensory
input s (m). Steps:
  1. VARX of order p: y_k = sum_j Xi_j z_{k-j} + e_k, z = [u; y]  (multi-trial least squares)
  2. Markov parameters Xi_j = C At^{j-1} Bt with At = A - K C, Bt = [B, K]
  3. Gamma*Kp*Zp from the (lower-triangular truncated) Markov-parameter Hankel; SVD -> states
  4. Regressions for C (y on x) and [A, B, K] (x_{k+1} on [x, u, e])
Order is chosen by the caller (validation prediction error). With order == n and C invertible
the recorded-coordinate operators are A_y = C A C^{-1}, B_y = C B.
"""

from __future__ import annotations

import numpy as np


def _past_stack(z, p):
    """z [N, T, d] -> Zp [N, T-p, p*d] with block j (0-based) = z_{k-1-j}."""
    N, T, d = z.shape
    return np.concatenate([z[:, p - 1 - j:T - 1 - j] for j in range(p)], -1)


def pbsid_opt(y, u, p: int, order: int, f: int | None = None, ridge: float = 1e-8):
    """y [N, T, ny], u [N, T, nu] -> dict(A, B, C, K, sv). Trials are independent sequences."""
    y = np.asarray(y, np.float64)
    u = np.asarray(u, np.float64)
    N, T, ny = y.shape
    nu = u.shape[-1]
    f = p if f is None else f
    z = np.concatenate([u, y], -1)
    dz = nu + ny
    Zp = _past_stack(z, p)                      # [N, T-p, p*dz], rows k = p..T-1
    Yk = y[:, p:]                               # [N, T-p, ny]
    Zf, Yf = Zp.reshape(-1, p * dz), Yk.reshape(-1, ny)
    G = Zf.T @ Zf + ridge * np.eye(p * dz)
    Xi = np.linalg.solve(G, Zf.T @ Yf).T        # [ny, p*dz]; block j = C At^j Bt (lag j+1)
    blocks = [Xi[:, j * dz:(j + 1) * dz] for j in range(p)]
    # State x_k = sum_j At^j Bt z_{k-1-j}; Gamma row block i = C At^i, so row block i of
    # Gamma Kp Zp(k) = sum_j C At^{i+j} Bt z_{k-1-j} = sum_j Xi_{i+j} z_{k-1-j} (truncated at p).
    rows = []
    for i in range(f):
        rb = np.zeros((ny, p * dz))
        for j in range(p - i):
            rb[:, j * dz:(j + 1) * dz] = blocks[i + j]
        rows.append(rb)
    GKZ = np.vstack(rows) @ Zf.T                # [f*ny, samples]
    U, S, Vt = np.linalg.svd(GKZ, full_matrices=False)
    X = (np.diag(np.sqrt(S[:order])) @ Vt[:order]).T     # [samples, order]
    X = X.reshape(N, T - p, order)
    # C, e from y_k = C x_k + e_k
    Xf = X.reshape(-1, order)
    C = np.linalg.lstsq(Xf, Yf, rcond=None)[0].T
    E = (Yf - Xf @ C.T).reshape(N, T - p, ny)
    # [A, B, K] from x_{k+1} = A x_k + B u_k + K e_k
    R = np.concatenate([X[:, :-1], u[:, p:-1], E[:, :-1]], -1).reshape(-1, order + nu + ny)
    Xn = X[:, 1:].reshape(-1, order)
    Th = np.linalg.lstsq(R, Xn, rcond=None)[0].T
    A, B, K = Th[:, :order], Th[:, order:order + nu], Th[:, order + nu:]
    return {"A": A, "B": B, "C": C, "K": K, "sv": S, "order": order, "p": p}


def to_recorded(model):
    """(A_y, B_y) = (C A C^+, C B); exact only when order == ny and C is invertible."""
    C = model["C"]
    Cp = np.linalg.pinv(C)
    return C @ model["A"] @ Cp, C @ model["B"]


def one_step_error(model, y, u):
    """Mean squared one-step prediction error of the innovation-form Kalman predictor on held-out
    trials (used for order / p selection)."""
    A, B, C, K = model["A"], model["B"], model["C"], model["K"]
    y = np.asarray(y); u = np.asarray(u)
    N, T, ny = y.shape
    x = np.zeros((N, A.shape[0]))
    err = 0.0
    for t in range(T - 1):
        e = y[:, t] - x @ C.T
        if t >= model["p"]:
            err += (e ** 2).sum()
        x = x @ A.T + u[:, t] @ B.T + e @ K.T
    return err / (N * (T - 1 - model["p"]) * ny)
