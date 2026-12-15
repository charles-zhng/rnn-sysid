"""Local controller regression: ordinary least squares (DMDc form) and external-probe IV (2SLS).

Model (doc eq. 2.2): dh_{t+1} = A dh_t + B ds_t + e_t, regressors phi_t = [dh_t; ds_t].
Instruments (doc 3.2): zeta_t = [p_t; p_{t-1}; ...; p_{t-l}] (injected sensory probes).

Arrays use the project index convention: h [N, T+1, n] with h[:, t+1] = F(h[:, t], s[:, t]);
s, p [N, T, m]. All functions are pure jnp and run on the default (GPU) device; bootstrap
resamples whole trials and is vmapped.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


def center(x, groups, train_mask=None):
    """Subtract the per-(group, time) mean computed on training trials only.
    x [N, T, d]; groups [N] int condition labels (target / context)."""
    x = jnp.asarray(x)
    groups = np.asarray(groups)
    tm = np.ones(len(groups), bool) if train_mask is None else np.asarray(train_mask)
    out = x
    for g in np.unique(groups):
        sel = groups == g
        mu = x[sel & tm].mean(0)
        out = out.at[sel].add(-mu)
    return out


def stack_samples(dh, ds, p, t0: int, t1: int, lags: int = 0):
    """Flatten a time window [t0, t1) into regression samples.
    Returns Y [N, nt, n], X [N, nt, n+m], Z [N, nt, m*(lags+1)] (Z None if p is None)."""
    assert t0 - lags >= 0, "window start must leave `lags` steps of probe history"
    Y = dh[:, t0 + 1:t1 + 1]
    X = jnp.concatenate([dh[:, t0:t1], ds[:, t0:t1]], -1)
    Z = None
    if p is not None:
        Z = jnp.concatenate([p[:, t0 - k:t1 - k] for k in range(lags + 1)], -1)
    return Y, X, Z


def _flat(a):
    return a.reshape(-1, a.shape[-1])


def ols(X, Y, ridge: float = 0.0):
    """Theta [n, n+m] minimizing ||Y - X Theta^T||; SVD solve (min-norm when rank deficient)."""
    X, Y = _flat(X), _flat(Y)
    if ridge > 0:
        d = X.shape[1]
        X = jnp.concatenate([X, jnp.sqrt(ridge) * jnp.eye(d)], 0)
        Y = jnp.concatenate([Y, jnp.zeros((d, Y.shape[1]))], 0)
    theta, *_ = jnp.linalg.lstsq(X, Y)
    return theta.T


def iv_2sls(X, Y, Z, ridge: float = 0.0):
    """Two-stage least squares via QR of the instruments: X_hat = Qz Qz^T X; Theta = lstsq(X_hat, Y)."""
    X, Y, Z = _flat(X), _flat(Y), _flat(Z)
    Qz, _ = jnp.linalg.qr(Z)
    Xh = Qz @ (Qz.T @ X)
    return ols(Xh, Y, ridge)


def split(theta, n):
    return theta[:, :n], theta[:, n:]


def canonical_correlations(X, Z):
    """Singular values of the whitened cross-moment Sxx^{-1/2} Sxz Szz^{-1/2} (instrument
    strength; zero values = directions of phi with no instrument information)."""
    X, Z = _flat(X), _flat(Z)
    X = X - X.mean(0)
    Z = Z - Z.mean(0)
    Qx, Rx = jnp.linalg.qr(X)
    Qz, Rz = jnp.linalg.qr(Z)
    return jnp.linalg.svd(Qx.T @ Qz, compute_uv=False)


def regressor_singular_values(X):
    """Normalized singular values of the regressor matrix (nominal-data rank diagnostics)."""
    X = _flat(X)
    sv = jnp.linalg.svd(X - X.mean(0), compute_uv=False)
    return sv / sv[0]


def bootstrap(fit_fn, arrays, key, n_boot: int = 200):
    """Whole-trial bootstrap: arrays is a tuple of [N, ...] trial arrays passed to fit_fn."""
    N = arrays[0].shape[0]
    idx = jax.random.randint(key, (n_boot, N), 0, N)

    def one(ix):
        return fit_fn(*[a[ix] for a in arrays])

    return jax.lax.map(one, idx)


# ---------------------------------------------------------------------------
# float64 cross-moment versions (numpy). Used for the arm, where JAX runs in float32 alongside MJX
# and the regressors are ill-conditioned (n up to 256); the moments are accumulated in float64.
# ---------------------------------------------------------------------------

def moments(Y, X, Z=None):
    """Second moments in float64 from [N, nt, d] (or flattened) arrays."""
    Y, X = (np.asarray(a, np.float64).reshape(-1, np.shape(a)[-1]) for a in (Y, X))
    m = {"XX": X.T @ X, "XY": X.T @ Y, "YY": Y.T @ Y, "n": X.shape[0], "Xm": X.mean(0)}
    if Z is not None:
        Z = np.asarray(Z, np.float64).reshape(-1, np.shape(Z)[-1])
        m.update(ZZ=Z.T @ Z, ZX=Z.T @ X, ZY=Z.T @ Y, Zm=Z.mean(0))
    return m


def ols_m(m, ridge=0.0):
    G = m["XX"] + ridge * np.eye(m["XX"].shape[0])
    return np.linalg.lstsq(G, m["XY"], rcond=None)[0].T


def iv_m(m, ridge=0.0):
    """2SLS from moments: Theta' = (X'Pz X)^-1 X'Pz Y with Pz = Z (Z'Z)^-1 Z'."""
    W = np.linalg.solve(m["ZZ"], m["ZX"])              # (Z'Z)^-1 Z'X
    G = m["ZX"].T @ W + ridge * np.eye(m["ZX"].shape[1])
    rhs = W.T @ m["ZY"]
    return np.linalg.lstsq(G, rhs, rcond=None)[0].T


def canonical_correlations_m(m):
    n = m["n"]
    Sxx = m["XX"] / n - np.outer(m["Xm"], m["Xm"])
    Szz = m["ZZ"] / n - np.outer(m["Zm"], m["Zm"])
    Szx = m["ZX"] / n - np.outer(m["Zm"], m["Xm"])
    Lx = np.linalg.cholesky(Sxx + 1e-12 * np.trace(Sxx) / len(Sxx) * np.eye(len(Sxx)))
    Lz = np.linalg.cholesky(Szz + 1e-12 * np.trace(Szz) / len(Szz) * np.eye(len(Szz)))
    K = np.linalg.solve(Lz, Szx) @ np.linalg.inv(Lx).T
    return np.linalg.svd(K, compute_uv=False)
