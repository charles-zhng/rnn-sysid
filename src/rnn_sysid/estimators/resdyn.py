"""Residual dynamics (Galgali, Sahani & Mante 2023, Nat Neurosci 26:326) — Python port.

Follows the official MATLAB pipeline (github.com/anirgalgali/residual-dynamics @13b6563,
`fit_residual_dynamics` -> `estimateDynamicsTwoStageLS`) and the bioRxiv v2 Methods:

  1. Residuals: single trials minus the condition-average trajectory (train trials only).
     (Session alignment is skipped, as in the paper's RNN analyses.)
  2. Dynamics subspace: time-varying future-past Hankel covariance H_t (order q = 5) per time
     step; rank r by 50/50 hold-out CV with the 1-SE rule; C_t = first block row of
     U_r S_r^{1/2}; U_dyn = left singular vectors of [C_t]_t.
  3. Latent residuals x~_t = U_dyn^d' z~_t. Stage 1 (per t, unregularized): x~_t regressed on its
     past lags [x~_{t-1} .. x~_{t-l}] (instruments) -> denoised x^_t.
  4. Stage 2: min sum_t ||x~_{t+1} - A_t x^_t||^2 + alpha sum_t ||A_{t+1} - A_t||^2 (squared-L2
     first-difference penalty), solved in closed form (here by a block-tridiagonal solve; rows of
     A_t decouple and share the system matrix).
  (d, l) by 5-fold CV of the stage-1 reconstruction error in the full space (1-SE rule, fewest
  parameters l d^2); alpha by 5-fold CV of the stage-2 test error (1-SD rule, largest alpha as in
  the RNN script).

Deviations (documented): one condition label per trial (target), one epoch; time-invariant
U_dyn shared across conditions as in the paper. The model has no input term: its target includes
recurrence distributed through the sensorimotor loop (doc section 7).
Recorded-coordinate operators: A_rec_t = U A_t U' (exact basis change when d = n).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

Q_HANKEL = 5
ALPHAS = (1e-5, 1e-3, 1e-1, 1e1, 5e1, 1e2, 2e2, 5e2, 1e3, 1e4, 1e5)


def residuals(y, groups, train_mask):
    """y [N, T, n] -> residuals with train-trial condition means removed."""
    y = np.asarray(y, np.float64)
    out = np.empty_like(y)
    for g in np.unique(groups):
        sel = groups == g
        out[sel] = y[sel] - y[sel & train_mask].mean(0)
    return out


def hankel_mats(z, q=Q_HANKEL):
    """z [K, T, n] -> H [T-2q+1, n q, n q], H_t = Cov(future_t, past_t); time index t = q..T-q."""
    K, T, n = z.shape
    z = z - z.mean(0)
    ts = np.arange(q, T - q + 1)
    fut = np.stack([np.concatenate([z[:, t + i] for i in range(q)], -1) for t in ts])       # [Tt, K, nq]
    past = np.stack([np.concatenate([z[:, t - 1 - j] for j in range(q)], -1) for t in ts])
    return jnp.einsum("tki,tkj->tij", jnp.asarray(fut), jnp.asarray(past)) / (K - 1)


def choose_hankel_rank(z, ranks, n_cv=20, seed=0, q=Q_HANKEL):
    rng = np.random.default_rng(seed)
    K = z.shape[0]
    errs = np.zeros((n_cv, len(ranks)))
    for c in range(n_cv):
        perm = rng.permutation(K)
        tr, te = perm[: K // 2], perm[K // 2:]
        Htr, Hte = hankel_mats(z[tr], q), hankel_mats(z[te], q)
        U, S, Vt = jnp.linalg.svd(Htr)
        for j, r in enumerate(ranks):
            Hr = jnp.einsum("tir,tr,trj->tij", U[:, :, :r], S[:, :r], Vt[:, :r])
            errs[c, j] = float(jnp.mean(jnp.linalg.norm(Hte - Hr, axis=(1, 2))))
    m, se = errs.mean(0), errs.std(0) / np.sqrt(n_cv)
    i = int(np.argmin(m))
    return int(ranks[int(np.where(m <= m[i] + se[i])[0][0])]), errs


def dynamics_subspace(z, r, q=Q_HANKEL):
    H = hankel_mats(z, q)
    U, S, _ = jnp.linalg.svd(H)
    O = U[:, :, :r] * jnp.sqrt(S[:, None, :r])
    n = z.shape[-1]
    C_all = jnp.concatenate(list(O[:, :n, :]), axis=1)        # [n, Tt*r]
    Ud, Sd, _ = jnp.linalg.svd(C_all, full_matrices=False)
    return np.asarray(Ud), np.asarray(Sd)


def stage1(x, l):
    """x [K, T, d] -> denoised xh [K, T, d] (valid for t >= l; zeros before), betas per t."""
    K, T, d = x.shape
    xh = np.zeros_like(x)
    for t in range(l, T):
        P = np.concatenate([x[:, t - 1 - j] for j in range(l)], -1)      # [K, d l]
        beta = np.linalg.lstsq(P, x[:, t], rcond=None)[0]
        xh[:, t] = P @ beta
    return xh


def stage1_apply(x_tr, x_te, l):
    """Fit stage-1 betas on train trials, predict test trials."""
    K, T, d = x_te.shape
    xh = np.zeros_like(x_te)
    for t in range(l, T):
        Ptr = np.concatenate([x_tr[:, t - 1 - j] for j in range(l)], -1)
        beta = np.linalg.lstsq(Ptr, x_tr[:, t], rcond=None)[0]
        Pte = np.concatenate([x_te[:, t - 1 - j] for j in range(l)], -1)
        xh[:, t] = Pte @ beta
    return xh


def stage2(xh, x, t0, alpha):
    """Smoothed TV regression of x_{t+1} on xh_t for t = t0..T-2. Rows of A_t decouple:
    for each output row, minimize sum_t ||y_t - a_t X_t||^2 + alpha sum ||a_{t+1}-a_t||^2,
    a block-tridiagonal system shared by all rows. Returns A [Tt, d, d]."""
    X = jnp.asarray(xh[:, t0:-1])          # [K, Tt, d]
    Y = jnp.asarray(x[:, t0 + 1:])         # [K, Tt, d]
    Tt, d = X.shape[1], X.shape[2]
    G = jnp.einsum("kti,ktj->tij", X, X)                 # [Tt, d, d]
    R = jnp.einsum("kti,ktj->tij", X, Y)                 # [Tt, d(in), d(out)]
    deg = jnp.full(Tt, 2.0).at[0].set(1.0).at[-1].set(1.0) if Tt > 1 else jnp.zeros(1)
    Dg = G + alpha * deg[:, None, None] * jnp.eye(d)     # diagonal blocks
    off = -alpha * jnp.eye(d)                            # sub/super-diagonal blocks
    # block Thomas algorithm
    def fwd(carry, inp):
        Cp, Rp = carry
        Dt, Rt = inp
        M = Dt - off @ Cp
        Minv = jnp.linalg.inv(M)
        Cn = Minv @ off
        Rn = Minv @ (Rt - off @ Rp)
        return (Cn, Rn), (Cn, Rn)
    (_, _), (Cs, Rs) = jax.lax.scan(fwd, (jnp.zeros((d, d)), jnp.zeros((d, d))), (Dg, R))
    def bwd(xn, inp):
        Ct, Rt = inp
        xt = Rt - Ct @ xn
        return xt, xt
    _, sol = jax.lax.scan(bwd, jnp.zeros((d, d)), (Cs, Rs), reverse=True)
    return np.asarray(jnp.swapaxes(sol, 1, 2))           # A_t = sol_t^T  ([out, in])


def _folds(K, n_folds, rng):
    perm = rng.permutation(K)
    return np.array_split(perm, n_folds)


def fit(y, groups, train_mask, *, dims=None, lags=(1, 2, 3, 4, 5), ranks=None, n_folds=5, seed=0,
        q=Q_HANKEL, alphas=ALPHAS, fixed=None):
    """Full pipeline on y [N, T, n] (neural states). Returns dict with A [Tt, n, n] (recorded
    coordinates, aligned so A[k] maps t0+k -> t0+k+1), U, d, l, r, alpha, t0."""
    rng = np.random.default_rng(seed)
    z = residuals(y, np.asarray(groups), np.asarray(train_mask))[np.asarray(train_mask)]
    K, T, n = z.shape
    dims = dims or sorted({min(v, n) for v in (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 32, 64, 128, 256)})
    ranks = ranks or list(range(1, min(n * q, 12 if n <= 12 else 32) + 1))
    if fixed is None:
        r, _ = choose_hankel_rank(z, ranks, seed=seed, q=q)
        lmax = max(lags)
        errs = {}
        for fold in _folds(K, n_folds, rng):
            te = np.zeros(K, bool); te[fold] = True
            ztr, zte = z[~te] - z[~te].mean(0), z[te] - z[~te].mean(0)
            U, _ = dynamics_subspace(ztr, r, q)
            for d in dims:
                Ud = U[:, :d]
                xtr, xte = ztr @ Ud, zte @ Ud
                for l in lags:
                    xh = stage1_apply(xtr, xte, l)
                    rec = xh[:, lmax:] @ Ud.T
                    errs.setdefault((d, l), []).append(float(np.mean(np.sum((rec - zte[:, lmax:]) ** 2, -1))))
        keys = list(errs)
        m = np.array([np.mean(errs[k]) for k in keys]); se = np.array([np.std(errs[k]) / np.sqrt(n_folds) for k in keys])
        i = int(np.argmin(m))
        ok = [k for j, k in enumerate(keys) if m[j] <= m[i] + se[i]]
        d, l = min(ok, key=lambda k: (k[1] * k[0] ** 2, -k[0]))
        U, _ = dynamics_subspace(z, r, q)
        Ud = U[:, :d]
        x = z @ Ud
        xh_all = stage1(x, l)
        aerr = {a: [] for a in alphas}
        for rep in range(5):
            for fold in _folds(K, n_folds, np.random.default_rng(seed + 100 + rep)):
                te = np.zeros(K, bool); te[fold] = True
                for a in alphas:
                    A = stage2(xh_all[~te], x[~te], l, a)
                    pred = np.einsum("tij,ktj->kti", A, xh_all[te, l:-1])
                    aerr[a].append(float(np.mean((pred - x[te, l + 1:]) ** 2)))
        am = np.array([np.mean(aerr[a]) for a in alphas]); asd = np.array([np.std(aerr[a]) for a in alphas])
        j = int(np.argmin(am))
        alpha = max(a for k, a in enumerate(alphas) if am[k] <= am[j] + asd[j])
    else:
        r, d, l, alpha = fixed["r"], fixed["d"], fixed["l"], fixed["alpha"]
        U, _ = dynamics_subspace(z, r, q)
        Ud = U[:, :d]
        x = z @ Ud
        xh_all = stage1(x, l)
    A_lat = stage2(xh_all, x, l, alpha)
    A_rec = np.einsum("ij,tjk,lk->til", Ud, A_lat, Ud)
    return {"A": A_rec, "A_latent": A_lat, "U": Ud, "d": d, "l": l, "r": r, "alpha": alpha, "t0": l}
