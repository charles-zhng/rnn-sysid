"""Identification under realistic recording and perturbation conditions (Exps 5-6).

What the experimenter has: a subset of units y = h[idx] + recording noise, the sensory signal s
(kinematics + displayed cursor), muscle commands u (EMG), and the injected perturbation history
(probes, cursor jitter or hand forces). The full network state is never available, so the
controller is scored by its sensory-to-recorded-neuron impulse response
    G_k = C_rec A^k B     (y[t+1+k] response to an impulse in s[t]),
which is defined for any model order and any recorded subset.

Every controller model is returned as a state-space triple (A, B, C) in deviation coordinates:
    z[t+1] = A z[t] + B ds[t],   dy[t+1] = C z[t+1].

Estimators (all on centered data, trials x time):
  * arx_fit      y[t+1] = sum_{j<d} a_j y[t-j] + b_j s[t-j]; OLS ("DMDc with delays", standard
                 practice) or 2SLS with perturbation-history instruments.
  * fir_iv_fit   y[t+1] = sum_{k<K} G_k s[t-k]; 2SLS with perturbation-history instruments. No state,
                 so partial observation does not matter; consistent under drive and recording noise.
  * InputDSA / PBSID come from estimators/ (wrapped by the experiment script).

Selection rule shared by all methods (probe_response_score): on validation trials, the residual of
the model's input-driven response, y[t+1] - sum_k G_k s[t-k] (full history; trials start at the
equilibrium), projected onto the perturbation history. Drive and recording noise are independent of
the perturbations, so the projection removes them: this is the instrumental-variable moment
condition evaluated over the whole impulse response (multi-step, state free).
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# observation model
# ---------------------------------------------------------------------------

def choose_units(n, n_rec, seed):
    return np.sort(np.random.default_rng(seed).choice(n, size=n_rec, replace=False))


def observe(h, idx, noise_ratio, unit_std, seed):
    """Recorded units h[..., idx] plus white Gaussian noise of std noise_ratio x (that unit's
    deviation std, unit_std[idx]) per 10 ms bin."""
    y = np.asarray(h, np.float64)[..., idx]
    if noise_ratio > 0:
        rng = np.random.default_rng(seed)
        y = y + noise_ratio * unit_std[idx] * rng.standard_normal(y.shape)
    return y


def center_time(x, mean=None):
    """Deviation from the across-trial mean at each time step (the experimenter does not know the
    equilibrium). Returns (deviation, mean); pass the training mean to center validation data."""
    x = np.asarray(x, np.float64)
    mu = x.mean(0) if mean is None else mean
    return x - mu, mu


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def lagged(x, t0, t1, lags):
    """x [N, T, d] -> [N, t1-t0, d*len(lags)] with block j = x[:, t-lags[j]]. Samples before the
    trial start are zero: trials start at the hold equilibrium with no perturbation history."""
    x = np.asarray(x)
    pad = max(0, max(lags) - t0)
    if pad:
        x = np.concatenate([np.zeros((x.shape[0], pad) + x.shape[2:], x.dtype), x], 1)
        t0, t1 = t0 + pad, t1 + pad
    return np.concatenate([x[:, t0 - k:t1 - k] for k in lags], -1)


def _flat(a):
    return a.reshape(-1, a.shape[-1])


def ridge_solve(G, rhs, ridge_rel, per_coef=False):
    """Ridge solve. Default penalty: ridge_rel x mean diagonal (isotropic). per_coef=True penalizes
    each coefficient by ridge_rel x its own regressor's second moment, i.e. ridge in standardized
    coordinates, so low-variance regressors (the sensory inputs next to large neural states) are not
    shrunk more than the others."""
    if per_coef:
        return np.linalg.solve(G + ridge_rel * np.diag(np.maximum(np.diag(G), 1e-300)), rhs)
    lam = ridge_rel * np.trace(G) / len(G)
    return np.linalg.solve(G + lam * np.eye(len(G)), rhs)


def tsls(X, Y, Z, ridge_rel=0.0):
    """2SLS Theta [dy, dx] for Y ~ X Theta' with instruments Z (flattened samples). The first stage
    is ridge-free least squares (Z has more columns than X), the second stage is ridged."""
    X, Y, Z = _flat(X), _flat(Y), _flat(Z)
    Qz, _ = np.linalg.qr(Z)
    Xh = Qz @ (Qz.T @ X)
    return ridge_solve(Xh.T @ Xh, Xh.T @ Y, ridge_rel).T


def ols(X, Y, ridge_rel=0.0):
    X, Y = _flat(X), _flat(Y)
    return ridge_solve(X.T @ X, X.T @ Y, ridge_rel).T


def instrument_lags(n_pert, m, K):
    """Instrument lags 0..L with n_pert * (L + 1) >= m * K + margin (perturbations on fewer channels
    than the sensory signal need a longer history, identified through the loop)."""
    L = int(np.ceil((m * K + 2 * m) / n_pert))
    return list(range(L))


# ---------------------------------------------------------------------------
# estimators -> state-space (A, B, C)
# ---------------------------------------------------------------------------

def arx_to_ss(Th, ny, m, d):
    """Theta [ny, d*ny + d*m] (blocks y[t-j], j<d, then s[t-j], j<d) -> (A, B, C) with state
    z[t+1] = [y[t+1], ..., y[t+2-d], s[t], ..., s[t+2-d]] driven by s[t]."""
    a = [Th[:, j * ny:(j + 1) * ny] for j in range(d)]
    b = [Th[:, d * ny + j * m: d * ny + (j + 1) * m] for j in range(d)]
    nz = d * ny + (d - 1) * m
    A = np.zeros((nz, nz)); B = np.zeros((nz, m)); C = np.zeros((ny, nz))
    # z[t] = [y[t..t-d+1], s[t-1..t-d+1]]
    for j in range(d):
        A[:ny, j * ny:(j + 1) * ny] = a[j]
    for j in range(1, d):
        A[:ny, d * ny + (j - 1) * m: d * ny + j * m] = b[j]
    B[:ny] = b[0]
    for j in range(1, d):                     # shift y blocks
        A[j * ny:(j + 1) * ny, (j - 1) * ny:j * ny] = np.eye(ny)
    if d > 1:
        B[d * ny:d * ny + m] = np.eye(m)      # s[t] enters the first s slot
        for j in range(2, d):                 # shift s blocks
            A[d * ny + (j - 1) * m: d * ny + j * m, d * ny + (j - 2) * m: d * ny + (j - 1) * m] = np.eye(m)
    C[:, :ny] = np.eye(ny)
    return A, B, C


def arx_fit(y, s, t0, d, method="ols", z=None, inst_lags=None, ridge_rel=0.0):
    """y [N, T+1, ny] (y[:, t+1] after s[:, t]), s [N, T, m] centered; fit window [t0, T)."""
    ny, m, T = y.shape[-1], s.shape[-1], s.shape[1]
    X = np.concatenate([lagged(y, t0, T, range(d)), lagged(s, t0, T, range(d))], -1)
    Y = y[:, t0 + 1:T + 1]
    if method == "ols":
        Th = ols(X, Y, ridge_rel)
    else:
        Th = tsls(X, Y, lagged(z, t0, T, inst_lags), ridge_rel)
    return arx_to_ss(Th, ny, m, d)


def fir_to_ss(G):
    """FIR kernel G [K, ny, m] -> (A, B, C): z[t+1] = [s[t], ..., s[t-K+1]] (shift register)."""
    K, ny, m = G.shape
    A = np.zeros((K * m, K * m)); A[m:, :-m] = np.eye((K - 1) * m)
    B = np.zeros((K * m, m)); B[:m] = np.eye(m)
    C = np.concatenate(list(G), 1)
    return A, B, C


def fir_fit(y, s, t0, K, method="iv", z=None, inst_lags=None, ridge_rel=0.0):
    """Controller impulse response directly: y[t+1] = sum_{k<K} G_k s[t-k]."""
    T = s.shape[1]
    X = lagged(s, t0, T, range(K))
    Y = y[:, t0 + 1:T + 1]
    Th = ols(X, Y, ridge_rel) if method == "ols" else tsls(X, Y, lagged(z, t0, T, inst_lags), ridge_rel)
    m = s.shape[-1]
    G = np.stack([Th[:, k * m:(k + 1) * m] for k in range(K)])
    return fir_to_ss(G)


# ---------------------------------------------------------------------------
# orthonormal-basis kernels: long impulse responses with few parameters. A plain FIR truncated at K
# lags is biased when the controller has slow modes (GRU timescales reach seconds): the omitted lags
# are correlated with the included ones and with the instruments. The kernel is expanded on the
# first `taps` unit delays plus a Laguerre family with pole a (time constant -dt/ln a), so it spans
# seconds with ~10 functions per input channel.
# ---------------------------------------------------------------------------

def basis_irfs(taps=4, n_lag=6, a=0.9, L=300):
    """Impulse responses phi [n_basis, L] of the basis filters."""
    from scipy.signal import lfilter
    d = np.zeros(L); d[0] = 1
    out = [np.roll(d, k) * (np.arange(L) >= k) for k in range(taps)]
    x = lfilter([np.sqrt(1 - a * a)], [1, -a], d)
    x = np.concatenate([np.zeros(taps), x])[:L]          # Laguerre part starts after the taps
    for _ in range(n_lag):
        out.append(x.copy())
        x = lfilter([-a, 1], [1, -a], x)
    return np.stack(out)


def basis_filter(x, phi):
    """x [N, T, d] -> [N, T, n_basis * d]: each channel convolved with each basis kernel (causal,
    zero history before the trial start). Block j = basis j."""
    N, T, d = x.shape
    nf = 2 * T
    Xf = np.fft.rfft(x, nf, axis=1)
    out = []
    for ph in phi:
        Pf = np.fft.rfft(ph[:T], nf)
        out.append(np.fft.irfft(Xf * Pf[None, :, None], nf, axis=1)[:, :T])
    return np.concatenate(out, -1)


def obf_kernel(Th, phi, m, L):
    """Coefficients Th [ny, n_basis*m] -> kernel G [L, ny, m]."""
    nb = len(phi)
    W = Th.reshape(Th.shape[0], nb, m)
    return np.einsum("ybm,bl->lym", W, phi[:, :L])


INST_BASIS = dict(taps=8, n_lag=8, a=0.9)


def obf_fit(y, s, t0, t1, phi, method="iv", z=None, phi_z=None, ridge_rel=1e-3):
    """Time-invariant controller kernel on [t0, t1): y[t+1] = sum_j theta_j (phi_j * s)[t]. 2SLS
    instruments: the perturbation history through a richer basis (phi_z). Returns G [L, ny, m]."""
    X = basis_filter(s, phi)[:, t0:t1]
    Y = y[:, t0 + 1:t1 + 1]
    if method == "ols":
        Th = ols(X, Y, ridge_rel)
    else:
        Th = tsls(X, Y, basis_filter(z, phi_z)[:, t0:t1], ridge_rel)
    return obf_kernel(Th, phi, s.shape[-1], phi.shape[1])


def tv_obf_fit(y, s, groups, ts, phi, w, method="iv", z=None, phi_z=None, ridge_rel=1e-3, pool=False):
    """Time-varying kernel from the trial ensemble: at each response time t (trials aligned to the go
    cue), regress y[tau+1] on the basis-filtered sensory history over tau in [t-w, t+w], per
    condition (pool=False) or pooling conditions. Returns G [n_groups, len(ts), L, ny, m]."""
    m = s.shape[-1]
    Xa = basis_filter(s, phi)
    Za = basis_filter(z, phi_z) if method == "iv" else None
    gs = [None] if pool else list(np.unique(groups))
    out = []
    for g in gs:
        sel = np.ones(len(groups), bool) if g is None else groups == g
        rows = []
        for t in ts:
            sl = slice(t - w, t + w + 1)
            X, Y = Xa[sel, sl], y[sel, t - w + 1:t + w + 2]
            Th = ols(X, Y, ridge_rel) if method == "ols" else tsls(X, Y, Za[sel, sl], ridge_rel)
            rows.append(obf_kernel(Th, phi, m, phi.shape[1]))
        out.append(np.stack(rows))
    out = np.stack(out)
    return np.broadcast_to(out, (len(np.unique(groups)),) + out.shape[1:]) if pool else out


# ---------------------------------------------------------------------------
# linear parameter-varying (LPV) kernels: the controller's kernel changes smoothly with the
# operating point. Scheduling variables: time from the go cue (cubic B-splines, dense knots around
# the movement) and target angle (Fourier 1, cos, sin). y[t+1] = sum_{j,q} theta_jq psi_q(t, g)
# (phi_j * s)[t]; one 2SLS over all trials and times with instruments (phi_z * z) (x) psi.
# ---------------------------------------------------------------------------

def time_splines(ts, knots, degree=3):
    from scipy.interpolate import BSpline
    t = np.concatenate([[knots[0]] * degree, knots, [knots[-1]] * degree]).astype(float)
    return BSpline.design_matrix(np.clip(np.asarray(ts, float), knots[0], knots[-1] - 1e-9), t, degree).toarray()


def lpv_psi(ts, angles, knots, n_fourier=1):
    """psi [n_angles, len(ts), Q]: time splines x angle Fourier terms."""
    St = time_splines(ts, knots)
    F = [np.ones_like(angles)]
    for k in range(1, n_fourier + 1):
        F += [np.cos(k * angles), np.sin(k * angles)]
    F = np.stack(F, -1)                                          # [n_angles, nf]
    return np.einsum("tq,af->atqf", St, F).reshape(len(angles), len(ts), -1)


def lpv_regress(X, Y, Z, cond, psi, t0, t1, method="iv", ridge_rel=1e-3, chunk=100):
    """Varying-coefficient regression Y[t] = Theta(t, g) X[t] with Theta = sum_q Theta_q psi_q(t, g).
    X [N, T, P], Y [N, T, ny], Z [N, T, R] (instruments, method="iv"), cond [N] index into psi
    [n_cond, T, Q]. Moments accumulated over trial chunks. Returns Theta [ny, P, Q]."""
    N, ny, P, Q = Y.shape[0], Y.shape[-1], X.shape[-1], psi.shape[-1]
    mom = {}
    for i in range(0, N, chunk):
        sl = slice(i, i + chunk)
        ps = psi[cond[sl], t0:t1]
        Xs = np.einsum("ntp,ntq->ntpq", X[sl, t0:t1], ps).reshape(-1, P * Q)
        Ys = Y[sl, t0:t1].reshape(-1, ny)
        if method == "ols":
            blocks = {"XX": (Xs, Xs), "XY": (Xs, Ys)}
        else:
            Zs = np.einsum("ntp,ntq->ntpq", Z[sl, t0:t1], ps).reshape(-1, Z.shape[-1] * Q)
            blocks = {"ZZ": (Zs, Zs), "ZX": (Zs, Xs), "ZY": (Zs, Ys)}
        for k, (a, b) in blocks.items():
            mom[k] = mom.get(k, 0) + a.T @ b
    if method == "ols":
        Th = ridge_solve(mom["XX"], mom["XY"], ridge_rel, per_coef=True).T
    else:
        ZZ = mom["ZZ"] + 1e-9 * np.trace(mom["ZZ"]) / len(mom["ZZ"]) * np.eye(len(mom["ZZ"]))
        W = np.linalg.solve(ZZ, mom["ZX"])
        Th = ridge_solve(mom["ZX"].T @ W, W.T @ mom["ZY"], ridge_rel, per_coef=True).T
    return Th.reshape(ny, P, Q)


def lpv_fit(y, s, cond, t0, t1, phi, psi, method="iv", z=None, phi_z=None, ridge_rel=1e-3):
    """LPV kernel model: y[t+1] = sum_j theta_j(t, g) (phi_j * s)[t]. Returns kernel(g, t) -> [L, ny, m]."""
    Xb = basis_filter(s, phi)
    Zb = basis_filter(z, phi_z) if method == "iv" else None
    Y = np.concatenate([y[:, 1:], np.zeros_like(y[:, :1])], 1)[:, :s.shape[1]]   # Y[t] = y[t+1]
    Th = lpv_regress(Xb, Y, Zb, cond, psi, t0, t1, method, ridge_rel)
    m = s.shape[-1]
    return lambda g, t: obf_kernel(Th @ psi[g, t], phi, m, phi.shape[1])


def tv_fir_fit(y, s, groups, ts, K, w, method="iv", z=None, inst_lags=None, ridge_rel=1e-3):
    """Time-varying controller impulse response from the trial ensemble: for each condition g and
    time t, regress y[tau+1] on [s[tau], ..., s[tau-K+1]] over the trials of g and tau in [t-w, t+w]
    (2SLS with the perturbation history as instruments, or OLS). Trials are aligned to the go cue, so
    time indexes the movement phase. Returns G [n_groups, len(ts), K, ny, m], G[g, i, k] = weight of
    s[t-k] in y[t+1] at t = ts[i] (indexed by response time, as tv_kernel_truth)."""
    m = s.shape[-1]
    gs = np.unique(groups)
    out = np.zeros((len(gs), len(ts), K, y.shape[-1], m))
    for gi, g in enumerate(gs):
        sel = groups == g
        yg, sg = y[sel], s[sel]
        zg = z[sel] if z is not None else None
        for i, t in enumerate(ts):
            t0, t1 = t - w, t + w + 1
            X = lagged(sg, t0, t1, range(K))
            Y = yg[:, t0 + 1:t1 + 1]
            Th = ols(X, Y, ridge_rel) if method == "ols" else tsls(X, Y, lagged(zg, t0, t1, inst_lags), ridge_rel)
            out[gi, i] = np.stack([Th[:, k * m:(k + 1) * m] for k in range(K)])
    return out


def tv_kernel_truth(A_t, B_t, C, ts, K):
    """Kernel indexed like tv_fir_fit: y[t+1] = sum_k G[t, k] s[t-k] with G[t, k] = C A_t ... A_{t-k+1}
    B_{t-k} (A_t, B_t [T, n, n|m] mean Jacobians along the movement). Returns [len(ts), K, ny, m]."""
    out = []
    for t in ts:
        row, M = [], np.eye(A_t.shape[-1])
        for k in range(K):
            row.append(C @ M @ B_t[t - k])
            M = M @ A_t[t - k]
        out.append(np.stack(row))
    return np.stack(out)


# ---------------------------------------------------------------------------
# impulse responses and scores
# ---------------------------------------------------------------------------

def ss_irf(A, B, C, L):
    out, M = [], np.asarray(B)
    for _ in range(L):
        out.append(C @ M)
        M = A @ M
    return np.stack(out)


def irf_rel_err(G, G0, cols=None):
    if cols is not None:
        G, G0 = G[..., cols], G0[..., cols]
    return float(np.linalg.norm(G - G0) / max(np.linalg.norm(G0), 1e-12))


def convolve(G, s):
    """Input-driven response pred[:, t+1] = sum_{k<=t} G_k s[:, t-k]; G [L, ny, m], s [N, T, m]
    -> [N, T+1, ny] (pred[:, 0] = 0). FFT along time."""
    N, T, m = s.shape
    L = min(len(G), T)
    nf = 2 * T
    Gf = np.fft.rfft(G[:L], nf, axis=0)                  # [F, ny, m]
    Sf = np.fft.rfft(s, nf, axis=1)                      # [N, F, m]
    P = np.fft.irfft(np.einsum("fym,nfm->nfy", Gf, Sf), nf, axis=1)[:, :T]
    return np.concatenate([np.zeros((N, 1, G.shape[1])), P], 1)


def probe_basis(z, t0, t1, lags):
    Q, _ = np.linalg.qr(_flat(lagged(np.asarray(z, np.float64), t0, t1, lags)))
    return Q


def probe_response_score(G, y_va, s_va, Q, t0, t1):
    """Projected residual of the input-driven response on validation trials (see module doc)."""
    r = (y_va - convolve(G, s_va))[:, t0 + 1:t1 + 1]
    Y = y_va[:, t0 + 1:t1 + 1]
    proj = lambda X: Q.T @ _flat(X)
    return float(np.sum(proj(r) ** 2) / np.sum(proj(Y) ** 2))


def one_step_score(model, y_va, s_va, t0, kind):
    """Held-out one-step error for ARX models (the estimator's own criterion)."""
    A, B, C, d = model
    ny = y_va.shape[-1]
    T = s_va.shape[1]
    X = np.concatenate([lagged(y_va, t0, T, range(d)), lagged(s_va, t0, T, range(d))], -1)
    Th = np.concatenate([A[:ny, :d * ny], B[:ny], A[:ny, d * ny:]], 1)
    pred = X @ Th.T
    Y = y_va[:, t0 + 1:T + 1]
    return float(np.sum((Y - pred) ** 2) / np.sum(Y ** 2))


def dominant_timescale(A, dt=0.01, cap=100.0):
    if A.size == 0:
        return 0.0
    mag = np.abs(np.linalg.eigvals(A)).max()
    if mag >= 1:
        return cap
    return float(min(-dt / np.log(max(mag, 1e-12)), cap))


def irf_timescale(G, dt=0.01):
    """Decay time of the impulse-response envelope: time for ||G_k|| to fall to 1/e of its peak,
    measured after the peak (inf-safe; returns the window length if it never falls)."""
    e = np.linalg.norm(G.reshape(len(G), -1), axis=1)
    k0 = int(np.argmax(e))
    below = np.where(e[k0:] < e[k0] / np.e)[0]
    return float((below[0] if len(below) else len(G) - k0) * dt)


# ---------------------------------------------------------------------------
# readout (muscle commands from recorded neurons)
# ---------------------------------------------------------------------------

def readout_fit(y, u, z, t0, r=4, inst_lags=None, ridge_rel=1e-6):
    """u[t] = sum_{j<r} R_j y[t+1-j] (u[t] = H(h[t+1])); 2SLS with perturbation instruments so that
    recording noise does not attenuate the gain. y centered [N, T+1, ny], u centered [N, T, nu].
    Returns R [r, nu, ny]."""
    T = u.shape[1]
    X = lagged(y, t0 + 1, T + 1, range(r))
    Y = u[:, t0:T]
    if inst_lags is None:
        Th = ols(X, Y, ridge_rel)
    else:
        Th = tsls(X, Y, lagged(z, t0, T, inst_lags), ridge_rel)
    ny = y.shape[-1]
    return np.stack([Th[:, j * ny:(j + 1) * ny] for j in range(r)])
