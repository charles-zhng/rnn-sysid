"""Hyperparameter search for InputDSA's estimator (SubspaceDMDc): n_delays (= past = future horizon),
rank, ridge penalty and backend, chosen on separate validation trials under three selection rules:

  * "onestep": held-out one-step prediction error (the estimator's natural criterion; the rule used
    in the first pass). Under persistent hidden drive it rewards the biased solution.
  * "probe":   held-out one-step residual projected onto the injected probe history, i.e. the part
    of the error the probes can explain. Data-only and unbiased under drive independent of the
    probes (it is the instrumental-variable moment condition), so it is the fair selection rule.
  * "oracle":  ground-truth sensory-to-neural impulse-response error (C A^k B vs A0^k B0). Uses the
    truth, so it is only an upper bound on what tuning can achieve, never a usable rule.

Data are standardized by one global scale per signal before fitting (ridge lamb = lamb_rel x number
of samples, so the penalty is relative); the fitted model is mapped back to recorded units.
"""

from __future__ import annotations

import itertools
import time

import numpy as np

from rnn_sysid.estimators import dsa_adapter

RULES = ("onestep", "probe", "oracle")


def fit(dh, ds, n_delays, rank, lamb_rel=0.0, backend="n4sid", device="cuda"):
    """dh [N, T+1, n], ds [N, T, m] (centered) -> model dict in recorded units (see dsa_adapter)."""
    dh, ds = np.asarray(dh, np.float64), np.asarray(ds, np.float64)
    sy, su = dh.std(), ds.std()
    n_samp = ds.shape[0] * ds.shape[1]
    m = dsa_adapter.fit_subspace_dmdc(dh / sy, ds / su, n_delays, rank, device, backend, lamb_rel * n_samp)
    A, B, C = m["A"], m["B"] / su, m["C"] * sy
    Cp = np.linalg.pinv(C)
    return {"A": A, "B": B, "C": C, "A_y": C @ A @ Cp, "B_y": C @ B, "rank": A.shape[0], "n_delays": n_delays,
            "lamb_rel": lamb_rel, "backend": backend}


def latent_irf(m, L=30):
    """Sensory-to-neural impulse response of a latent model, C A^k B [L, n, m] (coordinate free)."""
    out, M = [], m["B"]
    for _ in range(L):
        out.append(m["C"] @ M)
        M = m["A"] @ M
    return np.stack(out)


def irf_err_latent(m, A0, B0, L=30):
    num = den = 0.0
    M0 = np.asarray(B0)
    for k, G in enumerate(latent_irf(m, L)):
        num += np.sum((G - M0) ** 2); den += np.sum(M0 ** 2)
        M0 = A0 @ M0
    return float(np.sqrt(num / den))


def _one_step_resid(m, dh, ds, t0, t1):
    Y = dh[:, t0 + 1:t1 + 1]
    return Y - (dh[:, t0:t1] @ m["A_y"].T + ds[:, t0:t1] @ m["B_y"].T), Y


def probe_basis(p, t0, t1, lags):
    """Orthonormal basis (rows = samples) of the probe history [p_t ... p_{t-lags}] over [t0, t1)."""
    Z = np.concatenate([p[:, t0 - k:t1 - k] for k in range(lags + 1)], -1)
    Q, _ = np.linalg.qr(Z.reshape(-1, Z.shape[-1]).astype(np.float64))
    return Q


def scores(m, dh, ds, Qz, t0, t1, truth=None):
    """Validation scores of one fitted model (dh, ds: validation trials, centered)."""
    r, Y = _one_step_resid(m, dh, ds, t0, t1)
    r2, Y2 = r.reshape(-1, r.shape[-1]), Y.reshape(-1, Y.shape[-1])
    proj = lambda X: Qz @ (Qz.T @ X)
    out = {"onestep": float(np.sum(r2 ** 2) / np.sum(Y2 ** 2)),
           "probe": float(np.sum(proj(r2) ** 2) / np.sum(proj(Y2) ** 2))}
    if truth is not None:
        out["oracle"] = irf_err_latent(m, *truth)
    return out


def search(dh_tr, ds_tr, dh_va, ds_va, p_va, t0, t1, lags, nds, ranks, truth=None,
           lambs=(1e-6, 1e-4, 1e-2), backends=("n4sid", "custom"), top=3, log=print):
    """Two-stage grid. Stage 1: n_delays x rank (lamb 0, n4sid). Stage 2: ridge x backend around the
    `top` stage-1 configurations of each rule. Fits use trials [t0:] of the fit set; validation
    scores use window [t0, t1). Returns (table, chosen) with chosen[rule] = config dict."""
    Qz = probe_basis(p_va, t0, t1, lags)
    table = []

    def run(nd, rk, lamb, be):
        t = time.time()
        try:
            m = fit(dh_tr, ds_tr, nd, rk, lamb, be)
            sc = scores(m, dh_va, ds_va, Qz, t0, t1, truth)
        except Exception as e:  # noqa: BLE001  (invalid configurations are recorded and skipped)
            sc = {"error": repr(e)[:200]}
        row = {"n_delays": nd, "rank": rk, "lamb_rel": lamb, "backend": be, "fit_s": time.time() - t, **sc}
        table.append(row)
        log(f"  dsa grid {row}")

    for nd, rk in itertools.product(nds, ranks):
        if rk <= nd * dh_tr.shape[-1]:
            run(nd, rk, 0.0, "n4sid")
    ok = [r for r in table if "error" not in r]
    seeds = set()
    for rule in RULES:
        if ok and rule in ok[0]:
            seeds |= {(r["n_delays"], r["rank"]) for r in sorted(ok, key=lambda r: r[rule])[:top]}
    for (nd, rk), lamb, be in itertools.product(sorted(seeds), (0.0,) + tuple(lambs), backends):
        if not any(r["n_delays"] == nd and r["rank"] == rk and r["lamb_rel"] == lamb and r["backend"] == be for r in table):
            run(nd, rk, lamb, be)
    ok = [r for r in table if "error" not in r]
    chosen = {rule: {k: min(ok, key=lambda r: r[rule])[k] for k in ("n_delays", "rank", "lamb_rel", "backend")}
              for rule in RULES if ok and rule in ok[0]}
    return table, chosen
