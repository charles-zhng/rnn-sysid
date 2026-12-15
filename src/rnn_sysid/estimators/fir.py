"""Direct perturbation-response model (doc section 7): regress neural (or behavioral) deviations on
the history of injected probes, y_{t+1} = sum_{k=0}^{L} M_k p_{t-k}. It learns the original loop's
probe-to-response map without a controller-body decomposition, so it cannot be recombined with a
changed body (Exp 2) and has no response to inputs it was not trained on (force pulses)."""

from __future__ import annotations

import jax.numpy as jnp


def design(p, t0: int, t1: int, L: int):
    """p [N, T, m] -> Z [N, t1-t0, m*(L+1)] with block k = p_{t-k}."""
    return jnp.concatenate([p[:, t0 - k:t1 - k] for k in range(L + 1)], -1)


def fit(y, p, t0: int, t1: int, L: int, ridge: float = 1e-6):
    """y [N, T+1, d] (y[:, t+1] is the response after p[:, t]) -> M [d, m*(L+1)]."""
    Z = design(p, t0, t1, L).reshape(-1, p.shape[-1] * (L + 1))
    Y = y[:, t0 + 1:t1 + 1].reshape(-1, y.shape[-1])
    G = Z.T @ Z + ridge * jnp.eye(Z.shape[1])
    return jnp.linalg.solve(G, Z.T @ Y).T


def predict(M, p, t0: int, t1: int, L: int):
    Z = design(p, t0, t1, L)
    return Z @ M.T
