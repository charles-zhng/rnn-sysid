"""Adapters around the supplied ../DSA package (dsa-metric 2.0.1, upstream mitchellostrow/DSA c437ce9).

Deviations from the package defaults, all documented in the experiment logs:
  * `device` is passed inside the model config (the top-level DSA/InputDSA `device` argument
    never reaches the fitted models; dsa.py:381-397).
  * Predictions are made by our own propagation of the fitted (A, B, C); SubspaceDMDc.predict
    returns Kalman-filtered (not one-step-ahead) outputs and treats skipped observations as 0.
  * Recorded-coordinate operators for SubspaceDMDc are (C A C^+, C B), exact only for rank == n.
  * Data are centered by the caller (the package does not center or fit an intercept).

Alignment: SubspaceDMDc fits x_{t+1} = A x_t + B u_t, y_t = C x_t. We pass y_t = dh[t] and
u_t = ds[t] for t = 0..T-1, so u_t drives x_{t+1} exactly as s[t] drives h[t+1].
"""

from __future__ import annotations

import numpy as np


def _trials(a):
    return [np.asarray(x, np.float64) for x in a]


def fit_subspace_dmdc(dh, ds, n_delays: int, rank: int | None, device: str = "cuda",
                      backend: str = "n4sid", lamb: float = 0.0):
    """dh [N, T+1, n], ds [N, T, m] -> dict(A, B, C, A_y, B_y, rank, info)."""
    from DSA.subspace_dmdc import SubspaceDMDc
    y = _trials(np.asarray(dh)[:, :-1])
    u = _trials(ds)
    model = SubspaceDMDc(y, u, n_delays=n_delays, rank=rank, lamb=lamb, device=device, backend=backend,
                         send_to_cpu=True)
    model.fit()
    A, B, C = (np.asarray(_np(model.A_v)), np.asarray(_np(model.B_v)), np.asarray(_np(model.C_v)))
    Cp = np.linalg.pinv(C)
    return {"A": A, "B": B, "C": C, "A_y": C @ A @ Cp, "B_y": C @ B, "rank": A.shape[0],
            "n_delays": n_delays, "sv": np.asarray(model.info.get("singular_values_O", []))}


def fit_dmd(dh, n_delays: int = 1, rank: int | None = None, device: str = "cuda"):
    """Autonomous (neural-only) DMD on centered neural deviations. With n_delays = 1 the
    recorded-coordinate operator is A_havok_dmd."""
    from DSA.dmd import DMD
    model = DMD(_trials(dh), n_delays=n_delays, rank=rank, device=device, send_to_cpu=True)
    model.fit()
    A_full = np.asarray(_np(model.A_havok_dmd))
    n = np.asarray(dh).shape[-1]
    return {"A_full": A_full, "A_y": A_full[:n, :n] if n_delays == 1 else None, "A_v": np.asarray(_np(model.A_v)),
            "n_delays": n_delays}


def dsa_distance(A1, A2, device: str = "cuda", iters: int = 1500, score_method: str = "angular"):
    """Similarity-transform distance between two autonomous operators (DSA)."""
    from DSA.simdist import SimilarityTransformDist
    sd = SimilarityTransformDist(iters=iters, score_method=score_method, device=device, lr=5e-3)
    return float(sd.fit_score(np.asarray(A1), np.asarray(A2)))


def inputdsa_distance(m1, m2, compare: str = "joint"):
    """InputDSA controllability distance between two fitted SubspaceDMDc models."""
    from DSA.simdist_controllability import ControllabilitySimilarityTransformDist
    sd = ControllabilitySimilarityTransformDist(score_method="euclidean", compare=compare)
    return float(sd.fit_score(m1["A"], m2["A"], m1["B"], m2["B"]))


def predict_latent(model, dh0, ds):
    """Open-loop propagation of the fitted state-space model in latent coordinates from an
    initial recorded deviation dh0 (mapped by C^+), driven by ds. Returns dh [N, T+1, n]."""
    A, B, C = model["A"], model["B"], model["C"]
    Cp = np.linalg.pinv(C)
    x = np.asarray(dh0) @ Cp.T
    out = [x @ C.T]
    for t in range(np.asarray(ds).shape[1]):
        x = x @ A.T + ds[:, t] @ B.T
        out.append(x @ C.T)
    return np.stack(out, 1)


def _np(x):
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
    except ImportError:
        pass
    return x
