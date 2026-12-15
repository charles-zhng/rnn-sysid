"""Estimators for partial, noisy recordings (realistic.py) on the closed-loop linear point mass."""
import jax
import numpy as np
import pytest

from rnn_sysid import linear as lin
from rnn_sysid import realistic as rl


@pytest.fixture(autouse=True)
def x64():
    """Float64 for these tests only; the previous setting is restored so other test files keep float32."""
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", prev)


def _loop(tau=0.05):
    P, Q, Qf = lin.plant_matrices()
    K = lin.default_K(P, Q)
    return lin.LinearLoop(P, Q, Qf, K, lin.observer_gain(P, np.eye(4), tau))


def _data(loop, N, T, tau_q, sigma_q, seed, cursor_only=False):
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    z0 = np.zeros((N, 4))
    scale = np.array([0.0, 0.0, 0.05, 0.05]) if cursor_only else np.array([0.01, 0.01, 0.05, 0.05])
    p = scale * jax.random.normal(k1, (N, T, 4))
    q = lin.ar1_drive(k2, N, T, 1, tau_q, sigma_q)
    G = np.array([[0.0], [0.0], [1.0], [0.5]])
    out = lin.simulate(loop, z0, z0, p, q_drive=q, G=G)
    return np.asarray(p), {k: np.asarray(v) for k, v in out.items()}


def test_arx_to_ss_matches_recursion():
    rng = np.random.default_rng(0)
    ny, m, d = 3, 2, 3
    Th = 0.2 * rng.normal(size=(ny, d * ny + d * m))
    A, B, C = rl.arx_to_ss(Th, ny, m, d)
    s = rng.normal(size=(1, 40, m))
    y = np.zeros((1, 41, ny))
    for t in range(40):
        ys = [y[:, t - j] if t - j >= 0 else np.zeros((1, ny)) for j in range(d)]
        ss = [s[:, t - j] if t - j >= 0 else np.zeros((1, m)) for j in range(d)]
        y[:, t + 1] = np.concatenate(ys + ss, -1) @ Th.T
    np.testing.assert_allclose(rl.convolve(rl.ss_irf(A, B, C, 40), s), y, atol=1e-10)


def test_fir_iv_recovers_partial_noisy_response_under_drive():
    loop = _loop()
    p, out = _data(loop, 600, 150, tau_q=0.3, sigma_q=0.01, seed=1)
    idx = np.array([1, 3])
    std = out["h"].reshape(-1, 4).std(0)
    y = rl.observe(out["h"], idx, 1.0, std, 0)
    G0 = np.eye(4)[idx] @ np.stack([np.linalg.matrix_power(loop.A, k) @ loop.B for k in range(30)])
    L = rl.instrument_lags(4, 4, 40)
    A, B, C = rl.fir_fit(y, out["s"], 10, 40, "iv", p, L, 1e-8)
    e_iv = rl.irf_rel_err(rl.ss_irf(A, B, C, 30), G0)
    A, B, C = rl.fir_fit(y, out["s"], 10, 40, "ols")
    e_ols = rl.irf_rel_err(rl.ss_irf(A, B, C, 30), G0)
    assert e_iv < 0.15, e_iv          # variance-limited at noise ratio 1 (0.09 at 4x the trials)
    assert e_ols > 2 * e_iv, (e_ols, e_iv)


def test_probe_response_score_prefers_truth_under_drive():
    loop = _loop()
    p, out = _data(loop, 300, 150, tau_q=0.3, sigma_q=0.01, seed=2)
    G0 = np.stack([np.linalg.matrix_power(loop.A, k) @ loop.B for k in range(150)])
    Q = rl.probe_basis(p, 10, 149, range(20))
    true = rl.probe_response_score(G0, out["h"], out["s"], Q, 10, 149)
    A, B, C = rl.arx_fit(out["h"], out["s"], 10, 1, "ols")
    biased = rl.probe_response_score(rl.ss_irf(A, B, C, 150), out["h"], out["s"], Q, 10, 149)
    assert true < 1e-6 or true < 0.5 * biased, (true, biased)


def test_lagged_zero_pads_before_trial_start():
    x = np.arange(10.0).reshape(1, 10, 1)
    z = rl.lagged(x, 2, 5, [0, 3])
    np.testing.assert_allclose(z[0, :, 1], [0, 0, 1])
    np.testing.assert_allclose(z[0, :, 0], [2, 3, 4])
