"""Estimator validation on synthetic closed-loop LTI systems with known (A, B)."""
import jax
import numpy as np
import pytest

from rnn_sysid import linear as lin
from rnn_sysid.estimators import pbsid
from rnn_sysid.estimators import regression as reg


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


def _data(loop, N, T, tau_q, sigma_q=0.01, amp=1.0, seed=0):
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    z0 = np.zeros((N, 4))
    p = amp * np.array([0.01, 0.01, 0.05, 0.05]) * jax.random.normal(k1, (N, T, 4))
    q = lin.ar1_drive(k2, N, T, 1, tau_q, sigma_q)
    G = np.array([[0.0], [0.0], [1.0], [0.5]])
    out = lin.simulate(loop, z0, z0, p, q_drive=q, G=G)
    return p, out


def test_iv_unbiased_ols_biased_under_colored_drive():
    loop = _loop()
    p, out = _data(loop, 600, 150, tau_q=0.3)
    Y, X, Z = reg.stack_samples(out["h"], out["s"], p, 5, 149, lags=3)
    A_iv, B_iv = map(np.asarray, reg.split(reg.iv_2sls(X, Y, Z), 4))
    A_ols, B_ols = map(np.asarray, reg.split(reg.ols(X, Y), 4))
    e_iv = np.linalg.norm(A_iv - loop.A) / np.linalg.norm(loop.A)
    e_ols = np.linalg.norm(A_ols - loop.A) / np.linalg.norm(loop.A)
    assert e_iv < 0.05, e_iv
    assert e_ols > 3 * e_iv, (e_ols, e_iv)


def test_ols_and_iv_exact_without_noise():
    loop = _loop()
    p, out = _data(loop, 100, 80, tau_q=0.0, sigma_q=0.0)
    Y, X, Z = reg.stack_samples(out["h"], out["s"], p, 3, 79, lags=1)
    for th in (reg.ols(X, Y), reg.iv_2sls(X, Y, Z)):
        A, B = map(np.asarray, reg.split(th, 4))
        np.testing.assert_allclose(A, loop.A, atol=1e-6)
        np.testing.assert_allclose(B, loop.B, atol=1e-6)


def test_nominal_rank_deficiency():
    loop = _loop()
    z0 = lin.reach_starts()
    out = lin.simulate(loop, z0, z0, np.zeros((8, 100, 4)))
    _, X, _ = reg.stack_samples(out["h"], out["s"], None, 0, 99, 0)
    sv = np.asarray(reg.regressor_singular_values(X))
    assert (sv > 1e-9).sum() == 4


def test_pbsid_recovers_white_noise_system():
    loop = _loop()
    p, out = _data(loop, 400, 120, tau_q=0.0, sigma_q=0.002)
    h = np.asarray(out["h"][:, :-1]); s = np.asarray(out["s"])
    m = pbsid.pbsid_opt(h, s, p=8, order=4)
    A_y, B_y = pbsid.to_recorded(m)
    assert np.linalg.norm(A_y - loop.A) / np.linalg.norm(loop.A) < 0.1
    assert np.linalg.norm(B_y - loop.B) / np.linalg.norm(loop.B) < 0.1


def test_resdyn_recovers_autonomous_dynamics_with_observation_noise():
    """Residual dynamics port: latent LTI x_{t+1} = A x_t + eps observed with white noise; the
    2SLS estimate is close to A while plain OLS is attenuated (errors-in-variables)."""
    from rnn_sysid.estimators import resdyn
    rng = np.random.default_rng(0)
    th = 0.3
    A = 0.9 * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    K, T = 600, 40
    x = np.zeros((K, T, 2)); x[:, 0] = rng.normal(size=(K, 2))
    for t in range(T - 1):
        x[:, t + 1] = x[:, t] @ A.T + 0.3 * rng.normal(size=(K, 2))
    y = x + 0.5 * rng.normal(size=x.shape)
    out = resdyn.fit(y, np.zeros(K, int), np.ones(K, bool), fixed={"r": 2, "d": 2, "l": 2, "alpha": 1e4})
    A_hat = out["A"].mean(0)
    assert np.linalg.norm(A_hat - A) / np.linalg.norm(A) < 0.1
    X = y[:, :-1].reshape(-1, 2); Y = y[:, 1:].reshape(-1, 2)
    A_ols = np.linalg.lstsq(X, Y, rcond=None)[0].T
    assert np.abs(np.linalg.eigvals(A_ols)).max() < np.abs(np.linalg.eigvals(A_hat)).max()
