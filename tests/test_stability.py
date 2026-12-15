"""Lyapunov exponents and fixed points (`rnn_sysid.stability`) on systems with known answers. Float64.

Run on a compute node: python -m pytest tests/test_stability.py
"""
import jax
import numpy as np
import jax.numpy as jp
import pytest

from rnn_sysid import stability as S


@pytest.fixture(autouse=True)
def x64():
    """Float64 for these tests only; the previous setting is restored so other test files keep float32."""
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", prev)


def linear_map(eigs_real, complex_pairs, seed=0):
    """A = V D V^-1 with real eigenvalues `eigs_real` and complex pairs r e^{+-i w} (r, w); V random."""
    blocks = [np.array([[e]]) for e in eigs_real]
    blocks += [r * np.array([[np.cos(w), -np.sin(w)], [np.sin(w), np.cos(w)]]) for r, w in complex_pairs]
    n = sum(b.shape[0] for b in blocks)
    D = np.zeros((n, n))
    i = 0
    for b in blocks:
        k = b.shape[0]
        D[i:i + k, i:i + k] = b
        i += k
    V = np.random.default_rng(seed).standard_normal((n, n)) + 2 * np.eye(n)
    A = V @ D @ np.linalg.inv(V)
    expected = np.sort(np.concatenate([np.log(np.abs(eigs_real)),
                                       np.repeat(np.log([r for r, _ in complex_pairs]), 2)]))[::-1]
    return jp.asarray(A), expected


def test_linear_map_spectrum():
    A, expected = linear_map([1.2, 0.9, 0.5, -0.3, 0.05], [(0.97, 0.3), (0.7, 1.1)])
    f = lambda x, u: A @ x
    T = 4000
    le = np.asarray(S.qr_lyapunov(f, jp.ones(A.shape[0]), jp.zeros(T)))
    # finite-time error of the QR method is O(1/T) (initial alignment of Q)
    np.testing.assert_allclose(le, expected, atol=5e-3)


def test_linear_map_partial_spectrum_and_two_trajectory():
    A, expected = linear_map([1.05, 0.8, -0.6], [(0.9, 0.5)], seed=1)
    f = lambda x, u: A @ x
    T = 4000
    le2 = np.asarray(S.qr_lyapunov(f, jp.ones(A.shape[0]), jp.zeros(T), n_exp=2))
    np.testing.assert_allclose(le2, expected[:2], atol=5e-3)
    # orbit at 0 (an unstable linear orbit from elsewhere overflows); the separation still grows as 1.05^t
    g = np.asarray(S.two_trajectory_largest(f, jp.zeros(A.shape[0]), jp.zeros(T)))
    assert abs(g[200:].mean() - expected[0]) < 5e-3


def test_driven_scalar_map():
    """x[t+1] = a[t] x[t]: the exponent is the mean of log |a[t]| (a time-varying input)."""
    a = jp.asarray(np.random.default_rng(2).uniform(-1.5, 1.5, 3000))
    f = lambda x, u: u * x
    le = float(S.qr_lyapunov(f, jp.ones(1), a)[0])
    assert abs(le - float(np.mean(np.log(np.abs(np.asarray(a)))))) < 1e-10


def tanh_rnn(g, n=200, seed=0):
    W = np.random.default_rng(seed).standard_normal((n, n)) / np.sqrt(n)
    Wj = jp.asarray(g * W)
    return (lambda x, u: jp.tanh(Wj @ x + u)), g * W


@pytest.mark.parametrize("g", [0.5, 0.9])
def test_tanh_rnn_subcritical(g):
    """Gain < 1 and no input: the orbit decays to 0, where the Jacobian is gW; the largest exponent tends to
    log of the spectral radius of gW (about log g) and is negative."""
    f, gW = tanh_rnn(g)
    n = gW.shape[0]
    x0 = jp.asarray(0.5 * np.random.default_rng(1).standard_normal(n))
    T = 3000
    le = np.asarray(S.qr_lyapunov(f, x0, jp.zeros((T, n)), n_exp=4, burn=1000))
    expected = np.log(np.abs(np.linalg.eigvals(gW)).max())
    assert le[0] < 0
    assert abs(le[0] - expected) < 0.02, (le[0], expected)


@pytest.mark.parametrize("g", [2.0, 3.0])
def test_tanh_rnn_chaotic(g):
    """Gain > 1 (large random tanh network, no input): chaotic, largest exponent positive; QR and the
    two-trajectory method agree on the same orbit."""
    f, gW = tanh_rnn(g)
    n = gW.shape[0]
    x0 = jp.asarray(np.random.default_rng(1).standard_normal(n))
    T = 3000
    logs, xs = S.qr_lyapunov_logs(f, x0, jp.zeros((T, n)), n_exp=4)
    le1 = float(np.asarray(logs)[500:].mean(0).max())
    g2 = np.asarray(S.two_trajectory_largest(f, x0, jp.zeros((T, n)), eps=1e-8))
    assert le1 > 0.05, le1
    assert abs(g2[500:].mean() - le1) < 0.03, (g2[500:].mean(), le1)
    assert np.abs(np.asarray(xs)[-1]).mean() > 0.1          # the orbit did not collapse to 0


def test_fixed_points_linear_and_tanh():
    """Linear affine map: unique fixed point (I - A)^-1 b, found by Adam to q < 1e-6 and by Newton exactly.
    Tanh RNN of gain 0.5 with a constant input: the fixed point found equals the end of a long forward run."""
    A, _ = linear_map([0.9, 0.5, -0.3], [(0.8, 0.4)], seed=3)
    n = A.shape[0]
    b = jp.asarray(np.random.default_rng(4).standard_normal(n))
    F = lambda h, u: A @ h + u
    B = 6
    h0 = jp.asarray(np.random.default_rng(5).standard_normal((B, n)))
    u = jp.tile(b[None], (B, 1))
    group = jp.asarray([0, 0, 0, 1, 1, 1])
    h, q, iters = S.find_fixed_points(F, h0, u, group, 2, lr=1e-2, max_iters=50_000, tol_q=1e-10)
    exact = np.linalg.solve(np.eye(n) - np.asarray(A), np.asarray(b))
    assert np.all(np.asarray(q) < 1e-10)
    assert np.abs(np.asarray(h) - exact).max() < 1e-3
    assert np.all(np.asarray(iters) < 50_000)
    hn, qn = S.newton_refine(F, h0, u, n_iter=3)
    assert np.abs(np.asarray(hn) - exact).max() < 1e-10 and np.asarray(qn).max() < 1e-20

    f, gW = tanh_rnn(0.5, n=50)
    c = jp.asarray(0.3 * np.random.default_rng(6).standard_normal(50))
    x = jp.zeros(50)
    for _ in range(500):
        x = f(x, c)
    h0 = jp.asarray(np.random.default_rng(7).standard_normal((4, 50)))
    h, q, _ = S.find_fixed_points(f, h0, jp.tile(c[None], (4, 1)), jp.zeros(4, int), 1, lr=1e-3, tol_q=1e-12)
    assert np.asarray(q).max() < 1e-12
    assert np.abs(np.asarray(h) - np.asarray(x)[None]).max() < 1e-5


def test_group_stops_when_its_starts_converge():
    """A group whose starts are already at the fixed point does not move; the other group does."""
    F = lambda h, u: 0.5 * h + u
    u = jp.ones((4, 2))
    h0 = jp.asarray([[2.0, 2.0], [2.0, 2.0], [0.0, 0.0], [5.0, -1.0]])
    h, q, iters = S.find_fixed_points(F, h0, u, jp.asarray([0, 0, 1, 1]), 2, lr=1e-2, tol_q=1e-8)
    assert int(iters[0]) == 0 and np.all(np.asarray(h[:2]) == 2.0)
    assert int(iters[1]) > 0 and np.abs(np.asarray(h[2:]) - 2.0).max() < 1e-3
