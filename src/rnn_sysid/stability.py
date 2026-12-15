"""Stability of discrete-time maps x[t+1] = f(x[t], u[t]): Lyapunov exponents by the QR method, a two-trajectory
check of the largest exponent, and a fixed-point finder in the style of the Fixed Point Finder package (Adam on
q(h) = 0.5 |h - F(h, u)|^2 with the input u clamped).

All exponents are per step of the map (natural log). Divide by the step length to get per second.
"""
from __future__ import annotations

import jax
import jax.numpy as jp
import optax

TINY = 1e-30          # floor inside log |R_ii|: a direction the map collapses exactly (a clipped variable) gives -69


def qr_lyapunov_logs(f, x0, inputs, n_exp=None, Q0=None):
    """Per-step log |R_ii| of the QR method along the orbit of x[t+1] = f(x[t], inputs[t]) from x0.

    Q[0] = first n_exp columns of the identity; at each step J[t] Q[t] = Q[t+1] R[t] (J[t] = df/dx at x[t]).
    The Lyapunov spectrum over steps [a, b) is logs[a:b].mean(0) (ordered as the QR method orders it, roughly
    descending). Returns (logs [T, n_exp], orbit [T + 1, n]). `inputs` is any pytree with a leading time axis.
    Q0 [n, n_exp] (orthonormal columns) replaces the identity columns as the initial frame."""
    n = x0.shape[0]
    k = n if n_exp is None else n_exp
    jac = jax.jacfwd(f)

    def step(carry, u):
        x, Q = carry
        Q, R = jp.linalg.qr(jac(x, u) @ Q)
        d = jp.diagonal(R)
        # sign convention: keep diag(R) positive so Q is continuous (does not change |R_ii|)
        s = jp.where(d < 0, -1.0, 1.0).astype(Q.dtype)
        x2 = f(x, u)
        return (x2, Q * s[None, :]), (jp.log(jp.maximum(jp.abs(d), TINY)), x2)

    Q0 = jp.eye(n, k, dtype=x0.dtype) if Q0 is None else Q0
    (_, _), (logs, xs) = jax.lax.scan(step, (x0, Q0), inputs)
    return logs, jp.concatenate([x0[None], xs], 0)


def qr_lyapunov(f, x0, inputs, n_exp=None, burn=0):
    """Lyapunov spectrum (per step, sorted descending) of x[t+1] = f(x[t], inputs[t]) from x0, steps burn..T."""
    logs, _ = qr_lyapunov_logs(f, x0, inputs, n_exp)
    return jp.sort(logs[burn:].mean(0))[::-1]


def two_trajectory_largest(f, x0, inputs, eps=1e-7, key=None):
    """Largest Lyapunov exponent (per step) by following a second orbit at distance eps and renormalizing the
    separation to eps after every step (Benettin et al. 1980). Uses the nonlinear map only, no Jacobian."""
    key = jax.random.PRNGKey(0) if key is None else key
    d0 = jax.random.normal(key, x0.shape, x0.dtype)
    d0 = eps * d0 / jp.linalg.norm(d0)

    def step(carry, u):
        x, y = carry
        x2, y2 = f(x, u), f(y, u)
        d = jp.linalg.norm(y2 - x2)
        return (x2, x2 + (y2 - x2) * (eps / d)), jp.log(d / eps)

    _, g = jax.lax.scan(step, (x0, x0 + d0), inputs)
    return g


def find_fixed_points(F, h0, u, group, n_groups, lr=1e-3, max_iters=80_000, tol_q=1e-6):
    """Fixed points h = F(h, u) from starts h0 [B, n] with clamped inputs u [B, ...], by Adam on
    q(h) = 0.5 |h - F(h, u)|^2 (one q per start; the summed loss gives each start its own gradient, and Adam's
    update is elementwise, so the starts do not interact).

    As the Fixed Point Finder package runs one batch of starts until every start has q < tol_q, the starts are
    grouped (`group` [B] int in [0, n_groups): the starts of one call of the package, here one time point of one
    trial) and a group stops moving once all its starts have q < tol_q, or at max_iters.
    Returns (h [B, n], q [B], iterations used per group [n_groups])."""
    qfun = jax.vmap(lambda h, x: 0.5 * jp.sum((h - F(h, x)) ** 2))
    opt = optax.adam(lr)

    def loss(h):
        q = qfun(h, u)
        return q.sum(), q

    def cond(c):
        it, _, _, done, _ = c
        return (it < max_iters) & ~jp.all(done)

    def body(c):
        it, h, st, done, iters = c
        (_, q), g = jax.value_and_grad(loss, has_aux=True)(h)
        gdone = jax.ops.segment_min((q < tol_q).astype(jp.int32), group, n_groups) > 0
        done = done | gdone
        upd, st = opt.update(g, st, h)
        move = ~done[group]
        h = h + jp.where(move[:, None], upd, 0.0)
        iters = jp.where(done, iters, it + 1)
        return it + 1, h, st, done, iters

    init = (jp.array(0), h0, opt.init(h0), jp.zeros(n_groups, bool), jp.zeros(n_groups, jp.int32))
    _, h, _, _, iters = jax.lax.while_loop(cond, body, init)
    return h, qfun(h, u), iters


def newton_refine(F, h, u, n_iter=20):
    """Newton's method on h - F(h, u) = 0 from h [B, n] (batched): h <- h - (I - J)^-1 (h - F(h, u)).
    Returns (h, q) with q = 0.5 |h - F(h, u)|^2."""
    n = h.shape[-1]
    jac = jax.vmap(jax.jacfwd(F), in_axes=(0, 0))
    Fv = jax.vmap(F)

    def body(h, _):
        r = h - Fv(h, u)
        step = jp.linalg.solve(jp.eye(n, dtype=h.dtype)[None] - jac(h, u), r[..., None])[..., 0]
        h2 = h - step
        return jp.where(jp.all(jp.isfinite(h2), -1, keepdims=True), h2, h), None

    h, _ = jax.lax.scan(body, h, None, length=n_iter)
    return h, 0.5 * jp.sum((h - Fv(h, u)) ** 2, -1)
