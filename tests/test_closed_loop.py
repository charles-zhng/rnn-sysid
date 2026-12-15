"""Closed loop of a task 2 network + arm + delay buffer (`rnn_sysid.closed_loop`), and the QR Lyapunov estimate with a
given initial frame on systems with known exponents.

Run on a compute node: python -m pytest tests/test_closed_loop.py
"""
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import pytest

from rnn_sysid import closed_loop as C, mn_arm, mn_codol, mn_env, stability as S

ROOT = Path(__file__).resolve().parents[1]
CK = ROOT / "checkpoints/motornet/2link_muscle_mn/codol_reach"
RUNS = {0: CK / "2link_muscle_mn__gru64__codol-ent4x__s100", 3: CK / "2link_muscle_mn__gru64__codol-d3-sl__s100"}


@pytest.fixture
def x64():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", prev)


def _cast(t, dtype):
    return jax.tree_util.tree_map(
        lambda a: jp.asarray(a, dtype) if jp.issubdtype(jp.asarray(a).dtype, jp.floating) else a, t)


def _load(d, dtype):
    if not RUNS[d].exists():
        pytest.skip(f"checkpoint missing: {RUNS[d]}")
    (norm, pol, _), nets, env, _ = mn_env.load_checkpoint(RUNS[d])
    return env, nets, (_cast(norm, dtype), _cast(pol, dtype))


# ---------------------------------------------------------------- known answers
def test_delayed_linear_recursion_exponents(x64):
    """x[k+1] = a x[k] + b x[k-3] as a 4-dim map (state + delay buffer): exponents = log |roots of
    z^4 - a z^3 - b|, recovered by the QR method from a random orthonormal frame."""
    a, b, d = 0.6, -0.35, 3
    A = np.zeros((d + 1, d + 1))
    A[0, 0], A[0, d] = a, b
    A[1:, :-1] = np.eye(d)
    roots = np.roots([1.0, -a] + [0.0] * (d - 1) + [-b])
    expected = np.sort(np.log(np.abs(roots)))[::-1]
    Q0 = jp.asarray(np.linalg.qr(np.random.default_rng(1).standard_normal((d + 1, d + 1)))[0])
    f = lambda x, u: jp.asarray(A) @ x
    logs, _ = S.qr_lyapunov_logs(f, jp.ones(d + 1), jp.zeros(4000), Q0=Q0)
    np.testing.assert_allclose(np.sort(np.asarray(logs).mean(0))[::-1], expected, atol=5e-3)
    # partial spectrum (2 of 4) from a 2-column frame
    logs2, _ = S.qr_lyapunov_logs(f, jp.ones(d + 1), jp.zeros(4000), n_exp=2, Q0=Q0[:, :2])
    np.testing.assert_allclose(np.sort(np.asarray(logs2).mean(0))[::-1], expected[:2], atol=5e-3)


def test_plant_cd_matches_autodiff_off_the_switch(x64):
    """Away from u = act (and from the joint limits) the central-difference JVP equals autodiff."""
    Pc, P, _ = C.plant_cd(mn_codol.CODOL_ARM._replace(dt=0.01, n_ministeps=5))
    x = jp.array([0.8, 1.2, 0.3, -0.5, 0.2, 0.1, 0.3, 0.05, 0.4, 0.2])
    u = jp.array([0.5, 0.02, 0.1, 0.4, 0.05, 0.6])            # every |u - act| >= 0.05, inside (0, 1)
    Jc = jax.jacfwd(lambda v: Pc(v[:10], v[10:]))(jp.concatenate([x, u]))
    Ja = jax.jacfwd(lambda v: P(v[:10], v[10:]))(jp.concatenate([x, u]))
    np.testing.assert_allclose(np.asarray(Jc), np.asarray(Ja), atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------------- on trained networks
@pytest.mark.parametrize("d", [0, 3])
def test_rollout_matches_env(d):
    """The closed-loop map reproduces the env rollout (delay wrapper + policy) used by training and recordings."""
    env, nets, params = _load(d, jp.float32)
    assert int(getattr(env, "delay", 0)) == d
    CL = C.ClosedLoop(env, nets, d)
    st = env.reset(jax.random.PRNGKey(3))
    x0 = jp.concatenate([st.data.qpos, st.data.qvel, st.data.act])
    ctx = (st.info["start_xy"], st.info["target_xy"])
    T = 60
    zs = np.asarray(jax.jit(lambda p: CL.rollout(p, CL.z0(x0, jp.float32), ctx, T))(params))
    apply, dist = nets.policy_network.apply, nets.parametric_action_distribution

    @jax.jit
    def env_step(s, h):
        logits, h2 = apply(params[0], params[1], {"state": s.obs["state"]}, h)
        return env.step(s, dist.mode(logits)), h2

    s, h = st, jp.zeros(CL.n)
    H, X = [], []
    for _ in range(T):
        s, h = env_step(s, h)
        H.append(np.asarray(h))
        X.append(np.asarray(jp.concatenate([s.data.qpos, s.data.qvel, s.data.act])))
    np.testing.assert_allclose(zs[1:, :CL.n], np.stack(H), atol=2e-5)
    np.testing.assert_allclose(zs[1:, CL.n:CL.n + 10], np.stack(X), atol=2e-5)
    # delay buffer: slot j at step k holds the mechanical state of step k - 1 - j
    for j in range(d):
        np.testing.assert_allclose(zs[d + 1:, CL.n + 10 + 4 * j:CL.n + 14 + 4 * j],
                                   zs[d - j:T + 1 - 1 - j, CL.n:CL.n + 4], atol=0)


@pytest.mark.parametrize("d", [0, 3])
def test_hold_fixed_point_and_jacobian(d, x64):
    """Newton reaches a closed-loop fixed point (residual ~ 0, also for the full map with the buffer); the closed-loop
    Jacobian has the buffer's shift structure and matches finite differences of the map at a generic state."""
    env, nets, params = _load(d, jp.float64)
    CL = C.ClosedLoop(env, nets, d)
    st = env.reset(jax.random.PRNGKey(5))
    x0 = jp.concatenate([st.data.qpos, st.data.qvel, st.data.act]).astype(jp.float64)
    ctx = (st.info["start_xy"].astype(jp.float64), st.info["target_xy"].astype(jp.float64))
    zs = CL.rollout(params, CL.z0(x0, jp.float64), ctx, 500)
    y, res = CL.fixed_point(params, zs[-1][:CL.n + 10], ctx)
    assert float(res) < 1e-10
    zstar = CL.full_state(y)
    one = jp.ones((), jp.float64)
    assert float(jp.max(jp.abs(CL.step(params, zstar, one, ctx) - zstar))) < 1e-10
    # the hold state the trajectory reaches is this equilibrium (the hand is in the target)
    assert float(jp.max(jp.abs(zs[-1][:CL.n + 10] - y))) < 1e-3
    hand = mn_arm.hand(CL.arm, y[CL.n:CL.n + 2], y[CL.n + 2:CL.n + 4])[0]
    assert float(jp.linalg.norm(hand - ctx[1])) < 0.01
    J = np.asarray(CL.jacobian(params, zstar, one, ctx))
    assert J.shape == (CL.n + 10 + 4 * d,) * 2
    n = CL.n
    if d:
        np.testing.assert_array_equal(J[n + 10:n + 14, n:n + 4], np.eye(4))
        for j in range(1, d):
            np.testing.assert_array_equal(J[n + 10 + 4 * j:n + 14 + 4 * j, n + 6 + 4 * j:n + 10 + 4 * j], np.eye(4))
        # h[k+1] depends on the arm only through the oldest slot
        assert np.abs(J[:n, n:n + 10]).max() == 0.0
        assert np.abs(J[:n, n + 10 + 4 * (d - 1):]).max() > 0
    # generic trajectory state (mid-reach, away from u = act): Jacobian vs central differences of the whole map
    z = zs[40]
    go = CL.go_of(40).astype(jp.float64)
    Jg = np.asarray(CL.jacobian(params, z, go, ctx))
    eps = 1e-6
    E = eps * np.eye(z.shape[0])
    fd = np.stack([(np.asarray(CL.step(params, z + e, go, ctx)) - np.asarray(CL.step(params, z - e, go, ctx)))
                   / (2 * eps) for e in E], 1)
    np.testing.assert_allclose(Jg, fd, atol=1e-5)
