"""JAX port of MotorNet's arm (rnn_sysid.mn_arm) against the MotorNet torch source, plus gradient checks."""

import sys
import types
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import pytest

from rnn_sysid import mn_arm

MOTORNET = Path(__file__).resolve().parents[2] / "MotorNet"
HOME = np.deg2rad([60.0, 90.0])


@pytest.fixture(scope="module")
def mn():
    """MotorNet's RigidTendonArm26 with MujocoHillMuscle, 10 ms control step in 5 Euler ministeps."""
    torch = pytest.importorskip("torch")
    if not (MOTORNET / "motornet" / "effector.py").exists():
        pytest.skip("MotorNet source not found")
    if "gymnasium" not in sys.modules:          # effector.py only uses gymnasium for its seeding helper
        gym, utils, seeding = (types.ModuleType(n) for n in ("gymnasium", "gymnasium.utils", "gymnasium.utils.seeding"))
        seeding.np_random = lambda seed=None: (np.random.default_rng(seed), seed)
        gym.utils, utils.seeding = utils, seeding
        sys.modules.update({"gymnasium": gym, "gymnasium.utils": utils, "gymnasium.utils.seeding": seeding})
    pkg = types.ModuleType("motornet")
    pkg.__path__ = [str(MOTORNET / "motornet")]
    sys.modules["motornet"] = pkg               # skip motornet/__init__.py (imports the gym environment and plotting)
    from motornet.effector import RigidTendonArm26
    from motornet.muscle import MujocoHillMuscle
    eff = RigidTendonArm26(muscle=MujocoHillMuscle(), timestep=0.01, n_ministeps=5)
    return torch, eff


def _t(torch, x):
    return torch.tensor(np.asarray(x), dtype=torch.float32)


def _random_states(n, seed=0):
    r = np.random.default_rng(seed)
    q = np.stack([r.uniform(0.1, 2.2, n), r.uniform(0.1, 2.6, n)], 1)
    return q, r.normal(0, 2.0, (n, 2)), r.uniform(0, 1, (n, 6)), r.uniform(0, 1, (n, 6)), r.normal(0, 5.0, (n, 2))


def test_components_match_motornet(mn):
    torch, eff = mn
    p = mn_arm.Arm()
    q, qd, act, u, load = _random_states(200)
    joint = _t(torch, np.concatenate([q, qd], 1))
    geom = eff.get_geometry(joint)                                              # (n, 4, 6): length, velocity, moments
    length, velocity, moment = jax.vmap(lambda a, b: mn_arm.geometry(p, a, b))(jp.asarray(q), jp.asarray(qd))
    np.testing.assert_allclose(length, geom[:, 0].numpy(), atol=1e-6)
    np.testing.assert_allclose(velocity, geom[:, 1].numpy(), atol=1e-5)
    np.testing.assert_allclose(moment, geom[:, 2:].numpy(), atol=1e-6)

    muscle = eff.muscle._integrate(0.0, torch.zeros(len(q), 1, 6), _t(torch, act)[:, None, :], geom)
    force = jax.vmap(lambda a, l, v: mn_arm.muscle_force(p, a, l, v))(jp.asarray(act), length, velocity)
    np.testing.assert_allclose(force, muscle[:, 6].numpy(), rtol=1e-4, atol=1e-2)
    assert float(force.max()) > 100.0                                           # the comparison is not trivially zero

    rate = jax.vmap(lambda a, b: mn_arm.activation_rate(p, a, b))(jp.asarray(u), jp.asarray(act))
    np.testing.assert_allclose(rate, eff.muscle.activation_ode(_t(torch, u), _t(torch, act)[:, None, :])[:, 0].numpy(),
                               rtol=1e-4, atol=1e-3)

    torque = np.random.default_rng(1).normal(0, 10.0, (len(q), 2))
    acc = jax.vmap(lambda a, b, tq, f: mn_arm.joint_acceleration(p, a, b, tq + mn_arm.hand_jacobian(p, a).T @ f))(
        jp.asarray(q), jp.asarray(qd), jp.asarray(torque), jp.asarray(load))
    np.testing.assert_allclose(acc, eff.skeleton._ode(_t(torch, torque), joint, _t(torch, load)).numpy(), rtol=2e-3, atol=2e-2)

    pos, vel = jax.vmap(lambda a, b: mn_arm.hand(p, a, b))(jp.asarray(q), jp.asarray(qd))
    cart = eff.joint2cartesian(joint).numpy()
    np.testing.assert_allclose(np.concatenate([pos, vel], 1), cart, atol=1e-5)
    back = jax.vmap(lambda xy: mn_arm.inverse_kinematics(p, xy))(pos)
    np.testing.assert_allclose(np.angle(np.exp(1j * (np.asarray(back) - q))), 0.0, atol=2e-3)   # equal up to 2 pi


def _motornet_run(torch, eff, u, load):
    eff.reset(options={"batch_size": 1, "joint_state": _t(torch, np.concatenate([HOME, [0, 0]]))[None]})
    ref = []
    for k in range(len(u)):
        eff.step(_t(torch, u[k])[None], endpoint_load=_t(torch, load[k])[None])
        ref.append(np.concatenate([eff.states["joint"][0].numpy(), eff.states["muscle"][0, 0].numpy()]))
    return np.array(ref)


def _commands(n=200):
    r = np.random.default_rng(2)
    u = np.clip(0.15 + 0.1 * np.cumsum(r.normal(0, 0.15, (n, 6)), 0), 0, 1).astype(np.float32)
    load = np.zeros((n, 2), np.float32)
    load[50:60] = [4.0, -3.0]
    return u, load


def test_trajectory_matches_motornet_exactly_with_its_force_lag(mn):
    """The port's equations, stepped in MotorNet's order (muscle force from the new activation and the previous
    ministep's geometry), reproduce MotorNet's 2 s trajectory: the only difference of mn_arm.step is that lag."""
    torch, eff = mn
    p = mn_arm.Arm()
    u, load = _commands()
    ref = _motornet_run(torch, eff, u, load)
    dt = p.dt / p.n_ministeps
    lo, hi = jp.asarray(p.q_lo), jp.asarray(p.q_hi)

    def ministep(carry, uk, fk):
        q, qd, act, force = carry
        length, velocity, moment = mn_arm.geometry(p, q, qd)
        torque = -moment @ force + mn_arm.hand_jacobian(p, q).T @ fk
        qd2 = qd + dt * mn_arm.joint_acceleration(p, q, qd, torque)
        q2 = q + dt * qd
        qd2 = jp.where(((qd2 < 0) & (q2 <= lo)) | ((qd2 > 0) & (q2 >= hi)), 0.0, qd2)
        act2 = jp.clip(act + dt * mn_arm.activation_rate(p, uk, act), p.min_act, 1.0)
        return jp.clip(q2, lo, hi), qd2, act2, mn_arm.muscle_force(p, act2, length, velocity)

    def body(carry, x):
        for _ in range(p.n_ministeps):
            carry = ministep(carry, x[0], x[1])
        return carry, jp.concatenate(carry[:3])

    s0 = mn_arm.rest_state(p, HOME)
    force0 = mn_arm.muscle_force(p, s0.act, *mn_arm.geometry(p, s0.q, s0.qd)[:2])
    _, out = jax.jit(lambda: jax.lax.scan(body, (s0.q, s0.qd, s0.act, force0), (jp.asarray(u), jp.asarray(load))))()
    assert np.ptp(ref[:, :2], 0).min() > 0.2                                    # the arm moved (rad)
    np.testing.assert_allclose(np.asarray(out)[:, :2], ref[:, :2], atol=2e-3)   # joint angles (rad)
    np.testing.assert_allclose(np.asarray(out)[:, 4:], ref[:, 4:], atol=1e-4)   # activations


def test_trajectory_stays_close_to_motornet(mn):
    """mn_arm.step (no force lag) stays within 0.1 rad of MotorNet over 2 s of open-loop commands."""
    torch, eff = mn
    p = mn_arm.Arm()
    u, load = _commands()
    ref = _motornet_run(torch, eff, u, load)

    def body(s, x):
        s = mn_arm.step(p, s, x[0], x[1])
        return s, jp.concatenate([s.q, s.qd, s.act])

    _, out = jax.jit(lambda: jax.lax.scan(body, mn_arm.rest_state(p, HOME), (jp.asarray(u), jp.asarray(load))))()
    out = np.asarray(out)
    np.testing.assert_allclose(out[:, 4:], ref[:, 4:], atol=1e-4)               # activations: same equation, no lag
    np.testing.assert_allclose(out[:, :2], ref[:, :2], atol=0.1)                # joint angles (rad)


def test_linearized_arm_has_the_mujoco_copy_moment_arms():
    """linearize() at the home posture gives the tendon coefficients of MTA's arm26_motornet.xml."""
    p = mn_arm.Arm()
    lin = mn_arm.linearize(p, HOME)
    xml = np.array([[-0.03, 0.03, 0, 0, -0.03, 0.03], [0, 0, -0.026566, 0.018088, -0.033907, 0.019947]])
    for q in (HOME, np.deg2rad([20.0, 130.0])):
        _, _, moment = mn_arm.geometry(lin, jp.asarray(q), jp.zeros(2))
        np.testing.assert_allclose(moment, xml, atol=1e-6)
    a = mn_arm.geometry(lin, jp.asarray(HOME), jp.zeros(2))[0]
    b = mn_arm.geometry(p, jp.asarray(HOME), jp.zeros(2))[0]
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_gradient_is_finite_and_matches_finite_difference():
    """Reverse-mode gradient of a 3 s rollout (300 control steps) w.r.t. an open-loop command sequence."""
    p = mn_arm.Arm()
    target = mn_arm.hand(p, jp.asarray(HOME), jp.zeros(2))[0] + jp.array([0.07, 0.07])

    def loss(u):
        def body(s, uk):
            s = mn_arm.step(p, s, jax.nn.sigmoid(uk))
            return s, jp.sum((mn_arm.hand(p, s.q, s.qd)[0] - target) ** 2)
        return jp.mean(jax.lax.scan(body, mn_arm.rest_state(p, HOME), u)[1])

    u = 0.5 * jax.random.normal(jax.random.PRNGKey(0), (300, 6)) - 1.5
    value, grad = jax.jit(jax.value_and_grad(loss))(u)
    assert bool(jp.isfinite(value)) and bool(jp.all(jp.isfinite(grad)))
    norm = float(jp.linalg.norm(grad))
    assert norm > 0
    direction = grad / norm
    f = jax.jit(loss)
    eps = 0.05
    fd = (float(f(u + eps * direction)) - float(f(u - eps * direction))) / (2 * eps)
    assert fd == pytest.approx(norm, rel=0.1)


def test_joint_limit_stops_the_arm_with_a_finite_gradient():
    """An arm driven into its lower joint limits never passes them, has no velocity into the limit while at it,
    and the gradient through the run stays finite. Without passive muscle force both joints reach the limit; with
    it (MotorNet's default) the stretched elbow flexors stop the elbow just short of 0 rad and push it back."""
    lo = np.asarray(mn_arm.Arm().q_lo)

    def run(p, speed):
        s = mn_arm.ArmState(jp.array([0.05, 0.05]), -speed * jp.ones(2), jp.zeros(6))
        out = []
        for _ in range(5):
            s = mn_arm.step(p, s, jp.zeros(6))
            out.append(jp.concatenate([s.q, s.qd]))
        return jp.stack(out)                                         # (5 steps, q0 q1 qd0 qd1)

    for passive in (0.0, 1.0):
        p = mn_arm.Arm(passive=passive)
        out = np.asarray(run(p, 20.0))
        q, qd = out[:, :2], out[:, 2:]
        at_limit = np.isclose(q, lo, atol=1e-7)
        assert np.all(q >= lo)                                       # never below the limit
        assert np.all(qd[at_limit] >= 0.0)                           # no velocity into the limit while there
        assert at_limit[:, 0].any()                                  # the shoulder reaches its limit
        if passive == 0.0:
            assert at_limit[:, 1].any()                              # so does the elbow without passive force
        assert bool(jp.all(jp.isfinite(jax.jacrev(lambda v: run(p, v))(20.0))))
