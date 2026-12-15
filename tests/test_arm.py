"""Arm adapter checks on the JAX MotorNet arm (mn_arm / mn_env) against MTA's rollout code.
Uses the exp_36 RL pilot network (GRU-64, base, s0, 3.1e8 steps; tag `_smoke300M`): partially trained, enough
to exercise the plumbing. Runs on CPU (JAX_PLATFORMS=cpu) or GPU."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rnn_sysid import arm, armexp


CKPT = arm.CKPT / "2link_muscle_mn__gru64__base__s0_smoke300M"


@pytest.fixture(scope="module")
def system():
    ctrl = arm.GRUController.load(CKPT)
    return armexp.ArmSystem(ctrl=ctrl, env=ctrl.env)


def test_with_mechanics_scales_body_and_leaves_nominal(system):
    env = system.env
    nominal = env.arm
    alt = system.with_body(damping=0.2, inertia_scale=1.5).env
    assert env.arm == nominal and alt is not env
    assert alt.arm.damping == 0.2
    for k in ("m1", "m2", "i1", "i2"):
        assert getattr(alt.arm, k) == pytest.approx(1.5 * getattr(nominal, k))
    assert alt.arm._replace(damping=0.0, m1=nominal.m1, m2=nominal.m2, i1=nominal.i1, i2=nominal.i2) == nominal


def test_plant_step_matches_env_step_with_hand_force(system):
    env = system.env
    st = env.reset(jax.random.PRNGKey(0))
    u, f = jnp.linspace(0.1, 0.6, 6), jnp.array([2.0, -1.0])
    st2 = env.step(st.replace(data=st.data.replace(hand_force=f)), u)
    x2 = arm.plant_step_fn(env)(arm.arm_state(st.data), u, f, st.data)
    np.testing.assert_allclose(np.asarray(x2), np.asarray(arm.arm_state(st2.data)), atol=1e-6)
    x0 = arm.plant_step_fn(env)(arm.arm_state(st.data), u, jnp.zeros(2), st.data)
    assert np.abs(np.asarray(x2 - x0)[2:4]).max() > 1e-4       # the force moves the arm
    s = arm.sensory_fn(env)(arm.arm_state(st2.data), st2.info["start_xy"], st2.data)
    np.testing.assert_allclose(np.asarray(s), np.asarray(st2.obs["state"][arm.SENS]), atol=1e-6)


def test_readout_matches_policy_apply(system):
    ctrl = system.ctrl
    obs = system.env.reset(jax.random.PRNGKey(0)).obs["state"]
    h = 0.1 * jax.random.normal(jax.random.PRNGKey(1), (ctrl.n,))
    h2, u_ref = ctrl.FH(h, obs)
    np.testing.assert_allclose(np.asarray(ctrl.H(h2)), np.asarray(u_ref), atol=1e-6)


def test_rollout_matches_mta(system):
    """Our closed-loop rollout (no probes) reproduces MTA generate_rollout_jit (mode actions)."""
    from motor_task_alignment import rollout as mta_rollout
    ctrl, env = system.ctrl, system.env
    T = int(env._config.episode_length)
    mta = mta_rollout.generate_rollout_jit(ctrl.networks, env, ctrl.config)
    extra = {"angle_index": jnp.array(3, jnp.int32)}
    ang = env._task.angles_rad[3]
    st0 = env.reset(jax.random.PRNGKey(5))
    extra["final_target_xy"] = st0.info["start_xy"] + env._task.center_out_distance * jnp.stack(
        [jnp.cos(ang), jnp.sin(ang)] + [jnp.zeros(())] * (len(env._target_axes) - 2))
    states, acts = mta(ctrl.params, 5, extra)
    ours = jax.jit(arm.make_rollout(ctrl, env, T))(jax.random.split(jax.random.PRNGKey(5))[0],
                                                  arm.default_spec(ctrl, env, T, angle_index=jnp.array(3, jnp.int32)))
    np.testing.assert_allclose(np.asarray(ours["h"][:-1]), np.asarray(acts.hidden), atol=1e-4)
    np.testing.assert_allclose(np.asarray(ours["u"]), np.asarray(acts.action), atol=1e-4)


def test_controller_jacobians_match_finite_differences(system):
    ctrl = system.ctrl
    obs = system.env.reset(jax.random.PRNGKey(0)).obs["state"]
    h = 0.2 * jax.random.normal(jax.random.PRNGKey(2), (ctrl.n,))
    A, B = arm.controller_jacobians(ctrl, h, obs)
    eps = 1e-3
    dh = jnp.zeros(ctrl.n).at[7].set(eps)
    fd = (ctrl.F(h + dh, obs) - ctrl.F(h - dh, obs)) / (2 * eps)
    np.testing.assert_allclose(np.asarray(A[:, 7]), np.asarray(fd), atol=2e-3)
    ds = jnp.zeros(obs.shape).at[2].set(eps)
    fd = (ctrl.F(h, obs + ds) - ctrl.F(h, obs - ds)) / (2 * eps)
    np.testing.assert_allclose(np.asarray(B[:, 2]), np.asarray(fd), atol=2e-3)


def test_equilibrium_invariant_under_mechanics(system):
    T = 400
    out = jax.jit(arm.make_rollout(system.ctrl, system.env, T))(jax.random.PRNGKey(0), system.spec(T))
    y0 = np.concatenate([out["h"][-1], out["x"][-1]])
    y_eq, r, J = armexp.solve_equilibrium(system, y0)
    assert r < 1e-5
    assert np.abs(np.linalg.eigvals(J)).max() < 1
    for kw in ({"damping": 0.2}, {"inertia_scale": 1.5}):
        y2, r2, _ = armexp.solve_equilibrium(system.with_body(**kw), y_eq)
        assert r2 < 1e-5
        np.testing.assert_allclose(y2, y_eq, atol=1e-4)


def test_small_sensory_impulse_matches_jacobian(system):
    """Regression: batched (vmapped) float32 matmuls ran at reduced TF32 precision by default on the
    GPUs, so a small sensory impulse in a batched rollout disagreed with B = dF/ds by 10-30 % (and
    the derived kernels by up to 100 %). Open loop (sensory replay), impulse 1e-4 per channel at t0."""
    T, t0, eps = 120, 100, 1e-4
    base = armexp.run_batches(system, T, armexp.broadcast_spec(system, T, 1), jax.random.split(jax.random.PRNGKey(0), 1))
    p = np.zeros((7, T, 6), np.float32)
    for j in range(6):
        p[1 + j, t0, j] = eps
    spec = armexp.broadcast_spec(system, T, 7, p=jnp.asarray(p), use_replay_s=jnp.ones(7, bool),
                                 replay_obs=jnp.broadcast_to(jnp.asarray(base["obs"][0]), (7, T, base["obs"].shape[-1])))
    o = armexp.run_batches(system, T, spec, jax.random.split(jax.random.PRNGKey(0), 7))
    emp = np.stack([(o["h"][1 + j, t0 + 1] - o["h"][0, t0 + 1]) / eps for j in range(6)], -1)
    _, B = arm.controller_jacobians(system.ctrl, jnp.asarray(o["h"][0, t0]), jnp.asarray(o["obs"][0, t0]))
    B = np.asarray(B)
    assert np.linalg.norm(emp - B) / np.linalg.norm(B) < 1e-2
