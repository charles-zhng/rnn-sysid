"""P, Q, Qf of rnn_sysid.linear match the MTA point-mass-mn MJX step (5 substeps of 2 ms)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mujoco_playground._src import mjx_env

from rnn_sysid import linear


@pytest.fixture(autouse=True)
def x64():
    """Float64 for these tests only; the previous setting is restored so other test files keep float32."""
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", prev)


def test_plant_matrices_match_mjx():
    from motor_task_alignment import env as env_module
    env = env_module.ReachingEnv(body_model="point-mass-mn", task="test_center_out",
                                 config_overrides={"impl": "jax"})
    assert env.n_substeps == linear.N_SUB and abs(env.sim_dt - linear.SIM_DT) < 1e-12
    model = env.mjx_model
    body = int(env._mj_model.geom_bodyid[env._finger_geom_id])
    P, Q, Qf = linear.plant_matrices()
    rng = np.random.default_rng(0)
    data0 = env.reset(jax.random.PRNGKey(0)).data
    for _ in range(5):
        x = rng.uniform(-0.1, 0.1, 2); v = rng.uniform(-0.3, 0.3, 2)
        u = rng.uniform(-0.8, 0.8, 2); f = rng.uniform(-5, 5, 2)
        d = data0.replace(qpos=data0.qpos.at[:2].set(x), qvel=data0.qvel.at[:2].set(v))
        d = d.replace(xfrc_applied=d.xfrc_applied.at[body, :2].set(f))
        d1 = mjx_env.step(model, d, jnp.asarray(u, d.ctrl.dtype), env.n_substeps)
        z1 = np.concatenate([np.asarray(d1.qpos[:2]), np.asarray(d1.qvel[:2])])
        pred = P @ np.concatenate([x, v]) + Q @ u + Qf @ f
        np.testing.assert_allclose(z1, pred, atol=2e-6, rtol=1e-4)


def test_observer_identities():
    P, Q, Qf = linear.plant_matrices()
    K = linear.default_K(P, Q)
    for tau in (0.02, 0.15):
        L = linear.observer_gain(P, np.eye(4), tau)
        loop = linear.LinearLoop(P, Q, Qf, K, L)
        np.testing.assert_allclose(loop.A + loop.B @ loop.C, P - Q @ K, atol=1e-12)
        assert np.abs(np.linalg.eigvals(P - Q @ K)).max() < 1
        assert np.abs(np.linalg.eigvals(P - L)).max() < 1
