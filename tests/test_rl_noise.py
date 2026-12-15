"""Noise options of the two-by-two design on task 2 (rnn_sysid.rl_noise): RL sampling with a fixed SD, and supervised
command noise following a schedule in training progress and trial phase."""

import json

import jax
import jax.numpy as jp
import numpy as np
import pytest

from rnn_sysid import mn_codol, rl_noise, train_supervised as ts


@pytest.fixture(scope="module")
def codol_built():
    env, test_env, networks, config, _ = ts.build(64, 0, 0.01, 0.1, 1.0, task="codol")
    return env, test_env, networks, config, ts.init_params(networks, env, 0)


def test_fixed_scale_distribution(codol_built):
    _, _, networks, _, (normalizer, policy, _) = codol_built
    nets = rl_noise.fixed_std_networks(networks, 0.1)
    params = jp.concatenate([jp.linspace(-2, 2, 6), jp.linspace(-5, 5, 6)])
    d_old = networks.parametric_action_distribution.create_dist(params)
    d_new = nets.parametric_action_distribution.create_dist(params)
    np.testing.assert_array_equal(np.asarray(d_new.loc), np.asarray(d_old.loc))
    np.testing.assert_allclose(np.asarray(d_new.scale), 0.1)
    # same mode, sampled spread equals the fixed scale
    np.testing.assert_array_equal(np.asarray(nets.parametric_action_distribution.mode(params)),
                                  np.asarray(networks.parametric_action_distribution.mode(params)))
    raw = jax.vmap(lambda k: nets.parametric_action_distribution.sample_no_postprocessing(params, k))(
        jax.random.split(jax.random.PRNGKey(0), 4000))
    assert np.allclose(np.asarray(raw).std(0), 0.1, rtol=0.06)
    # network unchanged: same init
    a = jax.tree_util.tree_leaves(nets.policy_network.init(jax.random.PRNGKey(3)))
    b = jax.tree_util.tree_leaves(networks.policy_network.init(jax.random.PRNGKey(3)))
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_schedule_interpolation(tmp_path):
    std = np.zeros((3, 2, 6), np.float32)
    std[:, 0] = np.array([0.6, 0.4, 0.2])[:, None]
    std[:, 1] = np.array([0.8, 0.5, 0.5])[:, None] + np.arange(6) * 0.01
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"progress": [0.0, 0.5, 1.0], "std": std.tolist()}))
    prog, tab = rl_noise.load_schedule(p)
    np.testing.assert_allclose(rl_noise.schedule_at(0.25, prog, tab)[0], 0.5, rtol=1e-6)
    np.testing.assert_allclose(rl_noise.schedule_at(0.75, prog, tab)[1], 0.5 + np.arange(6) * 0.01, rtol=1e-6)
    np.testing.assert_allclose(rl_noise.schedule_at(2.0, prog, tab)[0], 0.2, rtol=1e-6)
    sd = rl_noise.per_step_sd(rl_noise.schedule_at(0.0, prog, tab), 30, mn_codol.GO_STEP)
    assert sd.shape == (30, 6)
    np.testing.assert_allclose(sd[:mn_codol.GO_STEP], 0.6, rtol=1e-6)
    np.testing.assert_allclose(sd[mn_codol.GO_STEP:, 0], 0.8, rtol=1e-6)


def test_scheduled_noise_matches_constant_noise(codol_built):
    """A constant schedule gives the same loss as --command-noise with that SD (same noise draw)."""
    env, test_env, networks, _, (normalizer, policy, _) = codol_built
    key = jax.random.PRNGKey(5)
    kw = dict(T=100, batch=1, lr=1e-3, lr_final=1e-5, updates=10, clip=1.0, activity_cost=0.01,
              activity_derivative_cost=0.1)
    _, _, _, _, tt_const = ts.make_trainer(env, test_env, networks, command_noise=0.4, **kw)
    sched = (jp.array([0.0, 1.0]), jp.full((2, 2, 6), 0.4))
    init, update, _, _, tt_sched = ts.make_trainer(env, test_env, networks, noise_schedule=sched, **kw)
    sd = jp.full((100, 6), 0.4)
    l1, _ = jax.jit(tt_const)(policy, normalizer, key)
    l2, _ = jax.jit(tt_sched)(policy, normalizer, key, sd)
    np.testing.assert_allclose(float(l1), float(l2), rtol=1e-6)
    # update advances the counter and logs the SD of each phase; gradient finite
    sched2 = (jp.array([0.0, 1.0]), jp.stack([jp.stack([jp.full(6, 0.6), jp.full(6, 0.3)])] * 2))
    init, update, _, _, _ = ts.make_trainer(env, test_env, networks, noise_schedule=sched2, **kw)
    st = init(policy, normalizer, 0)
    st2, m = jax.jit(update)(st)
    assert int(st2["update"]) == 1 and float(m["skipped"]) == 0.0
    np.testing.assert_allclose([float(m["noise_sd_pre_go"]), float(m["noise_sd_after_go"])], [0.6, 0.3], rtol=1e-6)
