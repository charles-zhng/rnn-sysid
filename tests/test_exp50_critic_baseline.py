"""exp_50 cell A (`train_pg.py --critic-baseline`, regime codol-fs0.2-pgcritic): the no-critic learner's trainer with
the learned critic's value as the baseline, trained on Monte Carlo returns-to-go (no bootstrapping)."""

import jax
import jax.numpy as jp
import numpy as np
import pytest

from rnn_sysid import rl_noise, train_pg as tp, train_supervised as ts


def test_critic_terms_not_bootstrapped():
    """A0_t = G_t - V_t: the advantage at t depends on the value at t only (no later value enters), and the value
    loss pulls V_t toward the sampled return-to-go G_t (target = returns_to_go of the scaled rewards)."""
    rng = np.random.default_rng(0)
    B, T = 3, 6
    r = jp.asarray(rng.normal(size=(B, T)).astype(np.float32))
    valid = jp.asarray(np.array([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1], [1, 1, 0, 0, 0, 0]], np.float32))
    G = tp.returns_to_go(r * valid, 0.99)
    V = jp.asarray(rng.normal(size=(B, T)).astype(np.float32))
    J = np.asarray(jax.jacobian(lambda v: tp.critic_terms(G, v, valid, 0.5)[0])(V))  # stop_gradient -> 0
    assert np.all(J == 0)
    # without the stop-gradient the advantage is G - V elementwise: dA_t/dV_k = -1 iff k == t (and t valid)
    A0 = np.asarray(tp.critic_terms(G, V, valid, 0.5)[0])
    np.testing.assert_allclose(A0, (np.asarray(G) - np.asarray(V)) * np.asarray(valid), rtol=1e-6, atol=1e-6)
    # perturbing V at a later step leaves every earlier advantage unchanged
    for t in range(T - 1):
        V2 = V.at[:, t + 1:].add(5.0)
        A2 = np.asarray(tp.critic_terms(G, V2, valid, 0.5)[0])
        np.testing.assert_array_equal(A2[:, :t + 1], A0[:, :t + 1])
    # value loss = 0.5 * vf * mean over valid steps of (G - V)^2; its gradient is vf * (V - G) / n_valid
    vl = float(tp.critic_terms(G, V, valid, 0.5)[1])
    v = np.asarray(valid) > 0
    np.testing.assert_allclose(vl, 0.25 * np.mean((np.asarray(G) - np.asarray(V))[v] ** 2), rtol=1e-5)
    g = np.asarray(jax.grad(lambda x: tp.critic_terms(G, x, valid, 0.5)[1])(V))
    np.testing.assert_allclose(g, 0.5 * (np.asarray(V) - np.asarray(G)) * np.asarray(valid) / v.sum(), rtol=1e-5,
                               atol=1e-7)
    # the target is the Monte Carlo return of the trial: G_t = r_t + 0.99 G_{t+1}, ending at the trial's end
    Gn, rn = np.asarray(G), np.asarray(r * valid)
    np.testing.assert_allclose(Gn[:, :-1], rn[:, :-1] + 0.99 * Gn[:, 1:], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(Gn[:, -1], rn[:, -1], rtol=1e-6)


@pytest.fixture(scope="module")
def codol_built():
    env, test_env, networks, config, _ = ts.build(64, 0, 0.01, 0.1, 1.0, task="codol")
    return env, test_env, rl_noise.fixed_std_networks(networks, 0.2), ts.init_params(networks, env, 0)


KW = dict(T=40, batch=8, lr=1e-3, lr_final=1e-5, updates=10, max_grad_norm=0.5, gamma=0.99, reward_scale=10.0,
          ent_init=0.005, ent_final=0.001, activity_cost=0.01, activity_derivative_cost=0.1, fixed_std=0.2)


def test_critic_update_equals_pglin_when_value_is_the_linear_baseline(codol_built):
    """With the critic's value replaced by the pglin baseline (and no value loss), one update of the critic learner
    equals one update of the no-critic learner on the same batch: same policy, normalizer, loss, gradient norm."""
    env, test_env, networks, (normalizer, policy, value) = codol_built

    def lin_value(v, norm, data):   # the exp_43 baseline, through the critic's slot (v enters with weight 0)
        G = tp.returns_to_go(10.0 * data["reward"], 0.99)
        zero = sum(jp.sum(x) for x in jax.tree_util.tree_leaves(v)) * 0.0
        return tp.linear_baseline(G, tp.baseline_features(data["obs"]), data["valid"]) + zero

    init_l, update_l, _, _, _ = tp.make_trainer(env, test_env, networks, linear=True, **KW)
    init_c, update_c, _, _, _ = tp.make_trainer(env, test_env, networks, critic=True, vf_coef=0.0, value_fn=lin_value,
                                                **KW)
    st_l, m_l = jax.jit(update_l)(init_l(policy, normalizer, 0))
    st_c, m_c = jax.jit(update_c)(init_c(policy, normalizer, 0, value))
    for a, b in zip(jax.tree_util.tree_leaves(st_l["policy"]), jax.tree_util.tree_leaves(st_c["policy"])):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-6, atol=1e-8)
    for a, b in zip(jax.tree_util.tree_leaves(st_l["normalizer"]), jax.tree_util.tree_leaves(st_c["normalizer"])):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    for k in ("loss", "policy_loss", "grad_norm", "baseline_r2", "reward"):
        np.testing.assert_allclose(float(m_l[k]), float(m_c[k]), rtol=1e-6, atol=1e-8)
    assert float(m_c["grad_norm_value"]) == 0.0
    for a, b in zip(jax.tree_util.tree_leaves(st_c["value"]), jax.tree_util.tree_leaves(value)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    # the policy did move
    assert max(float(jp.max(jp.abs(a - b))) for a, b in zip(jax.tree_util.tree_leaves(st_c["policy"]),
                                                            jax.tree_util.tree_leaves(policy))) > 0


def test_critic_update_on_arm(codol_built):
    """The real critic: one update is finite, moves policy and critic; the value loss equals
    0.25 * mean over valid steps of (G - V)^2 with G the Monte Carlo return-to-go of the batch."""
    env, test_env, networks, (normalizer, policy, value) = codol_built
    init, update, _, _, f = tp.make_trainer(env, test_env, networks, critic=True, **KW)
    st = init(policy, normalizer, 0, value)
    st2, m = jax.jit(update)(st)
    assert all(np.isfinite(float(v)) for v in jax.tree_util.tree_leaves(m)), m
    for new, old in ((st2["policy"], policy), (st2["value"], value)):
        assert max(float(jp.max(jp.abs(a - b))) for a, b in zip(jax.tree_util.tree_leaves(new),
                                                                jax.tree_util.tree_leaves(old))) > 0
    # recompute the batch of that update (same key split as `update`) and check the value loss
    key, k_roll, k_ent = jax.random.split(st["key"], 3)
    data = jax.vmap(lambda k: f["sample_trial"](normalizer, policy, k))(jax.random.split(k_roll, 8))
    from brax.training.acme import running_statistics
    norm2 = running_statistics.update(normalizer, data["obs"], weights=data["valid"])
    _, aux = f["loss_fn"](dict(policy=policy, value=value), norm2, data, k_ent, 0.005)
    G = np.asarray(tp.returns_to_go(10.0 * data["reward"], 0.99))
    V = np.asarray(networks.value_network.apply(norm2, value, data["obs"], None)[0])
    v = np.asarray(data["valid"]) > 0
    np.testing.assert_allclose(float(aux["v_loss"]), 0.25 * np.mean((G - V)[v] ** 2), rtol=1e-4)
    np.testing.assert_allclose(float(aux["v_loss"]), float(m["v_loss"]), rtol=1e-4)
