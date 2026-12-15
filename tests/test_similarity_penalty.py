"""exp_40 similarity penalty (similarity_penalty.py) and the penalized trainer (train_penalty.py)."""
import jax
import jax.numpy as jp
import numpy as np
import pytest

from rnn_sysid import similarity_penalty as sp


def test_similarity_values():
    rng = np.random.default_rng(0)
    X = jp.asarray(rng.normal(size=(4000, 8)))
    M = jp.asarray(rng.normal(size=(8, 8)))
    Z = jp.asarray(rng.normal(size=(4000, 8)))
    S = np.asarray(sp.similarity_many(X, jp.stack([X, X @ M, 3.0 * X, Z])))
    np.testing.assert_allclose(S[:3], 1.0, atol=1e-4)      # linear images of X are predicted perfectly
    assert S[3] < 0.01                                      # independent noise: about n / m = 0.002


def test_direction_regressor_is_new_network():
    """X predicts Y when Y is a low-rank map of X, but not the other way round."""
    rng = np.random.default_rng(1)
    X = jp.asarray(rng.normal(size=(4000, 8)))
    Y = X[:, :2] @ jp.asarray(rng.normal(size=(2, 8)))
    assert float(sp.similarity_many(X, Y[None])[0]) > 0.999
    assert float(sp.similarity_many(Y, X[None])[0]) < 0.5


def test_null_projection():
    rng = np.random.default_rng(2)
    K = jp.asarray(rng.normal(size=(64, 6)))
    h = jp.asarray(rng.normal(size=(100, 64)))
    np.testing.assert_allclose(np.asarray(sp.null_proj(h, K) @ K), 0.0, atol=1e-4)


@pytest.fixture(scope="module")
def built():
    from rnn_sysid import train_supervised as ts
    env, test_env, networks, config, _ = ts.build(64, 0, 0.01, 0.1, 1.0, 0.0, "codol", False)
    return env, test_env, networks, ts.init_params(networks, env, 0)


def test_reference_driven_by_own_observations_reproduces_own_activity(built):
    """A reference identical to the new network, driven by the new network's observations, has the same hidden
    states, so the penalty is 1."""
    from rnn_sysid import train_supervised as ts
    env, _, networks, (norm, policy, _) = built
    ep = ts.make_episode(env, networks, 30, remat=False)
    out = jax.vmap(lambda k: ep(norm, policy, k))(jax.random.split(jax.random.PRNGKey(3), 4))
    h_ref = sp.reference_hidden(networks, norm, policy, out["obs"]["state"])
    np.testing.assert_allclose(np.asarray(h_ref), np.asarray(out["h"]), atol=1e-5)
    S, _ = sp.penalty(out["h"], policy, h_ref[None], sp.readout(policy)[None])
    assert abs(float(S) - 1.0) < 1e-3


def test_lam_zero_update_equals_plain_trainer(built):
    from rnn_sysid import mn_codol, train_penalty as tp, train_supervised as ts
    env, test_env, networks, (norm, policy, _) = built
    kw = dict(T=20, batch=2, lr=1e-3, lr_final=1e-5, updates=10, clip=1.0, activity_cost=0.01,
              activity_derivative_cost=0.1, action_noise=mn_codol.NOISE_STD_PAPER)
    init0, update0, *_ = ts.make_trainer(env, test_env, networks, trial_clip=10.0, **kw)
    init1, update1, *_ = tp.make_trainer(env, test_env, networks, pen_batch=2, trial_clip=10.0, **kw)
    refs = (ts.stack([norm]), ts.stack([policy]))
    s0, _ = update0(init0(policy, norm, 0))
    s1, m1 = update1(init1(policy, norm, 0, jp.float32(0.0), 0), refs)
    for a, b in zip(jax.tree_util.tree_leaves(s0["policy"]), jax.tree_util.tree_leaves(s1["policy"])):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=0, atol=1e-7)
    assert abs(float(m1["S"]) - 1.0) < 1e-3                 # reference = the network itself
    # lam > 0 changes the update
    s2, _ = update1(init1(policy, norm, 0, jp.float32(1.0), 0), refs)
    d = max(float(jp.max(jp.abs(a - b))) for a, b in zip(jax.tree_util.tree_leaves(s0["policy"]),
                                                          jax.tree_util.tree_leaves(s2["policy"])))
    assert d > 1e-6


def test_per_trial_penalty_gradient_sums_to_exact_gradient(built):
    """With no clipping, the per-trial split of the penalty gradient equals jax.grad of the pooled penalty."""
    from rnn_sysid import mn_codol, train_penalty as tp, train_supervised as ts
    env, test_env, networks, (norm, policy, _) = built
    _, _, _, _, pen_fn, pen_grad = tp.make_trainer(
        env, test_env, networks, T=20, batch=2, pen_batch=3, lr=1e-3, lr_final=1e-5, updates=10, clip=1.0,
        trial_clip=10.0, activity_cost=0.01, activity_derivative_cost=0.1, action_noise=mn_codol.NOISE_STD_PAPER,
        pen_clip=1e9)
    # reference: another network (seed 1), so S < 1 and the gradient is not degenerate
    norm1, policy1, _ = ts.init_params(networks, env, 1)
    refs = (ts.stack([norm1]), ts.stack([policy1]))
    keys = jax.random.split(jax.random.PRNGKey(5), 3)
    (S0, _), g0 = jax.value_and_grad(pen_fn, has_aux=True)(policy, norm, keys, refs)
    S1, _, g1, info = pen_grad(policy, norm, keys, refs)
    assert abs(float(S0) - float(S1)) < 1e-6
    for a, b in zip(jax.tree_util.tree_leaves(g0), jax.tree_util.tree_leaves(g1)):
        np.testing.assert_allclose(np.asarray(b), np.asarray(a), rtol=1e-3, atol=1e-6)
    assert float(info["pen_trials_clipped"]) == 0.0
