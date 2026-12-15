"""exp_41 rung 2 (rnn_sysid.train_pg): plain policy gradient from sampled returns-to-go; exp_43 linear baseline.

The estimator is checked on a tiny problem with a known answer: an open-loop Gaussian policy (one mean per step) on
x_{t+1} = x_t + a_t, reward r_t = -(x_{t+1} - 1)^2. The gradient that PPO-style estimators target (return-to-go from
each step, no gamma^t state weight) is, for the mean of step t, sum_{k >= t} gamma^(k-t) E[dr_k / da_t]
= -2 sum_{k >= t} gamma^(k-t) (sum_{j <= k} theta_j - 1) (exact, because x is linear in the actions)."""

import jax
import jax.numpy as jp
import numpy as np
import pytest

from rnn_sysid import rl_noise, train_pg as tp, train_supervised as ts


def test_returns_to_go():
    r = np.random.default_rng(0).normal(size=(3, 7)).astype(np.float32)
    g = 0.9
    ref = np.zeros_like(r)
    for t in range(7):
        ref[:, t] = sum(g ** (k - t) * r[:, k] for k in range(t, 7))
    np.testing.assert_allclose(np.asarray(tp.returns_to_go(jp.asarray(r), g)), ref, rtol=1e-5, atol=1e-6)


def test_advantages_baseline_and_mask():
    rng = np.random.default_rng(1)
    G = jp.asarray(rng.normal(size=(5, 4)).astype(np.float32))
    valid = jp.asarray(np.array([[1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1], [1, 0, 0, 0], [1, 1, 1, 0]], np.float32))
    A = np.asarray(tp.advantages(G, valid, baseline=True, normalize=False))
    Gn, v = np.asarray(G), np.asarray(valid)
    for b in range(5):
        for t in range(4):
            if not v[b, t]:
                assert A[b, t] == 0
                continue
            others = [Gn[o, t] for o in range(5) if o != b and v[o, t]]
            ref = Gn[b, t] - (np.mean(others) if others else 0.0)
            np.testing.assert_allclose(A[b, t], ref, rtol=1e-5, atol=1e-6)
    An = np.asarray(tp.advantages(G, valid, baseline=True, normalize=True))
    np.testing.assert_allclose(An[v > 0].mean(), 0.0, atol=1e-6)
    np.testing.assert_allclose(An[v > 0].std(), 1.0, rtol=1e-4)


def _tiny_problem(gamma, T=3, sigma=0.5):
    theta = jp.array([0.3, -0.2, 0.5])[:T]
    ref = np.array([-2 * sum(gamma ** (k - t) * (float(jp.sum(theta[:k + 1])) - 1.0) for k in range(t, T))
                    for t in range(T)])

    def batch_grad(key, B, baseline):
        eps = jax.random.normal(key, (B, T))
        a = theta + sigma * eps
        x = jp.cumsum(a, 1)
        r = -jp.square(x - 1.0)
        G = tp.returns_to_go(r, gamma)
        valid = jp.ones((B, T))
        if baseline == "linear":     # exp_43: cross-fitted regression on features of the state before a_t
            xb = jp.concatenate([jp.zeros((B, 1)), x[:, :-1]], 1)
            tt = jp.broadcast_to(jp.arange(T) / T, (B, T))
            X = jp.stack([jp.ones((B, T)), tt, xb, xb ** 2, xb * tt], -1)
            A = tp.advantages(G - tp.linear_baseline(G, X, valid), valid, baseline=False, normalize=False)
        else:
            A = tp.advantages(G, valid, baseline=baseline, normalize=False)

        def loss(th):
            logp = -0.5 * jp.square((a - th) / sigma) - jp.log(sigma)
            return tp.pg_surrogate(logp, A, valid)
        return -T * jax.grad(loss)(theta)          # -T x gradient of the surrogate = estimate of the target gradient
    return ref, batch_grad


@pytest.mark.parametrize("baseline", [False, True, "linear"])
def test_pg_unbiased_on_tiny_problem(baseline):
    gamma = 0.9
    ref, batch_grad = _tiny_problem(gamma)
    est = np.asarray(jax.vmap(lambda k: batch_grad(k, 2048, baseline))(jax.random.split(jax.random.PRNGKey(0), 400)))
    mean, se = est.mean(0), est.std(0) / np.sqrt(est.shape[0])
    assert np.all(np.abs(mean - ref) < 4 * se + 1e-3), (mean, ref, se)
    assert np.all(np.abs(mean - ref) < 0.02 * np.abs(ref).max()), (mean, ref)


def test_baseline_reduces_variance():
    _, batch_grad = _tiny_problem(0.9)
    keys = jax.random.split(jax.random.PRNGKey(1), 200)
    sd0 = np.asarray(jax.vmap(lambda k: batch_grad(k, 256, False))(keys)).std(0)
    sd1 = np.asarray(jax.vmap(lambda k: batch_grad(k, 256, True))(keys)).std(0)
    assert np.all(sd1 < sd0), (sd0, sd1)
    sd2 = np.asarray(jax.vmap(lambda k: batch_grad(k, 256, "linear"))(keys)).std(0)
    assert np.all(sd2 < sd1), (sd1, sd2)       # the state-dependent baseline removes more than the per-step mean


def test_linear_baseline_is_cross_fitted():
    """A trial's baseline must not depend on its own returns: changing G of the first half of the batch leaves the
    first half's baseline unchanged (and equals the fit on the second half alone)."""
    rng = np.random.default_rng(3)
    B, T, F = 8, 5, 3
    X = jp.asarray(rng.normal(size=(B, T, F)).astype(np.float32))
    G = jp.asarray(rng.normal(size=(B, T)).astype(np.float32))
    valid = jp.asarray((rng.uniform(size=(B, T)) > 0.2).astype(np.float32))
    b = np.asarray(tp.linear_baseline(G, X, valid))
    G2 = G.at[: B // 2].set(G[: B // 2] * 7.0 + 3.0)
    b2 = np.asarray(tp.linear_baseline(G2, X, valid))
    np.testing.assert_allclose(b2[: B // 2], b[: B // 2], rtol=1e-5, atol=1e-5)
    assert np.max(np.abs(b2[B // 2:] - b[B // 2:])) > 1e-3
    Xs, Gs, vs = np.asarray(X[B // 2:]), np.asarray(G[B // 2:]), np.asarray(valid[B // 2:])
    m = vs.reshape(-1) > 0
    w = np.linalg.lstsq(Xs.reshape(-1, F)[m], Gs.reshape(-1)[m], rcond=None)[0]
    np.testing.assert_allclose(b[: B // 2], (np.asarray(X[: B // 2]) @ w) * np.asarray(valid[: B // 2]),
                               rtol=1e-3, atol=1e-3)
    assert np.all(b[np.asarray(valid) == 0] == 0)


@pytest.fixture(scope="module")
def codol_built():
    env, test_env, networks, config, _ = ts.build(64, 0, 0.01, 0.1, 1.0, task="codol")
    return env, test_env, rl_noise.fixed_std_networks(networks, 0.2), ts.init_params(networks, env, 0)


def test_replay_matches_rollout_and_update_runs(codol_built):
    """On the arm: the replay gives the log-probability of the sampled actions under the rollout's logits; the
    sampled pre-sigmoid noise has SD 0.2; one update is finite and changes the policy."""
    env, test_env, networks, (normalizer, policy, _) = codol_built
    T = 40
    init, update, _, _, f = tp.make_trainer(
        env, test_env, networks, T=T, batch=8, lr=1e-3, lr_final=1e-5, updates=10, max_grad_norm=0.5, gamma=0.99,
        reward_scale=10.0, ent_init=0.005, ent_final=0.001, activity_cost=0.01, activity_derivative_cost=0.1,
        fixed_std=0.2)
    data = jax.jit(jax.vmap(lambda k: f["sample_trial"](normalizer, policy, k)))(jax.random.split(jax.random.PRNGKey(2), 8))
    logp, ent, h = jax.jit(jax.vmap(lambda o, a: f["replay"](policy, normalizer, o, a, jax.random.PRNGKey(0))))(
        data["obs"]["state"], data["raw"])
    # replayed means: raw - loc must be the noise (SD 0.2), and log pi equals the closed form at those means
    loc = jax.vmap(lambda o: jax.lax.scan(lambda hh, oo: (lambda lg, h2: (h2, lg[:6]))(
        *networks.policy_network.apply(normalizer, policy, {"state": oo}, hh)), jp.zeros(64), o)[1])(data["obs"]["state"])
    e = np.asarray(data["raw"] - loc) / 0.2
    assert abs(e.std() - 1.0) < 0.05 and abs(e.mean()) < 0.05
    ref = networks.parametric_action_distribution.log_prob(
        jp.concatenate([loc, jp.zeros_like(loc)], -1), data["raw"])
    np.testing.assert_allclose(np.asarray(logp), np.asarray(ref), rtol=1e-5, atol=1e-4)
    st = init(policy, normalizer, 0)
    st2, m = jax.jit(update)(st)
    assert all(np.isfinite(float(v)) for v in jax.tree_util.tree_leaves(m))
    assert int(st2["update"]) == 1
    diff = max(float(jp.max(jp.abs(a - b))) for a, b in zip(jax.tree_util.tree_leaves(st2["policy"]),
                                                          jax.tree_util.tree_leaves(policy)))
    assert diff > 0
    # exp_43 linear baseline on the arm: features finite, one update finite
    X = tp.baseline_features(data["obs"])
    assert X.shape[:2] == (8, T) and bool(jp.all(jp.isfinite(X)))
    init_l, update_l, _, _, _ = tp.make_trainer(
        env, test_env, networks, T=T, batch=8, lr=1e-3, lr_final=1e-5, updates=10, max_grad_norm=0.5, gamma=0.99,
        reward_scale=10.0, ent_init=0.005, ent_final=0.001, activity_cost=0.01, activity_derivative_cost=0.1,
        fixed_std=0.2, linear=True)
    st3, m3 = jax.jit(update_l)(init_l(policy, normalizer, 0))
    assert all(np.isfinite(float(v)) for v in jax.tree_util.tree_leaves(m3)), m3
