"""Supervised (backprop-through-time) trainer on the JAX MotorNet arm: starting weights, gradient of the
300-step episode loss through the physics, checkpoint layout."""

import json
import pickle
import tempfile
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import pytest

from rnn_sysid import mn_env, train_supervised as ts
from rnn_sysid.train_variants import DisturbanceEnv

ROOT = Path(__file__).resolve().parents[1]
RL_S12 = ROOT / "checkpoints/2link_muscle_mn/train_center_out/2link_muscle_mn__gru64__base__s12"
SCRATCH = Path("scratch/pytest_tmp")
T = 300


@pytest.fixture(scope="module")
def built():
    env, test_env, networks, config, _ = ts.build(64, 12, 0.01, 0.1, 1.0)
    return env, test_env, networks, config, ts.init_params(networks, env, 12)


def test_same_starting_weights_as_rl(built):
    """Seed 12 gives the starting weights brax recurrent PPO gave the RL run with seed 12 (same 8-dim state and
    12-dim privileged observation, so the parameter shapes are the same as on the MuJoCo arm)."""
    _, _, _, _, (_, policy, value) = built
    path = RL_S12 / "params_init.pkl"
    if not path.exists():
        pytest.skip("RL base s12 params_init.pkl not available")
    with open(path, "rb") as f:
        _, rl_policy, rl_value = pickle.load(f)
    for mine, rl in ((policy, rl_policy), (value, rl_value)):
        assert jax.tree_util.tree_structure(mine) == jax.tree_util.tree_structure(rl)
        for x, y in zip(jax.tree_util.tree_leaves(mine), jax.tree_util.tree_leaves(rl)):
            # 1e-5: the RL weights were drawn on a GPU, these on the test's device; the orthogonal init (QR)
            # differs in the last float32 bits (seen: one of 4096 entries off by 1.06e-6)
            np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=0, atol=1e-5)


def _loss_fn(env, networks, normalizer, keys, T=T):
    """The trainer's loss: -mean(reward) + 0.01 mean(h^2) + 0.1 mean(dh^2) over B trials of T steps."""
    episode = ts.make_episode(env, networks, T, remat=True)

    def loss(policy):
        out = jax.vmap(lambda k: episode(normalizer, policy, k))(keys)
        h = out["h"]
        return (-jp.mean(out["reward"]) + 0.01 * jp.mean(h ** 2)
                + 0.1 * jp.mean((h[:, 1:] - h[:, :-1]) ** 2))

    return loss


@pytest.mark.parametrize("regime", ["base", "highfb"])
def test_gradient_through_300_steps_is_finite_nonzero_and_matches_finite_difference(built, regime):
    """Gradient of the 300-step episode loss w.r.t. the policy weights: finite, non-zero in every weight
    group that affects the command, and equal to a central finite difference along the gradient direction."""
    env, _, networks, _, (normalizer, policy, _) = built
    train_env = DisturbanceEnv(env, regime, mn_env.force_radius_N(env.arm)) if regime != "base" else env
    loss = jax.jit(_loss_fn(train_env, networks, normalizer, jax.random.split(jax.random.PRNGKey(1), 8)))
    value, grads = jax.jit(jax.value_and_grad(_loss_fn(train_env, networks, normalizer,
                                                        jax.random.split(jax.random.PRNGKey(1), 8))))(policy)
    leaves = jax.tree_util.tree_flatten_with_path(grads)[0]
    assert bool(jp.isfinite(value))
    for path, g in leaves:
        assert bool(jp.all(jp.isfinite(g))), jax.tree_util.keystr(path)
    nonzero = {jax.tree_util.keystr(p): float(jp.sum(jp.abs(g))) for p, g in leaves}
    print("grad |.|_1 per leaf:", nonzero)
    # every leaf except the (unused) std head carries gradient
    assert all(v > 0 for k, v in nonzero.items() if "std" not in k.lower()), nonzero
    norm = jp.sqrt(sum(jp.sum(g ** 2) for _, g in leaves))
    direction = jax.tree_util.tree_map(lambda g: g / norm, grads)
    shift = lambda s: jax.tree_util.tree_map(lambda p, d: p + s * d, policy, direction)
    results = {}
    for eps in (3e-3, 1e-2, 3e-2):
        results[eps] = (float(loss(shift(eps))) - float(loss(shift(-eps)))) / (2 * eps)
    print(f"regime={regime} loss={float(value):.6f} |grad|={float(norm):.6g} central FD={results}")
    assert any(fd == pytest.approx(float(norm), rel=0.1) for fd in results.values()), (float(norm), results)


def test_checkpoint_loads_through_mn_env_and_steps(built):
    """A (normalizer, policy, value) pickle + config.json loads through mn_env.load_checkpoint and steps."""
    env, _, networks, config, params = built
    SCRATCH.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=SCRATCH))                  # pytest's tmp_path would use /tmp
    (tmp / "config.json").write_text(json.dumps(config, default=str))
    with open(tmp / "params_final.pkl", "wb") as f:
        pickle.dump(jax.device_get(params), f)
    (normalizer, policy, value), nets, test_env, cfg = mn_env.load_checkpoint(tmp)
    assert test_env.observation_size == {"state": 8, "privileged_state": 12}
    episode = ts.make_episode(test_env, nets, 50, remat=False)
    out = jax.jit(lambda k: episode(normalizer, policy, k))(jax.random.PRNGKey(0))
    assert out["h"].shape == (50, 64) and out["u"].shape == (50, 6)
    assert bool(jp.all(jp.isfinite(out["u"]))) and bool(jp.all((out["u"] >= 0) & (out["u"] <= 1)))
    for a, b in zip(jax.tree_util.tree_leaves(params[1]), jax.tree_util.tree_leaves(policy)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


# ---- vmapped trainer, straight-through term, command noise ----

def _trainer(built, T=40, batch=4, updates=3, **kw):
    env, test_env, networks, _, _ = built
    return ts.make_trainer(env, test_env, networks, T=T, batch=batch, lr=3e-3, lr_final=1e-5, updates=updates,
                           clip=1.0, activity_cost=0.01, activity_derivative_cost=0.1, **kw)


def _train(built, seeds, n=3, **kw):
    env, _, networks, _, _ = built
    init, _, chunk, _, _ = _trainer(built, **kw)
    params = [ts.init_params(networks, env, s) for s in seeds]
    state = jax.jit(jax.vmap(init))(ts.stack([p[1] for p in params]), ts.stack([p[0] for p in params]),
                                    jp.asarray(seeds))
    return jax.jit(jax.vmap(lambda st: chunk(st, n)))(state)


def test_vmapped_trainer_matches_training_the_seed_alone(built):
    """Seed 1 trained together with seed 0 (vmap over seeds) ends with the same weights, normalizer and metrics
    as seed 1 trained alone, after 3 updates."""
    together, m2 = _train(built, [0, 1])
    alone, m1 = _train(built, [1])
    for a, b in zip(jax.tree_util.tree_leaves(ts.index(together, 1)), jax.tree_util.tree_leaves(ts.index(alone, 0))):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-5)
    # rel 1e-6: float32 summation order differs between the two programs (seen: 1.1e-5 at a loss of 16.3, < 2 ulp)
    assert float(m2["loss"][1]) == pytest.approx(float(m1["loss"][0]), rel=1e-6)
    # the two seeds really differ (different starting weights and data)
    assert float(jp.abs(m2["loss"][0] - m2["loss"][1])) > 1e-6


def test_straight_through_term_is_zero_valued_with_the_expected_gradient_sign(built):
    env = built[0]
    r = env._success_radius
    d = jp.linspace(0.0, 2 * r, 41)
    effort = jp.full_like(d, 0.01)
    width = 0.005
    term = ts.straight_through(env, d, effort, width)
    np.testing.assert_array_equal(np.asarray(term), 0.0)
    # the loss gets -term: its gradient w.r.t. distance is positive (moving away from the target costs) and
    # peaks at the target radius
    g = jax.vmap(jax.grad(lambda x, e: -ts.straight_through(env, x, e, width)))(d, effort)
    assert bool(jp.all(g > 0))
    assert abs(float(d[jp.argmax(g)]) - r) < 1e-6        # float32 grid
    task = env._task
    expected_peak = (task.inside_bonus_weight - task.control_cost_weight * (1 - task.control_cost_gamma_far) * 0.01) / (4 * width)
    assert float(jp.max(g)) == pytest.approx(expected_peak, rel=1e-5)
    # through the trainer: the loss value is unchanged by the term, the gradient is not
    _, m_off = _train(built, [0], n=1)
    _, m_on = _train(built, [0], n=1, st_width=width)
    # rel 1e-6 (= a few float32 ulp; seen: 4e-6 at a loss of 46.2, 1 ulp)
    assert float(m_on["loss"][0]) == pytest.approx(float(m_off["loss"][0]), rel=1e-6)
    assert float(m_on["reward"][0]) == pytest.approx(float(m_off["reward"][0]), rel=1e-6)


def test_command_noise_changes_training_commands_but_not_evaluation(built):
    env, test_env, networks, _, (normalizer, policy, _) = built
    quiet = ts.make_episode(env, networks, 30, remat=False)
    noisy = ts.make_episode(env, networks, 30, remat=False, command_noise=0.5)
    k = jax.random.PRNGKey(3)
    u0, u1 = jax.jit(lambda: quiet(normalizer, policy, k)["u"])(), jax.jit(lambda: noisy(normalizer, policy, k)["u"])()
    assert float(jp.max(jp.abs(u0 - u1))) > 0.05
    assert bool(jp.all((u1 > 0) & (u1 < 1)))
    # gradient flows through the noisy command
    g = jax.grad(lambda p: jp.sum(noisy(normalizer, p, k)["u"]))(policy)
    assert float(sum(jp.sum(jp.abs(x)) for x in jax.tree_util.tree_leaves(g))) > 0


# ---- stability options: per-trial clipping, skipping large updates, warm-up ----

def _leaves(state):
    return [np.asarray(x) for x in jax.tree_util.tree_leaves((state["policy"], state["normalizer"]))]


def test_per_trial_clip_large_threshold_equals_plain_batch_gradient(built):
    """With a threshold no trial reaches, per-trial clipping gives the same training as the plain batch gradient
    (the batch loss is the mean of the per-trial losses); with a small one every trial is clipped and the weights
    move differently."""
    plain, m0 = _train(built, [0], n=2)
    loose, m1 = _train(built, [0], n=2, trial_clip=1e6)
    for a, b in zip(_leaves(plain), _leaves(loose)):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-6)
    assert float(m1["loss"][0]) == pytest.approx(float(m0["loss"][0]), rel=1e-6)
    assert float(m1["trials_clipped"][0]) == 0.0
    tight, m2 = _train(built, [0], n=2, trial_clip=1e-3)
    assert float(m2["trials_clipped"][0]) == 1.0
    assert float(m2["trial_grad_max"][0]) >= float(m2["trial_grad_median"][0]) > 1e-3
    assert max(float(np.max(np.abs(a - b))) for a, b in zip(_leaves(plain), _leaves(tight))) > 1e-6


def test_clipped_mean_scales_each_trial_to_the_threshold(built):
    """clipped_mean on the per-trial gradients of 4 real trials: trials above c are scaled to norm c, the others are
    unchanged, the result is their mean (so one trial contributes at most c / B), and c = inf gives the plain mean."""
    _, _, _, _, (normalizer, policy, _) = built
    *_, trial_terms = _trainer(built)
    keys = jax.random.split(jax.random.PRNGKey(5), 4)
    g = jax.jit(jax.vmap(jax.grad(lambda p, k: trial_terms(p, normalizer, k)[0]), in_axes=(None, 0)))(policy, keys)
    norms = np.asarray(jax.vmap(ts.optax.global_norm)(g))
    c = float(np.median(norms))
    out, n_out = ts.clipped_mean(g, c)
    np.testing.assert_allclose(np.asarray(n_out), norms, rtol=1e-6)
    scale = np.minimum(1.0, c / norms)
    for x, y in zip(jax.tree_util.tree_leaves(out), jax.tree_util.tree_leaves(g)):
        np.testing.assert_allclose(np.asarray(x), np.tensordot(scale, np.asarray(y), 1) / 4, rtol=1e-5, atol=1e-9)
    assert float(ts.optax.global_norm(out)) <= c * (1 + 1e-5)
    # a trial with a non-finite gradient contributes 0
    g_bad = jax.tree_util.tree_map(lambda x: x.at[0].set(jp.inf), g)
    out_bad, n_bad = ts.clipped_mean(g_bad, c)
    assert np.isinf(float(n_bad[0]))
    for x, y in zip(jax.tree_util.tree_leaves(out_bad), jax.tree_util.tree_leaves(g)):
        np.testing.assert_allclose(np.asarray(x), np.tensordot(scale[1:], np.asarray(y)[1:], 1) / 4, rtol=1e-5, atol=1e-9)
    plain, _ = ts.clipped_mean(g, np.inf)
    for x, y in zip(jax.tree_util.tree_leaves(plain), jax.tree_util.tree_leaves(g)):
        np.testing.assert_allclose(np.asarray(x), np.asarray(y).mean(0), rtol=1e-5, atol=1e-9)


def test_skip_above_leaves_the_state_unchanged_and_counts(built):
    env, _, networks, _, _ = built
    init, _, chunk, _, _ = _trainer(built, skip_above=1e-9)
    p = ts.init_params(networks, env, 0)
    state = jax.jit(jax.vmap(init))(ts.stack([p[1]]), ts.stack([p[0]]), jp.asarray([0]))
    before = _leaves(state)
    after, m = jax.jit(jax.vmap(lambda st: chunk(st, 2)))(state)
    for a, b in zip(before, _leaves(after)):
        np.testing.assert_array_equal(a, b)
    assert float(m["skipped_large"][0]) == 2.0 and float(m["skipped"][0]) == 0.0
    assert float(m["grad_norm_max"][0]) > 1e-9


def test_warmup_starts_at_zero_learning_rate(built):
    """With warm-up the first update has learning rate 0: the weights do not move (the normalizer does)."""
    env, _, networks, _, _ = built
    init, _, chunk, _, _ = _trainer(built, updates=10, warmup=5)
    p = ts.init_params(networks, env, 0)
    state = jax.jit(jax.vmap(init))(ts.stack([p[1]]), ts.stack([p[0]]), jp.asarray([0]))
    after, _ = jax.jit(jax.vmap(lambda st: chunk(st, 1)))(state)
    for a, b in zip(jax.tree_util.tree_leaves(state["policy"]), jax.tree_util.tree_leaves(after["policy"])):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    after2, _ = jax.jit(jax.vmap(lambda st: chunk(st, 2)))(after)
    assert max(float(jp.max(jp.abs(a - b))) for a, b in zip(jax.tree_util.tree_leaves(after["policy"]),
                                                             jax.tree_util.tree_leaves(after2["policy"]))) > 0
