"""exp_52: Sussillo et al. (2015) regularizers (rnn_sysid.sussillo_reg) in the supervised trainer and in brax recurrent
PPO. Coefficient 0 reproduces the old loss exactly; each term has its expected value on small hand-made cases; the
Hutchinson estimate of ||dF/dh||_F^2 matches the exact Jacobian; gradients reach only the intended parameters."""

import pickle
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import pytest

from rnn_sysid import sussillo_reg as sr
from rnn_sysid import train_supervised as ts

ROOT = Path(__file__).resolve().parents[1]
jax.config.update("jax_default_matmul_precision", "highest")


def keystr(p):
    return jax.tree_util.keystr(p)


@pytest.fixture(scope="module")
def built():
    env, test_env, networks, config, _ = ts.build(64, 0, 0.01, 0.1, 1.0, task="codol")
    normalizer, policy, value = ts.init_params(networks, env, 0)
    print("policy tree:", {keystr(p): tuple(x.shape) for p, x in jax.tree_util.tree_flatten_with_path(policy)[0]})
    return env, test_env, networks, normalizer, policy, value


# ------------------------------------------------------------------------------------------- R_L2
def test_weight_l2_hand_made():
    g = lambda *s: jp.full(s, 1.0)
    pol = {"params": {"recurrent_mlp": {"rnn_cell": {
        "ir": {"kernel": 1 * g(3, 2), "bias": 7 * g(2)}, "iz": {"kernel": 2 * g(3, 2), "bias": 7 * g(2)},
        "in": {"kernel": 3 * g(3, 2), "bias": 7 * g(2)}, "hr": {"kernel": 9 * g(2, 2)}, "hz": {"kernel": 9 * g(2, 2)},
        "hn": {"kernel": 9 * g(2, 2), "bias": 9 * g(2)}}},
        "mean_layer": {"kernel": jp.concatenate([0.5 * g(2, 6), 100 * g(2, 6)], 1), "bias": 9 * g(12)},
        "std_param": 5 * g(12)}}
    expect = 6 * (1 + 4 + 9) + 12 * 0.25
    assert float(sr.input_readout_l2(pol)) == pytest.approx(expect)


def test_weight_l2_gradient_only_on_input_and_readout(built):
    *_, policy, _ = built
    grads = jax.grad(sr.input_readout_l2)(policy)
    for p, g in jax.tree_util.tree_flatten_with_path(grads)[0]:
        k = keystr(p)
        g = np.asarray(g)
        if k.endswith("['kernel']") and any(f"['{n}']" in k for n in sr.INPUT_KERNELS) and "rnn_cell" in k:
            np.testing.assert_allclose(g, 2 * np.asarray(_get(policy, p)), rtol=1e-6)
        elif "mean_layer" in k and k.endswith("['kernel']"):
            np.testing.assert_allclose(g[:, :6], 2 * np.asarray(_get(policy, p))[:, :6], rtol=1e-6)
            assert np.all(g[:, 6:] == 0)
        else:
            assert np.all(g == 0), k          # recurrent kernels, biases, std


def _get(tree, path):
    for k in path:
        tree = tree[k.key]
    return tree


# ------------------------------------------------------------------------------------------- R_J
def test_jacobian_hand_made_linear():
    A = jp.array([[0.5, -2.0, 0.0], [1.0, 0.3, 0.0], [0.0, 0.0, -1.5]])
    step = lambda h: h @ A.T
    h = jp.zeros((5, 3))
    exact = float(jp.sum(A ** 2))
    assert float(sr.jacobian_sq_exact(step, h)) == pytest.approx(exact, rel=1e-6)
    D = jp.diag(jp.array([0.5, 2.0, -3.0]))           # diagonal: every Rademacher probe is exact
    probes = sr.rademacher(jax.random.PRNGKey(0), (2, 5, 3))
    assert float(sr.jacobian_sq(lambda h: h @ D.T, h, probes)) == pytest.approx(13.25, rel=1e-6)
    probes = sr.rademacher(jax.random.PRNGKey(1), (4000, 5, 3))
    assert float(sr.jacobian_sq(step, h, probes)) == pytest.approx(exact, rel=0.03)


def test_jacobian_hand_made_tanh():
    """F(h) = tanh(h W): dF/dh = diag(1 - F^2) W^T; at h = 0 the norm is ||W||_F^2."""
    W = jp.array([[0.2, 0.7], [-1.1, 0.4]])
    step = lambda h: jp.tanh(h @ W)
    h = jp.array([[0.0, 0.0], [0.3, -0.8]])
    f = jp.tanh(h[1] @ W)
    expect = 0.5 * (float(jp.sum(W ** 2)) + float(jp.sum(((1 - f ** 2)[None, :] * W) ** 2)))
    assert float(sr.jacobian_sq_exact(step, h)) == pytest.approx(expect, rel=1e-6)


def _states(built, n_steps=60):
    """(obs [M, d] dict, h [M, 64]) from a short deterministic closed-loop rollout of the starting network."""
    env, _, networks, normalizer, policy, _ = built
    episode = ts.make_episode(env, networks, n_steps, remat=False)
    out = jax.vmap(lambda k: episode(normalizer, policy, k))(jax.random.split(jax.random.PRNGKey(3), 4))
    h = out["h"]                                                    # [4, T, 64] = h[t+1]
    h_prev = jp.concatenate([jp.zeros_like(h[:, :1]), h[:, :-1]], 1)
    d = out["obs"]["state"].shape[-1]
    return {"state": out["obs"]["state"].reshape(-1, d)}, h_prev.reshape(-1, 64)


def test_hutchinson_matches_exact_on_gru(built):
    env, _, networks, normalizer, policy, _ = built
    obs, h = _states(built)
    # perturb the weights away from the init so the Jacobian is not special
    policy = jax.tree_util.tree_map(lambda x: x * 1.3, policy)
    step = lambda hh: networks.policy_network.apply(normalizer, policy, obs, hh)[1]
    exact = float(sr.jacobian_sq_exact(step, h))
    est4 = float(sr.policy_jacobian_sq(networks.policy_network.apply, normalizer, policy, obs, h,
                                       jax.random.PRNGKey(0), 4))
    est256 = float(sr.policy_jacobian_sq(networks.policy_network.apply, normalizer, policy, obs, h,
                                         jax.random.PRNGKey(1), 256))
    print(f"||dF/dh||^2: exact {exact:.5f}, Hutchinson K=4 {est4:.5f}, K=256 {est256:.5f} (M={h.shape[0]} states)")
    assert est256 == pytest.approx(exact, rel=0.01)
    assert est4 == pytest.approx(exact, rel=0.05)
    # unbiased: the mean over independent K=4 estimates converges to the exact value
    ests = [float(sr.policy_jacobian_sq(networks.policy_network.apply, normalizer, policy, obs, h,
                                        jax.random.PRNGKey(100 + i), 4)) for i in range(20)]
    assert np.mean(ests) == pytest.approx(exact, rel=0.01)


def test_jacobian_gradient_reaches_policy_not_states(built):
    env, _, networks, normalizer, policy, _ = built
    obs, h = _states(built, 20)
    f = lambda pol, hh: sr.policy_jacobian_sq(networks.policy_network.apply, normalizer, pol, obs, hh,
                                              jax.random.PRNGKey(0), 4)
    gp, gh = jax.grad(f, argnums=(0, 1))(policy, h)
    assert np.all(np.asarray(gh) == 0)                              # states held fixed
    gl = {keystr(p): float(jp.sum(jp.abs(g))) for p, g in jax.tree_util.tree_flatten_with_path(gp)[0]}
    print("R_J grad |.|_1:", gl)
    assert all(v > 0 for k, v in gl.items() if "rnn_cell" in k and "['h" in k and k.endswith("['kernel']")), gl
    assert all(v == 0 for k, v in gl.items() if "mean_layer" in k or "std" in k), gl


# ------------------------------------------------------------------------------------------- supervised trainer
def _trainer(built, **kw):
    env, test_env, networks, *_ = built
    return ts.make_trainer(env, test_env, networks, T=40, batch=4, lr=1e-3, lr_final=1e-5, updates=3, clip=1.0,
                           activity_cost=0.01, activity_derivative_cost=0.1, trial_clip=10.0, **kw)


def test_supervised_zero_coefficients_unchanged(built):
    env, _, networks, normalizer, policy, _ = built
    out = {}
    for name, kw in (("old", {}), ("zero", dict(weight_l2_cost=0.0, jacobian_cost=0.0))):
        init, update, _, _, trial_terms = _trainer(built, **kw)
        st = init(policy, normalizer, 0)
        loss, aux = jax.jit(trial_terms)(policy, normalizer, jax.random.PRNGKey(5))
        new, m = jax.jit(update)(st)
        out[name] = (loss, new["policy"], m)
    assert float(out["old"][0]) == float(out["zero"][0])
    for a, b in zip(jax.tree_util.tree_leaves(out["old"][1]), jax.tree_util.tree_leaves(out["zero"][1])):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert set(out["old"][2]) == set(out["zero"][2])
    assert float(out["old"][2]["loss"]) == float(out["zero"][2]["loss"])


def test_supervised_terms_values(built):
    env, _, networks, normalizer, policy, _ = built
    key = jax.random.PRNGKey(5)
    _, _, _, _, tt0 = _trainer(built)
    _, _, _, _, ttj = _trainer(built, jacobian_cost=0.5, jacobian_probes=4)
    l0, a0 = jax.jit(tt0)(policy, normalizer, key)
    lj, aj = jax.jit(ttj)(policy, normalizer, key)
    # same rollout; the extra term is 0.5 * R_J at the trial's states
    assert float(aj["activity"]) == float(a0["activity"])
    assert float(lj) == pytest.approx(float(l0) + 0.5 * float(aj["jacobian"]), rel=1e-6, abs=1e-7)
    assert float(aj["jacobian"]) > 0
    # R_L2 enters the update once per batch: logged loss = old loss + alpha * R_L2
    init0, up0, *_ = _trainer(built)
    initl, upl, *_ = _trainer(built, weight_l2_cost=0.01)
    _, m0 = jax.jit(up0)(init0(policy, normalizer, 0))
    _, ml = jax.jit(upl)(initl(policy, normalizer, 0))
    r_l2 = float(sr.input_readout_l2(policy))
    assert float(ml["weight_l2"]) == pytest.approx(r_l2, rel=1e-6)
    assert float(ml["loss"]) == pytest.approx(float(m0["loss"]) + 0.01 * r_l2, rel=1e-6)


# ------------------------------------------------------------------------------------------- PPO loss
def _ppo_batch(built, B=8, T=16):
    """A brax Transition [B, T, ...] from random observations, with the behaviour policy = the current one."""
    from brax.training import types
    env, _, networks, normalizer, policy, value = built
    key = jax.random.PRNGKey(7)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    size = env.observation_size
    obs = {"state": jax.random.normal(k1, (B, T, size["state"])),
           "privileged_state": jax.random.normal(k2, (B, T, size["privileged_state"]))}
    done = (jax.random.uniform(k3, (B, T)) < 0.1)
    apply = networks.policy_network.apply

    def step(h, inp):
        o, d = inp
        logits, h2 = apply(normalizer, policy, o, h)
        return jp.where(d[:, None], 0.0, h2), (logits, h)

    sw = lambda x: jp.swapaxes(x, 0, 1)
    _, (logits, h_in) = jax.lax.scan(step, jp.zeros((B, 64)), (jax.tree_util.tree_map(sw, obs), sw(done)))
    logits = jax.tree_util.tree_map(sw, logits)                     # [B, T, ...]
    dist = networks.parametric_action_distribution
    raw = dist.sample_no_postprocessing(logits, k4)
    extras = {"state_extras": {"truncation": jp.zeros((B, T))},
              "policy_extras": {"raw_action": raw, "log_prob": dist.log_prob(logits, raw),
                                "distribution_params": logits,
                                "initial_policy_hidden": jp.broadcast_to(jp.zeros((B, 1, 64)), (B, T, 64))}}
    data = types.Transition(observation=obs, action=dist.postprocess(raw), reward=jax.random.normal(k4, (B, T)),
                            discount=1.0 - done.astype(jp.float32), next_observation=obs, extras=extras)
    return data


def _loss_kw(networks):
    return dict(rnn_ppo_network=networks, entropy_cost=0.005, discounting=0.99, reward_scaling=10.0, gae_lambda=0.95,
                clipping_epsilon=0.1, normalize_advantage=True, vf_coefficient=0.5, activity_cost=0.01,
                activity_derivative_cost=0.1)


def test_ppo_zero_coefficients_unchanged_and_hidden_states_match(built):
    import brax.training.agents.recurrent_ppo.losses as L
    env, _, networks, normalizer, policy, value = built
    data = _ppo_batch(built)
    params = L.RNNPPONetworkParams(policy=policy, value=value)
    orig = L.compute_rnn_ppo_loss
    wrapped = sr.wrap_loss(orig, 0.0, 0.0, 4)
    kw = _loss_kw(networks)
    rng = jax.random.PRNGKey(11)
    (l0, m0), g0 = jax.jit(jax.value_and_grad(lambda p: orig(p, normalizer, data, rng, 0.0, **kw), has_aux=True))(params)
    (l1, m1), g1 = jax.jit(jax.value_and_grad(lambda p: wrapped(p, normalizer, data, rng, 0.0, **kw), has_aux=True))(params)
    assert float(l0) == float(l1)
    for a, b in zip(jax.tree_util.tree_leaves(g0), jax.tree_util.tree_leaves(g1)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    for k in m0:
        assert float(m0[k]) == float(m1[k]), k
    # the recomputed hidden states are brax's: mean(h^2) = activity_loss / activity_cost
    assert float(m1["sus_h2_recomputed"]) == pytest.approx(float(m0["activity_loss"]) / 0.01, rel=1e-6)
    assert float(m1["sus_weight_l2"]) == pytest.approx(float(sr.input_readout_l2(policy)), rel=1e-6)
    assert float(m1["sus_jacobian"]) > 0


def test_ppo_terms_enter_policy_gradient_only(built):
    import brax.training.agents.recurrent_ppo.losses as L
    env, _, networks, normalizer, policy, value = built
    data = _ppo_batch(built)
    params = L.RNNPPONetworkParams(policy=policy, value=value)
    orig, kw, rng = L.compute_rnn_ppo_loss, _loss_kw(networks), jax.random.PRNGKey(11)
    a, g = 0.003, 0.2
    vg = lambda f: jax.jit(jax.value_and_grad(lambda p: f(p, normalizer, data, rng, 0.0, **kw), has_aux=True))(params)
    (l0, m0), g0 = vg(orig)
    (l1, m1), g1 = vg(sr.wrap_loss(orig, a, g, 4))
    assert float(l1) == pytest.approx(float(l0) + a * float(m1["sus_weight_l2"]) + g * float(m1["sus_jacobian"]),
                                      rel=1e-6)
    assert float(m1["sus_weight_l2_loss"]) == pytest.approx(a * float(m1["sus_weight_l2"]))
    # critic: unchanged gradient
    for x, y in zip(jax.tree_util.tree_leaves(g0.value), jax.tree_util.tree_leaves(g1.value)):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    # policy: difference = a grad R_L2 + g grad R_J (R_J with the same probes; recomputed states)
    gl2 = jax.grad(sr.input_readout_l2)(policy)
    gj = jax.grad(lambda pol: sr.ppo_regularizers(params.replace(policy=pol), normalizer, data, rng, networks, 4)[1])(policy)
    for (p, x), y, z, w in zip(jax.tree_util.tree_flatten_with_path(g1.policy)[0], jax.tree_util.tree_leaves(g0.policy),
                               jax.tree_util.tree_leaves(gl2), jax.tree_util.tree_leaves(gj)):
        np.testing.assert_allclose(np.asarray(x) - np.asarray(y), a * np.asarray(z) + g * np.asarray(w),
                                   rtol=1e-4, atol=1e-6, err_msg=keystr(p))
    # the recurrent kernels get R_J's gradient but none from R_L2
    for p, z in jax.tree_util.tree_flatten_with_path(gl2)[0]:
        if "['h" in keystr(p):
            assert np.all(np.asarray(z) == 0), keystr(p)


# ------------------------------------------------------------------------------------------- tiny PPO run
RUN = """
import sys
from pathlib import Path
import rnn_sysid.train_variants as tv
tv.CKPT_ROOT = Path(sys.argv[1])
sys.argv = ["train_variants.py"] + sys.argv[2:]
tv.main()
"""


def test_tiny_ppo_run_logs_terms(tmp_path):
    argv = ["--task", "codol", "--regime", "base", "--entropy-final", "0", "--codol-init", "project", "--seed", "0",
            "--tag", "_tiny", "--total-steps", "262144", "--ppo", "entropy_final=0.001", "num_envs=1024",
            "batch_size=64", "num_evals=3", "--weight-l2-cost", "0.001", "--jacobian-cost", "0.01",
            "--activity-cost", "0.02", "--regime-suffix=-sustest"]
    subprocess.run([sys.executable, "-c", RUN, str(tmp_path)] + argv, check=True, cwd=ROOT)
    run = next((tmp_path / "2link_muscle_mn" / "codol_reach").iterdir())
    assert run.name == "2link_muscle_mn__gru64__codol-ac0.02-sustest__s0_tiny"
    hist = pickle.loads((run / "metrics_history.pkl").read_bytes())
    last = hist[-1]
    print({k: v for k, v in last.items() if k.startswith("training/")})
    for k in ("sus_weight_l2", "sus_jacobian", "sus_weight_l2_loss", "sus_jacobian_loss"):
        assert np.isfinite(last[f"training/{k}"]), k
    assert last["training/sus_jacobian_loss"] == pytest.approx(0.01 * last["training/sus_jacobian"], rel=1e-5)
    assert "eval/episode_reward" in last
