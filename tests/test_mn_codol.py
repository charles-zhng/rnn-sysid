"""Codol et al. random-reach task on the JAX MotorNet arm (rnn_sysid.mn_codol) and the trainers' task option:
observation layout, reward against a hand computation, termination, start/target draws, held action noise,
a finite supervised gradient, and the existing task unchanged when the option is not given."""

import importlib.util
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import pytest

from rnn_sysid import mn_arm, mn_codol, train_supervised as ts

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "tests" / "data" / "center_out_reference.npz"


@pytest.fixture(scope="module")
def env():
    return mn_codol.CodolReachEnv()


def _rollout(env, state0, action_fn, T):
    """Per-step logs; index k = after step k+1 (step_count k+1)."""
    def body(state, k):
        u = action_fn(k)
        state = env.step(state, u)
        return state, dict(obs=state.obs["state"], priv=state.obs["privileged_state"], reward=state.reward,
                           done=state.done, qpos=state.data.qpos, qvel=state.data.qvel, u=u,
                           success=state.metrics["success"], held=state.info["held"])
    return jax.lax.scan(body, state0, jp.arange(T))[1]


def _fk(arm, q):
    q = np.asarray(q, np.float64)
    return np.stack([arm.l1 * np.cos(q[..., 0]) + arm.l2 * np.cos(q[..., 0] + q[..., 1]),
                     arm.l1 * np.sin(q[..., 0]) + arm.l2 * np.sin(q[..., 0] + q[..., 1])], -1)


def _geometry(arm, q, qd):
    """Musculotendon length and lengthening velocity, numpy float64 (MotorNet's polynomials)."""
    qp = (np.asarray(q, np.float64) - np.asarray(arm.a3))[..., :, None]
    a1, a2 = np.asarray(arm.a1), np.asarray(arm.a2)
    length = np.sum((a1 + a2 * qp) * qp, -2) + np.asarray(arm.a0)
    moment = 2 * a2 * qp + a1
    return length, np.einsum("...j,...jm->...m", np.asarray(qd, np.float64), moment)


def test_arm_has_paper_muscle_settings(env):
    assert env.arm.passive == 0.0 and env.arm.lmin == 0.3 and env.arm.lmax == 1.8
    assert env.arm.dt == 0.01 and env.arm.n_ministeps == 5
    assert env._config.episode_length == 500 and env.action_size == 6


def test_observation_layout(env):
    assert env.observation_size == {"state": 19, "privileged_state": 23}
    s0 = env.reset(jax.random.PRNGKey(3))
    obs, priv = np.asarray(s0.obs["state"]), np.asarray(s0.obs["privileged_state"])
    assert obs.shape == (19,) and priv.shape == (23,)
    arm, info = env.arm, s0.info
    hand0 = _fk(arm, s0.data.qpos)
    assert obs[0] == 0.0                                                      # go cue off at reset
    np.testing.assert_allclose(obs[1:3], hand0, atol=1e-6)                    # hand (m)
    np.testing.assert_allclose(obs[3:5], hand0, atol=1e-6)                    # start = hand at reset
    np.testing.assert_allclose(obs[3:5], info["start_xy"], atol=0)
    np.testing.assert_allclose(obs[5:7], info["target_xy"], atol=0)
    length, _ = _geometry(arm, s0.data.qpos, np.zeros(2))
    np.testing.assert_allclose(obs[7:13], (length - np.asarray(arm.l0_se)) / np.asarray(arm.l0_ce), rtol=1e-5)
    np.testing.assert_array_equal(obs[13:19], 0.0)                            # at rest
    np.testing.assert_allclose(priv[:19], obs)
    np.testing.assert_allclose(priv[19:21], hand0 - hand0, atol=1e-6)         # objective = start before go
    np.testing.assert_array_equal(priv[21:], [0.0, 0.0])

    u = lambda k: 0.15 + 0.1 * jp.sin(0.1 * k + jp.arange(6))
    out = jax.jit(lambda s: _rollout(env, s, u, 60))(s0)
    go = np.asarray(out["obs"][:, 0])
    assert go[:19].max() == 0.0 and go[19:].min() == 1.0                      # on from step 20 (200 ms)
    k = 40
    q, qd = np.asarray(out["qpos"][k]), np.asarray(out["qvel"][k])
    length, velocity = _geometry(arm, q, qd)
    np.testing.assert_allclose(out["obs"][k, 1:3], _fk(arm, q), atol=1e-6)
    np.testing.assert_allclose(out["obs"][k, 3:7], obs[3:7], atol=0)          # start and target constant
    np.testing.assert_allclose(out["obs"][k, 7:13], (length - np.asarray(arm.l0_se)) / np.asarray(arm.l0_ce),
                               rtol=1e-5)
    np.testing.assert_allclose(out["obs"][k, 13:19], velocity / arm.vmax, rtol=1e-4, atol=1e-6)
    assert float(np.abs(velocity).max()) > 1e-3                                # the arm moves
    np.testing.assert_allclose(out["priv"][k, 19:21], np.asarray(info["target_xy"]) - _fk(arm, q), atol=1e-6)
    np.testing.assert_allclose(out["priv"][k, 22], (k + 1) / 500, rtol=1e-6)


def _reward_by_hand(env, info, qpos, u):
    """numpy float64: R_t = -g_pos ||x - x*||_1 - g_ctrl sum_i (u_i f_i / ||f||)^2, zero after termination."""
    arm = env.arm
    T = len(u)
    hand = _fk(arm, qpos)
    step = np.arange(1, T + 1)
    obj = np.where((step >= 20)[:, None], np.asarray(info["target_xy"]), np.asarray(info["start_xy"]))
    err = hand - obj
    inside = np.linalg.norm(err, axis=1) < 0.01
    f = np.asarray(arm.f0, np.float64)
    effort = np.sum((np.asarray(u, np.float64) * f / np.linalg.norm(f)) ** 2, 1)
    raw = -np.where(inside, 0.0, 1.0) * np.abs(err).sum(1) - np.where(inside, 1.0, 0.03) * effort
    held, terminated, out = 0, False, np.zeros(T)
    for t in range(T):
        out[t] = 0.0 if terminated else raw[t]
        held = held + 1 if (step[t] >= 20 and inside[t]) else 0
        terminated = terminated or held >= 80
    return out


def test_reward_equals_minus_loss_by_hand(env):
    s0 = env.reset(jax.random.PRNGKey(11))
    u = lambda k: 0.2 + 0.15 * jp.sin(0.07 * k + jp.arange(6))
    out = jax.jit(lambda s: _rollout(env, s, u, 300))(s0)
    expect = _reward_by_hand(env, s0.info, out["qpos"], out["u"])
    assert np.abs(expect).max() > 0.01
    np.testing.assert_allclose(np.asarray(out["reward"]), expect, rtol=2e-5, atol=1e-7)
    assert float(out["done"].max()) == 0.0


def test_termination_after_800ms_in_target(env):
    """Target = start, arm at rest with zero command: inside from the go cue (step 20), so the trial ends after
    step 99; afterwards the reward is 0 although the (now non-zero) command costs effort."""
    s0 = env.reset(jax.random.PRNGKey(4))
    s0 = s0.replace(info={**s0.info, "target_xy": s0.info["start_xy"]})
    u = lambda k: jp.where(k < 100, 0.0, 0.5) * jp.ones(6)
    out = jax.jit(lambda s: _rollout(env, s, u, 150))(s0)
    done, rew = np.asarray(out["done"]), np.asarray(out["reward"])
    assert np.argmax(done > 0) == 98 and done[98:].min() == 1.0 and done[:98].max() == 0.0   # step_count 99
    np.testing.assert_array_equal(np.asarray(out["success"])[98:], 1.0)
    np.testing.assert_array_equal(rew, 0.0)
    np.testing.assert_array_equal(np.asarray(out["held"])[19:99], np.arange(1, 81))
    np.testing.assert_allclose(rew, _reward_by_hand(env, s0.info, out["qpos"], out["u"]), atol=1e-7)
    # the same commands without the termination mask cost effort after step 100
    raw = jax.vmap(lambda q, a: env.task_reward(s0.data.replace(qpos=q), a, {**s0.info, "step_count": 120}))(
        out["qpos"][100:], out["u"][100:])
    assert float(jp.min(-raw)) > 0.0


def test_mta_training_wrapper_resets_ended_trials(env):
    """Through MTA's training wrapper (brax episode + full auto-reset), as recurrent PPO runs it: a trial whose start
    equals its target ends at step 99 and the wrapper starts a new trial at the next step."""
    from motor_task_alignment import train as mta_train
    wrapped = mta_train.training_wrapper(env, episode_length=500)
    s = wrapped.reset(jax.random.split(jax.random.PRNGKey(0), 2))
    s = s.replace(info={**s.info, "target_xy": s.info["start_xy"]})
    step = jax.jit(wrapped.step)
    done, steps = [], []
    for _ in range(101):
        s = step(s, jp.zeros((2, 6)))
        done.append(np.asarray(s.done))
        steps.append(np.asarray(s.info["step_count"]))
    done, steps = np.stack(done), np.stack(steps)
    assert np.argmax(done[:, 0] > 0) == 98 and done[:98].max() == 0.0
    assert steps[98, 0] == 0 and steps[99, 0] == 1                              # new trial after the end


def test_start_and_target_draws_in_workspace(env):
    states = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(0), 4096))
    arm = env.arm
    q = np.asarray(states.data.qpos)
    lo, hi = np.asarray(arm.q_lo), np.asarray(arm.q_hi)
    assert (q >= lo).all() and (q <= hi).all()
    span = (q.max(0) - q.min(0)) / (hi - lo)
    assert (span > 0.99).all()                                                 # uniform over the joint range
    np.testing.assert_allclose(states.info["start_xy"], _fk(arm, q), atol=1e-6)
    for xy in (np.asarray(states.info["start_xy"], np.float64), np.asarray(states.info["target_xy"], np.float64)):
        # inverse kinematics in float64 (elbow flexed); near a straight elbow the angles are ill-conditioned, hence
        # the 5 mrad tolerance on the joint limits
        c = np.clip((np.sum(xy ** 2, 1) - arm.l1 ** 2 - arm.l2 ** 2) / (2 * arm.l1 * arm.l2), -1, 1)
        elbow = np.arccos(c)
        shoulder = np.arctan2(xy[:, 1], xy[:, 0]) - np.arctan2(arm.l2 * np.sin(elbow), arm.l1 + arm.l2 * np.cos(elbow))
        shoulder = np.mod(shoulder + np.pi / 2, 2 * np.pi) - np.pi / 2          # arctan2 wraps at 180 deg
        qi = np.stack([shoulder, elbow], 1)
        assert (qi >= lo - 5e-3).all() and (qi <= hi + 5e-3).all()            # reachable within the joint limits
        np.testing.assert_allclose(_fk(arm, qi), xy, atol=1e-5)
    d = np.linalg.norm(np.asarray(states.info["target_xy"] - states.info["start_xy"]), axis=1)
    assert 0.1 < np.median(d) < 0.6 and (d < 0.01).mean() < 0.01


def test_held_noise():
    eps = np.asarray(mn_codol.held_noise(jax.random.PRNGKey(2), 500, 6, 0.5))
    change = np.flatnonzero(np.any(np.diff(eps, axis=0) != 0, axis=1)) + 1
    seg = np.diff(np.concatenate([[0], change]))
    assert ((seg >= 16) & (seg <= 24)).all() and 20 <= len(change) <= 32
    big = np.asarray(mn_codol.held_noise(jax.random.PRNGKey(3), 20000, 6, 0.5))[::20]
    assert abs(big.std() - 0.5) < 0.03
    assert abs(mn_codol.NOISE_STD_PAPER ** 2 - 6.69e-4) < 1e-6 and mn_codol.NOISE_STD_RL ** 2 == pytest.approx(0.1)


@pytest.fixture(scope="module")
def codol_built():
    env, test_env, networks, config, _ = ts.build(64, 0, 0.01, 0.1, 1.0, task="codol")
    return env, test_env, networks, config, ts.init_params(networks, env, 0)


def test_trainer_loss_is_minus_mean_reward_plus_activity(codol_built):
    env, test_env, networks, _, (normalizer, policy, _) = codol_built
    key = jax.random.PRNGKey(7)
    _, _, _, _, trial_terms = ts.make_trainer(
        env, test_env, networks, T=200, batch=1, lr=1e-3, lr_final=1e-5, updates=10, clip=1.0, activity_cost=0.01,
        activity_derivative_cost=0.1, action_noise=mn_codol.NOISE_STD_PAPER)
    loss, _ = jax.jit(trial_terms)(policy, normalizer, key)
    out = jax.jit(ts.make_episode(env, networks, 200, remat=False, action_noise=mn_codol.NOISE_STD_PAPER))(
        normalizer, policy, key)
    h = np.asarray(out["h"], np.float64)
    hand = -np.mean(out["reward"]) + 0.01 * np.mean(h ** 2) + 0.1 * np.mean(np.diff(h, axis=0) ** 2)
    np.testing.assert_allclose(float(loss), hand, rtol=1e-5)
    # the command is the noisy, clipped one: compare with the deterministic episode
    det = jax.jit(ts.make_episode(env, networks, 200, remat=False))(normalizer, policy, key)
    du = np.asarray(out["u"] - det["u"])
    assert 0.0 < np.abs(du[:16]).max() and np.all(np.asarray(out["u"]) >= 0) and np.all(np.asarray(out["u"]) <= 1)


@pytest.mark.parametrize("noise", [mn_codol.NOISE_STD_PAPER, mn_codol.NOISE_STD_RL])
def test_supervised_gradient_finite(codol_built, noise):
    env, test_env, networks, _, (normalizer, policy, _) = codol_built
    assert networks.policy_network.init(jax.random.PRNGKey(0))  # 19-input network builds
    _, _, _, _, trial_terms = ts.make_trainer(
        env, test_env, networks, T=500, batch=1, lr=1e-3, lr_final=1e-5, updates=10, clip=1.0, activity_cost=0.01,
        activity_derivative_cost=0.1, unroll=5, action_noise=noise)
    grads = jax.jit(jax.grad(lambda p: trial_terms(p, normalizer, jax.random.PRNGKey(1))[0]))(policy)
    leaves = jax.tree_util.tree_leaves(grads)
    assert all(bool(jp.all(jp.isfinite(g))) for g in leaves)
    assert 0.0 < float(jp.sqrt(sum(jp.sum(g ** 2) for g in leaves))) < 1e6


def _reference_module():
    spec = importlib.util.spec_from_file_location("codol_ref", ROOT / "scripts" / "codol_center_out_reference.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_existing_task_supervised_unchanged():
    """train_center_out episodes (deterministic and with command noise) and two trainer updates give the numbers
    recorded before the Codol option existed (tests/data/center_out_reference.npz, 2026-11-23, CPU)."""
    ref = np.load(REF)
    new = _reference_module().supervised_numbers()
    for k, v in new.items():
        np.testing.assert_array_equal(v, ref[k], err_msg=k)


def test_existing_task_rl_config_unchanged():
    ref = np.load(REF)
    cfg, env_cls, obs_size = _reference_module().rl_config()
    assert json.dumps(cfg, sort_keys=True) == str(ref["rl_config_json"])
    assert env_cls == str(ref["rl_env_class"]) and json.dumps(obs_size, sort_keys=True) == str(ref["rl_obs_size"])


def test_rl_codol_config(monkeypatch):
    from motor_task_alignment import train as mta_train
    from rnn_sysid import train_variants as tv
    seen = {}
    # train_variants.main swaps MTA's env class and training wrapper; monkeypatch restores them afterwards
    monkeypatch.setattr(mta_train.env_module, "ReachingEnv", mta_train.env_module.ReachingEnv)
    monkeypatch.setattr(mta_train, "training_wrapper", mta_train.training_wrapper)
    monkeypatch.setattr(mta_train, "main", lambda cfg: seen.setdefault("cfg", cfg))
    monkeypatch.setattr(sys, "argv", ["tv", "--task", "codol", "--regime", "base", "--seed", "2", "--tag", "_x"])
    tv.main()
    cfg = seen["cfg"]
    assert cfg.task == mn_codol.TASK and cfg.run_name == "2link_muscle_mn__gru64__codol__s2_x"
    assert cfg.env.inside_bonus_weight is None
    env = mta_train.env_module.ReachingEnv(body_model=tv.BODY, task=mn_codol.TASK, config_overrides={})
    assert isinstance(env, mn_codol.CodolReachEnv)
    assert json.loads(cfg.study_meta)["task"] == mn_codol.TASK
    monkeypatch.setattr(sys, "argv", ["tv", "--task", "codol", "--regime", "base", "--critic-info"])
    with pytest.raises(SystemExit):
        tv.main()


# ---- the paper's initialization (--codol-init paper) ----

REF_CODOL = ROOT / "tests" / "data" / "codol_default_reference.npz"


def _codol_reference_module():
    spec = importlib.util.spec_from_file_location("codol_ref2", ROOT / "scripts" / "codol_default_reference.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_codol_default_unchanged():
    """Codol task, default (project) initialization: starting weights, two supervised updates and the RL config
    equal the numbers recorded before --codol-init existed (tests/data/codol_default_reference.npz)."""
    ref = np.load(REF_CODOL)
    mod = _codol_reference_module()
    for k, v in mod.supervised_numbers().items():
        np.testing.assert_array_equal(v, ref[k], err_msg=k)
    assert json.dumps(mod.rl_config(), sort_keys=True) == str(ref["rl_config_json"])


def _check_paper_init(policy):
    leaves = jax.tree_util.tree_flatten_with_path(policy)[0]
    n_kernel = 0
    for path, x in leaves:
        name, x = jax.tree_util.keystr(path), np.asarray(x)
        if name.endswith("['bias']"):
            if "mean_layer" in name:
                np.testing.assert_array_equal(x[:6], -10.0)       # all six command biases
                np.testing.assert_array_equal(x[6:], 0.0)         # noise-scale half untouched
            else:
                np.testing.assert_array_equal(x, 0.0, err_msg=name)
        elif name.endswith("['kernel']") and x.ndim == 2:
            k = x[:, :6] if "mean_layer" in name else x
            np.testing.assert_allclose(np.linalg.svd(k, compute_uv=False), 2.0, rtol=1e-4, err_msg=name)
            n_kernel += 1
    assert n_kernel >= 3                                           # input, recurrent and output kernels


def test_paper_init_supervised():
    env, _, nets_paper, config, _ = ts.build(64, 0, 0.01, 0.1, 1.0, task="codol", paper_init=True)
    assert config["ppo_kwargs"]["recurrent_gain"] == 2.0 and config["ppo_kwargs"]["output_bias_init"] == -10.0
    _, policy, _ = ts.init_params(nets_paper, env, 0)
    _check_paper_init(policy)
    # the project initialization has recurrent gain 1 and command biases 0
    nets_proj = ts.build(64, 0, 0.01, 0.1, 1.0, task="codol")[2]
    _, proj, _ = ts.init_params(nets_proj, env, 0)
    svals = [np.linalg.svd(np.asarray(x), compute_uv=False) for p, x in jax.tree_util.tree_flatten_with_path(proj)[0]
             if jax.tree_util.keystr(p).endswith("['kernel']") and np.ndim(x) == 2]
    assert any(np.allclose(s, 1.0, rtol=1e-4) for s in svals)
    # why paper_init_networks is needed: MTA's output_bias_init alone sets 3 of the 6 command biases
    from motor_task_alignment import rollout as mta_rollout
    raw = mta_rollout.create_networks(config, env).policy_network.init(jax.random.PRNGKey(0))
    bias = [np.asarray(x) for p, x in jax.tree_util.tree_flatten_with_path(raw)[0]
            if "mean_layer" in jax.tree_util.keystr(p) and jax.tree_util.keystr(p).endswith("['bias']")][0]
    np.testing.assert_array_equal(bias[:6], [-10, -10, -10, 0, 0, 0])
    # same parameter layout, so load_checkpoint (which rebuilds the network without the wrapper) reads these weights
    assert jax.tree_util.tree_structure(raw) == jax.tree_util.tree_structure(policy)


def test_paper_init_rl(monkeypatch):
    from motor_task_alignment import train as mta_train
    from rnn_sysid import train_variants as tv
    seen = {}
    monkeypatch.setattr(mta_train.env_module, "ReachingEnv", mta_train.env_module.ReachingEnv)
    monkeypatch.setattr(mta_train, "training_wrapper", mta_train.training_wrapper)
    monkeypatch.setattr(mta_train, "make_network_factory", mta_train.make_network_factory)
    monkeypatch.setattr(mta_train, "main", lambda cfg: seen.setdefault("cfg", cfg))
    monkeypatch.setattr(sys, "argv", ["tv", "--task", "codol", "--codol-init", "paper", "--regime", "base",
                                      "--seed", "1", "--tag", "_x"])
    tv.main()
    cfg = seen["cfg"]
    assert cfg.run_name == "2link_muscle_mn__gru64__codol-pinit__s1_x"
    assert cfg.ppo.recurrent_gain == 2.0 and cfg.ppo.output_bias_init == -10.0 and cfg.ppo.orthogonal_gain == 2.0
    # the factory MTA's trainer builds (same arguments as train.py) now gives the paper's starting weights
    factory = mta_train.make_network_factory(
        policy_rnn_hidden_size=64, value_hidden_layer_sizes=(256, 256), cell_type="gru",
        distribution_type="sigmoid_normal", orthogonal_gain=2.0, output_bias_init=-10.0, recurrent_gain=2.0)
    nets = factory({"state": 19, "privileged_state": 23}, 6)
    _check_paper_init(nets.policy_network.init(jax.random.PRNGKey(3)))
    monkeypatch.setattr(sys, "argv", ["tv", "--codol-init", "paper", "--regime", "base"])
    with pytest.raises(SystemExit):
        tv.main()


def test_codol_command_noise(codol_built):
    """--command-noise on the Codol task: u = sigmoid(mean + s * eps) redrawn every step; finite gradient."""
    env, test_env, networks, _, (normalizer, policy, _) = codol_built
    key = jax.random.PRNGKey(5)
    ep = jax.jit(ts.make_episode(env, networks, 100, remat=False, command_noise=0.4))
    out, det = ep(normalizer, policy, key), jax.jit(ts.make_episode(env, networks, 100, remat=False))(
        normalizer, policy, key)
    du = np.asarray(out["u"] - det["u"])
    assert (np.abs(du) > 0).mean() > 0.99 and (np.diff(du, axis=0) != 0).mean() > 0.99    # new noise every step
    _, _, _, _, trial_terms = ts.make_trainer(
        env, test_env, networks, T=100, batch=1, lr=1e-3, lr_final=1e-5, updates=10, clip=1.0, activity_cost=0.01,
        activity_derivative_cost=0.1, command_noise=0.4)
    grads = jax.jit(jax.grad(lambda p: trial_terms(p, normalizer, key)[0]))(policy)
    assert all(bool(jp.all(jp.isfinite(g))) for g in jax.tree_util.tree_leaves(grads))
