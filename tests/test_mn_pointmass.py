"""JAX point mass (rnn_sysid.mn_pointmass) against MotorNet's torch point mass on open-loop command sequences, and
task 2 on it (CodolPointMassEnv): observation layout, reward by hand, termination, draws, trainer options."""

import json
import pickle
import sys
import tempfile
import types
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import pytest

from rnn_sysid import mn_codol, mn_env, mn_pointmass as pm, train_supervised as ts

MOTORNET = Path(__file__).resolve().parents[2] / "MotorNet"
SCRATCH = Path("scratch/pytest_tmp")


def _import_motornet():
    torch = pytest.importorskip("torch")
    if not (MOTORNET / "motornet" / "effector.py").exists():
        pytest.skip("MotorNet source not found")
    if "gymnasium" not in sys.modules:          # effector.py only uses gymnasium for its seeding helper
        gym, utils, seeding = (types.ModuleType(n) for n in ("gymnasium", "gymnasium.utils", "gymnasium.utils.seeding"))
        seeding.np_random = lambda seed=None: (np.random.default_rng(seed), seed)
        gym.utils, utils.seeding = utils, seeding
        sys.modules.update({"gymnasium": gym, "gymnasium.utils": utils, "gymnasium.utils.seeding": seeding})
    if "motornet" not in sys.modules:
        pkg = types.ModuleType("motornet")
        pkg.__path__ = [str(MOTORNET / "motornet")]
        sys.modules["motornet"] = pkg           # skip motornet/__init__.py (imports the gym environment and plotting)
    return torch


@pytest.fixture(scope="module")
def mn_class():
    """MotorNet's ReluPointMass24 class as shipped (anchors +-2 m), with the paper's mass, force and time constants,
    10 ms control step in 5 Euler ministeps."""
    torch = _import_motornet()
    from motornet.effector import ReluPointMass24
    eff = ReluPointMass24(timestep=0.01, max_isometric_force=1000.0, mass=3.25, n_ministeps=5)
    eff.muscle.tau_activation = torch.tensor(0.01)
    eff.muscle.tau_deactivation = torch.tensor(0.04)
    return torch, eff


@pytest.fixture(scope="module")
def mn_paper():
    """The paper's point mass in MotorNet: ReluPointMass24's construction with the anchors at +-4 m."""
    torch = _import_motornet()
    from motornet.effector import Effector
    from motornet.muscle import ReluMuscle
    from motornet.skeleton import PointMass
    eff = Effector(skeleton=PointMass(space_dim=2, mass=3.25),
                   muscle=ReluMuscle(tau_activation=0.01, tau_deactivation=0.04), timestep=0.01, n_ministeps=5)
    for name, xy in zip(("UpperRight", "UpperLeft", "LowerRight", "LowerLeft"), pm.PAPER.anchors):
        eff.add_muscle(path_fixation_body=[0, 1], path_coordinates=[list(xy), [0, 0]], name=name,
                       max_isometric_force=1000.0)
    return torch, eff


def _t(torch, x):
    return torch.tensor(np.asarray(x), dtype=torch.float32)


def _sequences():
    """Three open-loop runs of 200 steps: (start position, commands [200, 4], hand load [200, 2])."""
    r = np.random.default_rng(2)
    u1 = np.clip(0.1 + 0.05 * np.cumsum(r.normal(0, 0.15, (200, 4)), 0), 0, 1)
    load1 = np.zeros((200, 2))
    u2 = np.clip(0.3 + 0.2 * np.sin(0.05 * np.arange(200)[:, None] + np.arange(4)), 0, 1)
    load2 = np.zeros((200, 2))
    load2[60:70] = [150.0, -80.0]
    u3 = np.zeros((200, 4))
    u3[:, 0] = 0.6                              # upper-right muscle alone: the mass runs into the corner walls
    u3[120:, 3] = 1.0                           # then pulled back toward the lower left
    load3 = np.zeros((200, 2))
    return [((0.1, -0.2), u1, load1), ((-0.5, 0.3), u2, load2), ((0.0, 0.0), u3, load3)]


def _motornet_run(torch, eff, q0, u, load):
    eff.reset(options={"batch_size": 1, "joint_state": _t(torch, np.concatenate([q0, [0, 0]]))[None]})
    ref = []
    for k in range(len(u)):
        eff.step(_t(torch, u[k])[None], endpoint_load=_t(torch, load[k])[None])
        g = eff.states["geometry"][0]
        ref.append(np.concatenate([eff.states["joint"][0].numpy(), eff.states["muscle"][0, 0].numpy(),
                                   g[0].numpy(), g[1].numpy()]))
    return np.array(ref)                        # [T, pos 2, vel 2, act 4, length 4, velocity 4]


def _jax_run(p, q0, u, load):
    def body(s, x):
        s = pm.step(p, s, x[0], x[1])
        length, vel, _ = pm.geometry(p, s.q, s.qd)
        return s, jp.concatenate([s.q, s.qd, s.act, length, vel])
    run = jax.jit(lambda: jax.lax.scan(body, pm.rest_state(p, jp.asarray(q0)),
                                       (jp.asarray(u, jp.float32), jp.asarray(load, jp.float32)))[1])
    return np.asarray(run())


def _compare(ref, out):
    np.testing.assert_allclose(out[:, :2], ref[:, :2], atol=1e-4)          # position (m)
    np.testing.assert_allclose(out[:, 2:4], ref[:, 2:4], atol=1e-3)        # velocity (m/s)
    np.testing.assert_allclose(out[:, 4:8], ref[:, 4:8], atol=1e-5)        # activation
    np.testing.assert_allclose(out[:, 8:12], ref[:, 8:12], atol=1e-4)      # musculotendon length (m)
    np.testing.assert_allclose(out[:, 12:], ref[:, 12:], atol=1e-3)        # lengthening velocity (m/s)


def test_geometry_matches_motornet(mn_paper):
    torch, eff = mn_paper
    r = np.random.default_rng(0)
    q, qd = r.uniform(-1, 1, (200, 2)), r.normal(0, 2.0, (200, 2))
    geom = eff.get_geometry(_t(torch, np.concatenate([q, qd], 1))).numpy()    # (n, 4, 4): length, velocity, moments
    length, vel, moment = jax.vmap(lambda a, b: pm.geometry(pm.PAPER, a, b))(jp.asarray(q), jp.asarray(qd))
    np.testing.assert_allclose(length, geom[:, 0], atol=1e-5)
    np.testing.assert_allclose(vel, geom[:, 1], atol=1e-5)
    np.testing.assert_allclose(moment, geom[:, 2:], atol=1e-6)


def test_trajectories_match_motornet_paper_anchors(mn_paper):
    torch, eff = mn_paper
    for q0, u, load in _sequences():
        ref = _motornet_run(torch, eff, q0, u, load)
        assert np.ptp(ref[:, :2], 0).max() > 0.1                            # the mass moved (m)
        _compare(ref, _jax_run(pm.PAPER, q0, u, load))


def test_trajectories_match_motornet_relupointmass24_class(mn_class):
    """The shipped class (anchors +-2 m) against the port with the same anchors: the port is the class's physics."""
    torch, eff = mn_class
    p = pm.PAPER._replace(anchors=((2.0, 2.0), (-2.0, 2.0), (2.0, -2.0), (-2.0, -2.0)))
    for q0, u, load in _sequences():
        _compare(_motornet_run(torch, eff, q0, u, load), _jax_run(p, q0, u, load))


def test_walls_stop_the_mass():
    """Driven into the upper-right corner, the mass stays inside [-1, 1] m with no velocity into the wall."""
    out = _jax_run(pm.PAPER, (0.0, 0.0), _sequences()[2][1], np.zeros((200, 2)))
    q, qd = out[:, :2], out[:, 2:4]
    assert (np.abs(q) <= 1.0).all() and np.isclose(q[:120], 1.0).any()
    assert (qd[np.isclose(q, 1.0)] <= 0).all()


def test_force_radius():
    assert pm.force_radius_N(pm.PAPER) == pytest.approx(1000.0, rel=1e-3)   # 45 deg: one muscle pulls straight


# ---- task 2 on the point mass ----

@pytest.fixture(scope="module")
def env():
    return pm.CodolPointMassEnv()


def _rollout(env, state0, action_fn, T):
    def body(state, k):
        u = action_fn(k)
        state = env.step(state, u)
        return state, dict(obs=state.obs["state"], reward=state.reward, done=state.done, qpos=state.data.qpos,
                           qvel=state.data.qvel, u=u, held=state.info["held"])
    return jax.lax.scan(body, state0, jp.arange(T))[1]


def _reward_by_hand(info, pos, u):
    T = len(u)
    step = np.arange(1, T + 1)
    obj = np.where((step >= 20)[:, None], np.asarray(info["target_xy"]), np.asarray(info["start_xy"]))
    err = np.asarray(pos, np.float64) - obj
    inside = np.linalg.norm(err, axis=1) < 0.01
    effort = np.sum((np.asarray(u, np.float64) * 0.5) ** 2, 1)               # f_i / ||f|| = 1000 / 2000
    raw = -np.where(inside, 0.0, 1.0) * np.abs(err).sum(1) - np.where(inside, 1.0, 0.03) * effort
    held, terminated, out = 0, False, np.zeros(T)
    for t in range(T):
        out[t] = 0.0 if terminated else raw[t]
        held = held + 1 if (step[t] >= 20 and inside[t]) else 0
        terminated = terminated or held >= 80
    return out


def test_observation_layout(env):
    assert env.observation_size == {"state": 15, "privileged_state": 19} and env.action_size == 4
    assert env.arm.n_ministeps == 5 and env.arm.mass == 3.25 and env._config.episode_length == 500
    s0 = env.reset(jax.random.PRNGKey(3))
    o = np.asarray(s0.obs["state"])
    assert o[0] == 0.0
    np.testing.assert_allclose(o[1:3], s0.info["start_xy"])
    np.testing.assert_allclose(o[3:5], s0.info["start_xy"])
    np.testing.assert_allclose(o[5:7], s0.info["target_xy"])
    d = np.asarray(s0.data.qpos)[None] - np.asarray(pm.PAPER.anchors)
    np.testing.assert_allclose(o[7:11], np.linalg.norm(d, axis=1), rtol=1e-6)
    np.testing.assert_allclose(o[11:15], 0.0)
    out = jax.jit(lambda s: _rollout(env, s, lambda k: jp.array([0.3, 0.0, 0.0, 0.1]), 30))(s0)
    obs = np.asarray(out["obs"])
    assert obs[18, 0] == 0.0 and obs[19, 0] == 1.0                           # go cue at step_count 20
    np.testing.assert_allclose(obs[:, 1:3], out["qpos"], atol=1e-7)
    vel = np.einsum("tk,tmk->tm", np.asarray(out["qvel"], np.float64),
                    (np.asarray(out["qpos"])[:, None] - np.asarray(pm.PAPER.anchors)[None])
                    / np.linalg.norm(np.asarray(out["qpos"])[:, None] - np.asarray(pm.PAPER.anchors)[None], axis=-1,
                                     keepdims=True))
    np.testing.assert_allclose(obs[:, 11:15], vel, atol=1e-5)


def test_reward_by_hand(env):
    s0 = env.reset(jax.random.PRNGKey(11))
    u = lambda k: 0.2 + 0.15 * jp.sin(0.07 * k + jp.arange(4))
    out = jax.jit(lambda s: _rollout(env, s, u, 300))(s0)
    expect = _reward_by_hand(s0.info, out["qpos"], out["u"])
    assert np.abs(expect).max() > 0.01
    np.testing.assert_allclose(np.asarray(out["reward"]), expect, rtol=2e-5, atol=1e-6)


def test_termination_after_800ms_in_target(env):
    s0 = env.reset(jax.random.PRNGKey(4))
    s0 = s0.replace(info={**s0.info, "target_xy": s0.info["start_xy"]})
    u = lambda k: jp.where(k < 100, 0.0, 0.5) * jp.ones(4)
    out = jax.jit(lambda s: _rollout(env, s, u, 150))(s0)
    done, rew = np.asarray(out["done"]), np.asarray(out["reward"])
    assert np.argmax(done > 0) == 98 and done[98:].min() == 1.0 and done[:98].max() == 0.0
    np.testing.assert_array_equal(rew, 0.0)


def test_start_and_target_draws(env):
    states = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(0), 4096))
    for xy in (np.asarray(states.info["start_xy"]), np.asarray(states.info["target_xy"])):
        assert (np.abs(xy) <= 1.0).all() and (xy.max(0) > 0.99).all() and (xy.min(0) < -0.99).all()
    np.testing.assert_array_equal(states.data.qpos, states.info["start_xy"])
    d = np.linalg.norm(np.asarray(states.info["target_xy"] - states.info["start_xy"]), axis=1)
    assert 0.9 < np.median(d) < 1.1


@pytest.fixture(scope="module")
def pm_built():
    env, test_env, networks, config, _ = ts.build(64, 0, 0.01, 0.1, 1.0, task="codol_pm")
    return env, test_env, networks, config, ts.init_params(networks, env, 0)


def test_supervised_gradient_finite(pm_built):
    env, test_env, networks, config, (normalizer, policy, _) = pm_built
    assert config["task"] == pm.TASK
    _, _, _, _, trial_terms = ts.make_trainer(
        env, test_env, networks, T=500, batch=1, lr=1e-3, lr_final=1e-5, updates=10, clip=1.0, activity_cost=0.01,
        activity_derivative_cost=0.1, unroll=5, action_noise=mn_codol.NOISE_STD_PAPER)
    grads = jax.jit(jax.grad(lambda p: trial_terms(p, normalizer, jax.random.PRNGKey(1))[0]))(policy)
    leaves = jax.tree_util.tree_leaves(grads)
    assert all(bool(jp.all(jp.isfinite(g))) for g in leaves)
    assert 0.0 < float(jp.sqrt(sum(jp.sum(g ** 2) for g in leaves))) < 1e6


def test_starting_weights_shared_with_the_arm_where_shapes_allow(pm_built):
    """Same seed: every policy weight whose shape is the same on both bodies is identical (the recurrent weights and
    biases); the input layer (15 vs 19 inputs) and the output layer (4 vs 6 commands) differ in shape."""
    _, _, _, _, (_, policy, _) = pm_built
    arm_env, _, arm_nets, _, _ = ts.build(64, 0, 0.01, 0.1, 1.0, task="codol")
    arm_policy = ts.init_params(arm_nets, arm_env, 0)[1]
    a = {jax.tree_util.keystr(k): np.asarray(v) for k, v in jax.tree_util.tree_flatten_with_path(policy)[0]}
    b = {jax.tree_util.keystr(k): np.asarray(v) for k, v in jax.tree_util.tree_flatten_with_path(arm_policy)[0]}
    assert a.keys() == b.keys()
    same = [k for k in a if a[k].shape == b[k].shape]
    differ = [k for k in a if a[k].shape != b[k].shape]
    print("same shape:", same, "\ndifferent shape:", differ)
    assert differ and same
    for k in same:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)


def test_checkpoint_loads_through_mn_env(pm_built):
    env, _, networks, config, params = pm_built
    SCRATCH.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=SCRATCH))
    (tmp / "config.json").write_text(json.dumps(config, default=str))
    with open(tmp / "params_final.pkl", "wb") as f:
        pickle.dump(jax.device_get(params), f)
    (normalizer, policy, _), nets, test_env, _ = mn_env.load_checkpoint(tmp)
    assert isinstance(test_env, pm.CodolPointMassEnv)
    out = jax.jit(lambda k: ts.make_episode(test_env, nets, 50, remat=False)(normalizer, policy, k))(
        jax.random.PRNGKey(0))
    assert out["u"].shape == (50, 4) and bool(jp.all(jp.isfinite(out["u"])))


def test_rl_config(monkeypatch):
    from motor_task_alignment import train as mta_train
    from rnn_sysid import train_variants as tv
    seen = {}
    monkeypatch.setattr(mta_train.env_module, "ReachingEnv", mta_train.env_module.ReachingEnv)
    monkeypatch.setattr(mta_train, "training_wrapper", mta_train.training_wrapper)
    monkeypatch.setattr(mta_train, "main", lambda cfg: seen.setdefault("cfg", cfg))
    monkeypatch.setattr(sys, "argv", ["tv", "--task", "codol_pm", "--regime", "base", "--seed", "2", "--tag", "_x"])
    tv.main()
    cfg = seen["cfg"]
    assert cfg.task == pm.TASK and cfg.run_name == "2link_muscle_mn__gru64__codolpm__s2_x"
    env = mta_train.env_module.ReachingEnv(body_model=tv.BODY, task=pm.TASK, config_overrides={})
    assert isinstance(env, pm.CodolPointMassEnv)
    assert json.loads(cfg.study_meta)["task"] == pm.TASK
