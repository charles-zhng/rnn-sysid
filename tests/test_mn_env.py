"""MTA's reach tasks on the JAX MotorNet arm (rnn_sysid.mn_env): shapes, jit/vmap rollouts, cue timing, hand
position, hand force, MTA's training wrapper, and the highfb disturbance wrapper."""

import jax
import jax.numpy as jp
import numpy as np
import pytest

from rnn_sysid import mn_arm, mn_env
from rnn_sysid.train_variants import DisturbanceEnv

T = 300


@pytest.fixture(scope="module")
def envs():
    return {task: mn_env.MotorNetReachingEnv(task) for task in ("train_center_out", "test_center_out")}


def _rollout(env, key, action_fn, T=T):
    """obs/reward/data of one trial: index 0 is the reset state, index k the state after k steps."""
    def body(state, k):
        state = env.step(state, action_fn(k))
        return state, (state.obs["state"], state.reward, state.data.qpos, state.data.qvel, state.done)

    state0 = env.reset(key)
    _, (obs, rew, qpos, qvel, done) = jax.lax.scan(body, state0, jp.arange(T))
    cat = lambda a, b: jp.concatenate([a[None], b], 0)
    return dict(obs=cat(state0.obs["state"], obs), reward=rew, qpos=cat(state0.data.qpos, qpos),
                qvel=cat(state0.data.qvel, qvel), done=done, info0=state0.info)


def test_sizes(envs):
    for env in envs.values():
        assert env.observation_size == {"state": 8, "privileged_state": 12}
        assert env.action_size == 6
        state = env.reset(jax.random.PRNGKey(0))
        assert state.obs["state"].shape == (8,) and state.obs["privileged_state"].shape == (12,)


@pytest.mark.parametrize("task", ["train_center_out", "test_center_out"])
def test_jit_vmap_episode_is_finite(envs, task):
    env = envs[task]
    keys = jax.random.split(jax.random.PRNGKey(1), 16)
    u = lambda k: 0.2 + 0.15 * jp.sin(0.05 * k + jp.arange(6))
    out = jax.jit(jax.vmap(lambda key: _rollout(env, key, u)))(keys)
    for name in ("obs", "reward", "qpos", "qvel"):
        assert bool(jp.all(jp.isfinite(out[name]))), name
    assert float(jp.max(out["done"])) == 0.0
    assert float(jp.ptp(out["qpos"])) > 0.05                    # the arm moves under this command


def test_test_task_cue_timing(envs):
    """test_center_out: the target appears at step 50 and the go cue at step 100 (obs after k steps)."""
    env = envs["test_center_out"]
    out = jax.jit(lambda key: _rollout(env, key, lambda k: jp.zeros(6)))(jax.random.PRNGKey(2))
    go = np.asarray(out["obs"][:, 7])
    assert np.argmax(go > 0.5) == 100 and go[:100].max() == 0.0 and go[100:].min() == 1.0
    # displayed target - hand: jumps by the reach vector (10 cm scale) when the target appears
    jumps = np.linalg.norm(np.diff(np.asarray(out["obs"][:, 4:6]), axis=0), axis=1)
    assert np.argmax(jumps) + 1 == 50 and jumps.max() > 0.05
    assert np.sort(jumps)[-2] < 0.02                            # no other jump of that size


def test_hand_position_with_zero_command_matches_mn_arm(envs):
    """With zero command, target - hand in the obs equals displayed target - mn_arm.hand(q) at every step."""
    env = envs["test_center_out"]
    out = jax.jit(lambda key: _rollout(env, key, lambda k: jp.zeros(6)))(jax.random.PRNGKey(3))
    info = out["info0"]
    hand = jax.vmap(lambda q: mn_arm.hand(env.arm, q, jp.zeros(2))[0])(out["qpos"])
    steps = np.arange(T + 1)
    displayed = np.where((steps >= 50)[:, None], np.asarray(info["final_target_xy"][:2]),
                         np.asarray(info["start_xy"][:2]))
    np.testing.assert_allclose(np.asarray(out["obs"][:, 4:6]), displayed - np.asarray(hand), atol=1e-6)
    np.testing.assert_allclose(np.asarray(out["obs"][:, 6]), 0.0)                       # z component
    np.testing.assert_allclose(np.asarray(out["obs"][:, 0:2]), np.asarray(out["qpos"]), atol=0)
    np.testing.assert_allclose(np.asarray(out["obs"][:, 2:4]), np.asarray(out["qvel"]), atol=0)
    # the start is the MTA home posture
    np.testing.assert_allclose(np.asarray(out["qpos"][0]), np.deg2rad([60.0, 90.0]), atol=1e-6)


@pytest.mark.parametrize("angle_deg", [0, 90, 180, 270, 45])
def test_hand_force_moves_the_hand_along_the_force(envs, angle_deg):
    """A force written to data.hand_force displaces the hand (relative to the unforced run) along the force."""
    env = envs["test_center_out"]
    f = 10.0 * np.array([np.cos(np.deg2rad(angle_deg)), np.sin(np.deg2rad(angle_deg))])

    def run(force):
        state = env.reset(jax.random.PRNGKey(4))
        state = state.replace(data=state.data.replace(hand_force=jp.asarray(force, jp.float32)))
        for _ in range(5):
            state = env.step(state, jp.zeros(6))
        return mn_arm.hand(env.arm, state.data.qpos, state.data.qvel)[0]

    dx = np.asarray(jax.jit(run)(f) - jax.jit(run)(np.zeros(2)))
    assert np.linalg.norm(dx) > 1e-4
    assert dx @ f / (np.linalg.norm(dx) * np.linalg.norm(f)) > 0.3


def test_training_wrapper_resets_with_new_conditions(envs):
    """MTA's training_wrapper (vmap, episode, full auto-reset) on the env: reset/step under jit, auto-reset at
    the end of the 300-step episode draws new trial conditions."""
    from motor_task_alignment import train as mta_train
    env = mta_train.training_wrapper(mn_env.MotorNetReachingEnv("train_center_out"), episode_length=T)
    n = 32
    state = jax.jit(env.reset)(jax.random.split(jax.random.PRNGKey(5), n))
    assert state.obs["state"].shape == (n, 8)
    step = jax.jit(env.step)
    before = {k: np.asarray(state.info[k]) for k in ("go_step", "tg_step", "angle_index", "is_catch")}
    a = jp.full((n, 6), 0.1)
    dones = []
    for t in range(T):
        state = step(state, a)
        dones.append(np.asarray(state.done))
        if t == T - 2:
            assert np.all(np.asarray(state.info["step_count"]) == T - 1)
    dones = np.array(dones)
    assert dones[:-1].max() == 0 and np.all(dones[-1] == 1)               # done exactly at step 300
    assert np.all(np.asarray(state.info["step_count"]) == 0)              # info was reset
    after = {k: np.asarray(state.info[k]) for k in before}
    assert any(np.any(after[k] != before[k]) for k in before)
    assert np.mean(after["go_step"] != before["go_step"]) > 0.5
    np.testing.assert_allclose(np.asarray(state.data.qpos), np.tile(np.deg2rad([60.0, 90.0]), (n, 1)), atol=1e-6)
    assert bool(jp.all(jp.isfinite(state.obs["state"])))
    state = step(state, a)                                                # stepping continues after the reset
    assert np.all(np.asarray(state.info["step_count"]) == 1)


def test_highfb_disturbance_pushes_on_some_steps(envs):
    env = DisturbanceEnv(envs["train_center_out"], "highfb", mn_env.force_radius_N(mn_arm.Arm()))

    def run(key):
        def body(state, _):
            state = env.step(state, jp.full(6, 0.1))
            return state, state.data.hand_force
        return jax.lax.scan(body, env.reset(key), None, length=T)[1]

    forces = np.asarray(jax.jit(jax.vmap(run))(jax.random.split(jax.random.PRNGKey(6), 8)))     # (8, T, 2)
    on = np.linalg.norm(forces, axis=-1) > 0
    assert 0.02 < on.mean() < 0.5
    assert np.all(np.linalg.norm(forces, axis=-1) <= 0.5 * env.force_radius + 1e-4)
    assert len({tuple(np.round(f, 4)) for f in forces[on]}) > 3          # different pulses


def test_force_radius_is_positive():
    r = mn_env.force_radius_N(mn_arm.Arm())
    assert 1.0 < r < 1000.0


# ---- varbody: per-episode body draws (mn_env.BodyVariationEnv) ----

def test_body_draws_within_range_and_differ_between_episodes(envs):
    env = mn_env.BodyVariationEnv(envs["train_center_out"])
    bodies = jax.jit(jax.vmap(lambda k: env.reset(k).info["body"]))(jax.random.split(jax.random.PRNGKey(7), 512))
    s, d, f = (np.asarray(bodies[k]) for k in ("inertia_scale", "damping", "f0_scale"))
    assert s.shape == (512,) and d.shape == (512,) and f.shape == (512, 6)
    lo, hi = mn_env.VARBODY_INERTIA_SCALE
    assert s.min() >= lo and s.max() <= hi and s.min() < 0.55 and s.max() > 1.8
    assert d.min() >= 0.0 and d.max() <= 0.3 and d.max() - d.min() > 0.25
    lo, hi = mn_env.VARBODY_F0_SCALE
    assert f.min() >= lo - 1e-6 and f.max() <= hi + 1e-6
    # log-uniform: the median of log(s) is near the middle of the log range
    assert abs(np.median(np.log(s))) < 0.15
    # independent per muscle and per episode
    assert np.all(np.std(f, axis=0) > 0.15) and abs(np.corrcoef(f[:, 0], f[:, 1])[0, 1]) < 0.15
    assert len(np.unique(np.round(s, 6))) == 512


def test_training_wrapper_draws_a_new_body_each_episode():
    from motor_task_alignment import train as mta_train
    env = mta_train.training_wrapper(mn_env.BodyVariationEnv(mn_env.MotorNetReachingEnv("train_center_out")),
                                     episode_length=T)
    n = 8
    state = jax.jit(env.reset)(jax.random.split(jax.random.PRNGKey(8), n))
    before = np.asarray(state.info["body"]["inertia_scale"])
    step = jax.jit(env.step)
    a = jp.full((n, 6), 0.1)
    for t in range(T):
        state = step(state, a)
        if t < T - 1:   # the body stays fixed within an episode
            np.testing.assert_array_equal(np.asarray(state.info["body"]["inertia_scale"]), before)
    after = np.asarray(state.info["body"]["inertia_scale"])
    assert np.all(after != before)


def _hand_path(env, state, u, n):
    def body(st, _):
        st = env.step(st, u)
        return st, mn_arm.hand(env.arm, st.data.qpos, st.data.qvel)[0]
    return jax.lax.scan(body, state, None, length=n)[1]


def test_unit_body_gives_the_nominal_trajectory(envs):
    env = envs["test_center_out"]
    unit = {"inertia_scale": jp.float32(1.0), "damping": jp.float32(0.0), "f0_scale": jp.ones(6)}
    u = jp.array([0.3, 0.05, 0.2, 0.1, 0.4, 0.0])

    def run(with_body):
        st = env.reset(jax.random.PRNGKey(9))
        if with_body:
            st = st.replace(info={**st.info, "body": unit})
        return _hand_path(env, st, u, 100)

    nominal, unit_path = jax.jit(lambda: run(False))(), jax.jit(lambda: run(True))()
    assert float(jp.max(jp.abs(nominal - nominal[0]))) > 0.01         # the arm moves
    # 1e-5 m: the nominal arm's Python-float parameter products are folded in float64 at trace time, the drawn
    # body's in float32
    np.testing.assert_allclose(np.asarray(unit_path), np.asarray(nominal), atol=1e-5)


def test_heavier_body_moves_less_under_the_same_commands(envs):
    env = envs["test_center_out"]
    u = jp.array([0.3, 0.05, 0.2, 0.1, 0.4, 0.0])

    def disp(scale):
        st = env.reset(jax.random.PRNGKey(10))
        st = st.replace(info={**st.info, "body": {"inertia_scale": jp.float32(scale), "damping": jp.float32(0.0),
                                                 "f0_scale": jp.ones(6)}})
        path = _hand_path(env, st, u, 15)
        return jp.linalg.norm(path[-1] - path[0])

    light, nominal, heavy = (float(jax.jit(disp)(s)) for s in (0.5, 1.0, 2.0))
    assert heavy < nominal < light, (light, nominal, heavy)


def test_objective_distance_equals_mta_value_and_has_a_finite_gradient_at_zero(envs):
    """mn_env replaces MTA's distance (jp.linalg.norm) by `safe_norm`: same value along a rollout (bitwise),
    gradient 0 instead of NaN when the hand is exactly at the objective."""
    env = envs["train_center_out"]
    mta_distance = type(env._task)._objective_distance          # MTA's own method
    state = env.reset(jax.random.PRNGKey(11))
    ours, theirs = [], []
    for _ in range(30):
        state = env.step(state, jp.full(6, 0.2))
        ours.append(env._task._objective_distance(env, state.data, state.info))
        theirs.append(mta_distance(env._task, env, state.data, state.info))
    np.testing.assert_array_equal(np.asarray(ours), np.asarray(theirs))
    # whole jitted episodes: identical rewards and observations with MTA's distance restored
    mta_env_ = mn_env.MotorNetReachingEnv("train_center_out")
    del mta_env_._task._objective_distance
    u = lambda k: 0.2 + 0.15 * jp.sin(0.05 * k + jp.arange(6))
    a = jax.jit(lambda key: _rollout(env, key, u))(jax.random.PRNGKey(13))
    b = jax.jit(lambda key: _rollout(mta_env_, key, u))(jax.random.PRNGKey(13))
    for k in ("reward", "obs", "qpos"):
        np.testing.assert_array_equal(np.asarray(a[k]), np.asarray(b[k]))
    v = jax.random.normal(jax.random.PRNGKey(12), (100, 3))
    np.testing.assert_array_equal(np.asarray(jax.vmap(mn_env.safe_norm)(v)), np.asarray(jp.linalg.norm(v, axis=1)))
    g = jax.grad(mn_env.safe_norm)(jp.zeros(3))
    assert bool(jp.all(jp.isfinite(g)))
    assert bool(jp.all(jp.isnan(jax.grad(jp.linalg.norm)(jp.zeros(3)))))     # what MTA's norm gives


def test_center_pull_off_gives_mta_reward_bitwise(envs):
    """center_pull 0 (default and explicit): every step's reward is MTA's task.reward of the same step, bitwise, and
    the two envs give identical rollouts (train task: sampled cues and catch trials)."""
    env = envs["train_center_out"]
    off = mn_env.MotorNetReachingEnv("train_center_out", center_pull=0.0)
    assert env.center_pull_w == 0.0 and off.center_pull_w == 0.0
    u = lambda k: 0.2 + 0.15 * jp.sin(0.05 * k + jp.arange(6))
    keys = jax.random.split(jax.random.PRNGKey(21), 8)
    a = jax.jit(jax.vmap(lambda key: _rollout(env, key, u)))(keys)
    b = jax.jit(jax.vmap(lambda key: _rollout(off, key, u)))(keys)
    for k in ("reward", "obs", "qpos"):
        np.testing.assert_array_equal(np.asarray(a[k]), np.asarray(b[k]))

    def per_step(key):
        def body(state, k):
            new = env.step(state, u(k))
            return new, (new.reward, env._task.reward(env, new.data, u(k), new.info))
        return jax.lax.scan(body, env.reset(key), jp.arange(T))[1]
    r_env, r_mta = jax.jit(jax.vmap(per_step))(keys)
    np.testing.assert_array_equal(np.asarray(r_env), np.asarray(r_mta))


def test_center_pull_term_value_gate_and_gradient():
    """w = f * (reward_scale + inside_bonus_weight) = 2 f in the exp_36 recipe; term w (1 - d / r) inside the target
    after the go cue, 0 outside it, before the go cue and on catch trials; finite gradient at d = 0; env.step adds
    exactly the term to the original reward."""
    plain = mn_env.MotorNetReachingEnv("train_center_out", config_overrides={"inside_bonus_weight": 1.0})
    env = mn_env.MotorNetReachingEnv("train_center_out", config_overrides={"inside_bonus_weight": 1.0},
                                     center_pull=0.1)
    assert env.center_pull_w == pytest.approx(0.2)
    r = env._success_radius
    st = env.reset(jax.random.PRNGKey(22))
    hand = env._finger_xy(st.data)
    info_go = {**st.info, "step_count": st.info["go_step"] + 1, "is_catch": jp.array(False)}

    def term(offset, **kw):
        info = {**info_go, "final_target_xy": hand + jp.array([offset, 0.0, 0.0]), **kw}
        return float(env.center_pull_term(st.data, info))

    for off in (0.0, 0.005, 0.015, 0.0199):
        assert term(off) == pytest.approx(0.2 * (1 - off / r), rel=1e-5, abs=1e-6)
    assert term(0.0201) == 0.0 and term(0.05) == 0.0
    assert term(0.005, is_catch=jp.array(True)) == 0.0
    assert term(0.005, step_count=info_go["go_step"] - 1) == 0.0

    def term_of_hand(dx):
        data = st.data
        info = {**info_go, "final_target_xy": hand}
        return env.center_pull_term(data, {**info, "final_target_xy": hand - jp.array([dx, 0.0, 0.0])})
    g0 = jax.grad(term_of_hand)(0.0)
    assert np.isfinite(float(g0))
    assert float(jax.grad(term_of_hand)(0.01)) == pytest.approx(-0.2 / r, rel=1e-4)

    # through env.step: target placed on the hand after one zero-command step, go cue active
    u = jp.zeros(6)
    after = plain.step(st, u)
    tgt = plain._finger_xy(after.data) + jp.array([0.004, 0.0, 0.0])
    s0 = st.replace(info={**info_go, "step_count": info_go["go_step"], "final_target_xy": tgt})
    a, b = plain.step(s0, u), env.step(s0, u)
    extra = float(b.reward - a.reward)
    assert extra == pytest.approx(float(env.center_pull_term(b.data, b.info)), abs=1e-6)
    assert extra == pytest.approx(0.2 * (1 - 0.004 / r), rel=1e-3)
