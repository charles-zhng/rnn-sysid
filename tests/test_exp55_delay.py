"""exp_55 sensory delay on task 2 (Codol random reaches): with delay d the network at step t reads the observation of
step max(t - d, 0), in the RL trainer's env (training and evaluation), in the supervised trainer's episode, and in the
recording code (scripts/codol_measure.py) via mn_env.load_checkpoint. With delay 0 nothing changes: the library
recordings (results/motornet/codol, H100, matmul precision highest) are reproduced exactly."""

import json
import shutil
import sys
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import pytest

from rnn_sysid import mn_codol, mn_env, train_supervised as ts
from rnn_sysid.train_variants import DisturbanceEnv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
CK = ROOT / "checkpoints/motornet/2link_muscle_mn/codol_reach"
LIB_SL = CK / "2link_muscle_mn__gru64__codol-sl__s0"
LIB_RL = CK / "2link_muscle_mn__gru64__codol__s0"
LIB_REC = ROOT / "results/motornet/codol"
N_OBS = 19


def _expected(o_true, d):
    """o_true [T, ...] observations of steps 0..T-1 -> what the network reads at each step with delay d."""
    t = np.arange(len(o_true))
    return o_true[np.maximum(t - d, 0)]


def _delayed_copy(tmp_path, src, d):
    run = tmp_path / f"{src.name}_d{d}"
    run.mkdir()
    cfg = json.loads((src / "config.json").read_text())
    cfg["study"]["sensory_delay_steps"] = d
    (run / "config.json").write_text(json.dumps(cfg))
    for f in ("params_final.pkl", "params_init.pkl", "codol_eval.json"):
        shutil.copy(src / f, run / f)
    return run


# ---------------------------------------------------------------------------------------------------- RL trainer
@pytest.mark.parametrize("d", [0, 3])
def test_rl_trainer_env_delays_policy_obs(monkeypatch, d):
    """train_variants --task codol --delay d: run name, config, and the MTA-wrapped training AND evaluation envs (brax
    wraps the training env first, then the eval env) give the policy obs[max(t - d, 0)] of the current episode,
    including after the auto-reset at the 500-step episode end; the critic's observation is not delayed."""
    from motor_task_alignment import train as mta_train
    from rnn_sysid import train_variants as tv
    seen = {}
    monkeypatch.setattr(mta_train.env_module, "ReachingEnv", mta_train.env_module.ReachingEnv)
    monkeypatch.setattr(mta_train, "training_wrapper", mta_train.training_wrapper)
    monkeypatch.setattr(mta_train, "main", lambda cfg: seen.setdefault("cfg", cfg))
    argv = ["tv", "--task", "codol", "--regime", "base", "--seed", "100", "--total-steps", "6000000000",
            "--entropy-final", "0", "--ppo", "entropy_final=0.001", "--codol-init", "project"]
    monkeypatch.setattr(sys, "argv", argv + (["--delay", str(d)] if d else []))
    tv.main()
    cfg = seen["cfg"]
    meta = json.loads(cfg.study_meta)
    if d:
        assert cfg.run_name == f"2link_muscle_mn__gru64__codol-d{d}__s100"
        assert meta["sensory_delay_steps"] == d
    else:   # the reference recipe: unchanged name and config
        assert cfg.run_name == "2link_muscle_mn__gru64__codol__s100" and "sensory_delay_steps" not in meta
    T = mn_codol.EPISODE_STEPS
    for which in ("train", "eval"):
        env = mta_train.env_module.ReachingEnv(body_model=tv.BODY, task=mn_codol.TASK, config_overrides={})
        wenv = mta_train.training_wrapper(env, T)
        st = wenv.reset(jax.random.split(jax.random.PRNGKey(5), 2))
        acts = jax.random.uniform(jax.random.PRNGKey(6), (T + 12, 2, 6))

        def body(s, a):
            s = wenv.step(s, a)
            return s, (s.obs["state"], s.obs["privileged_state"][:, :N_OBS], s.done)

        _, (obs, priv, done) = jax.lax.scan(body, st, acts)
        obs = np.concatenate([np.asarray(st.obs["state"])[None], np.asarray(obs)])
        priv = np.concatenate([np.asarray(st.obs["privileged_state"][:, :N_OBS])[None], np.asarray(priv)])
        done = np.concatenate([np.zeros((1, 2)), np.asarray(done)])
        assert done[T].all() and not done[:T].any() and not done[T + 1:].any(), which    # one auto-reset, at step T
        for b in range(2):
            for start, stop in ((0, T), (T, T + 13)):          # episode 1, episode 2 (state at T = reset state)
                np.testing.assert_array_equal(obs[start:stop, b], _expected(priv[start:stop, b], d), err_msg=which)
        if d:
            assert np.abs(obs[d + 30:T] - priv[d + 30:T]).max() > 1e-3     # the delay is not a no-op


# ---------------------------------------------------------------------------------------------------- SL trainer
@pytest.fixture(scope="module")
def sl_built():
    env, test_env, networks, _, _ = ts.build(64, 100, 0.01, 0.1, 1.0, task="codol")
    return env, test_env, networks, ts.init_params(networks, env, 100)


@pytest.mark.parametrize("d", [3, 6])
def test_supervised_episode_reads_delayed_obs(sl_built, d):
    """make_episode on with_delay(env, d) (what main() trains and evaluates on): the network's input at step t equals
    the observation of step max(t - d, 0) of the same trial (replayed open loop with the commands it applied)."""
    env, _, networks, (norm, policy, _) = sl_built
    T, key = 120, jax.random.PRNGKey(11)
    denv = ts.with_delay(env, d)
    assert isinstance(denv, DisturbanceEnv) and denv.delay == d and ts.with_delay(env, 0) is env
    out = jax.jit(ts.make_episode(denv, networks, T, remat=False, action_noise=mn_codol.NOISE_STD_PAPER))(
        norm, policy, key)
    u = np.asarray(out["u"])

    def body(s, a):
        return env.step(s, a), s.obs["state"]

    _, o_true = jax.lax.scan(body, env.reset(key), jp.asarray(u))
    o_true, o_in = np.asarray(o_true), np.asarray(out["obs"]["state"])
    np.testing.assert_allclose(o_in, _expected(o_true, d), rtol=0, atol=1e-5)
    assert np.abs(o_in[d + 20:] - o_true[d + 20:]).max() > 1e-3


def test_supervised_gradient_through_delay_is_finite(sl_built):
    env, test_env, networks, (norm, policy, _) = sl_built
    *_, trial_terms = ts.make_trainer(ts.with_delay(env, 3), ts.with_delay(test_env, 3), networks, T=100, batch=2,
                                      lr=1e-3, lr_final=1e-5, updates=10, clip=1.0, activity_cost=0.01,
                                      activity_derivative_cost=0.1, remat=True, trial_clip=10.0,
                                      action_noise=mn_codol.NOISE_STD_PAPER)
    g = jax.jit(jax.grad(lambda p: trial_terms(p, norm, jax.random.PRNGKey(2))[0]))(policy)
    flat = np.concatenate([np.asarray(x).ravel() for x in jax.tree_util.tree_leaves(g)])
    assert np.isfinite(flat).all() and np.abs(flat).max() > 0


def test_supervised_main_records_delay(monkeypatch, tmp_path):
    """One update of `train_supervised --task codol --delay 3`: run name codol-d3-sl, study.sensory_delay_steps 3,
    and mn_env.load_checkpoint gives the run back with the same delay wrapper."""
    monkeypatch.setattr(ts, "CKPT_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["ts", "--task", "codol", "--regime", "base", "--seeds", "100", "--updates", "1",
                                      "--eval-every", "1", "--ckpt-every", "1", "--batch", "2", "--lr", "1e-3",
                                      "--trial-clip", "10", "--codol-init", "project", "--delay", "3"])
    ts.main()
    run = tmp_path / ts.BODY / mn_codol.TASK / "2link_muscle_mn__gru64__codol-d3-sl__s100"
    cfg = json.loads((run / "config.json").read_text())
    assert cfg["study"]["sensory_delay_steps"] == 3 and cfg["trainer"]["delay"] == 3
    _, _, env, _ = mn_env.load_checkpoint(run)
    assert isinstance(env, DisturbanceEnv) and env.delay == 3 and env.arm == mn_codol.CodolReachEnv().arm
    monkeypatch.setattr(sys, "argv", ["ts", "--regime", "base", "--delay", "3"])
    with pytest.raises(SystemExit):
        ts.main()


# ---------------------------------------------------------------------------------------------------- recording
def test_load_checkpoint_delay_only_when_recorded(tmp_path):
    _, _, env, _ = mn_env.load_checkpoint(LIB_SL)
    assert type(env) is mn_codol.CodolReachEnv                       # library runs: unwrapped, as before
    _, _, env, _ = mn_env.load_checkpoint(_delayed_copy(tmp_path, LIB_SL, 6))
    assert isinstance(env, DisturbanceEnv) and env.delay == 6


@pytest.mark.parametrize("d", [3, 6])
def test_recorder_feeds_delayed_obs(tmp_path, d):
    """codol_measure.Runner on a run loaded with delay d: on random reaches (env.reset start states) and on centre-out
    reaches with pushes (make_co start states), the network's input at step k is the observation of the state after
    max(k - d, 0) steps, rebuilt from the recorded arm state."""
    import codol_measure as cm
    (norm, pol, _), nets, env, _ = mn_env.load_checkpoint(_delayed_copy(tmp_path, LIB_SL, d))
    R = cm.Runner(env, nets)
    rand, co, _, _ = cm.start_states(R)
    forces, base, _ = cm.build_trials()
    inner = env.env
    for group in ("rand", "co_push"):
        sel = list(range(0, len(base[group]), max(1, len(base[group]) // 6)))[:6]
        st0 = cm.gather(rand, co, [base[group][i] for i in sel])
        o = R.run((norm, pol), st0, jp.asarray(forces[group][sel], jp.float32))
        x_full = np.concatenate([np.concatenate([np.asarray(st0.data.qpos), np.asarray(st0.data.qvel)], -1)[:, None],
                                 np.asarray(o["x"])], 1)

        def true_obs(x, k, start, target):
            st = jax.tree_util.tree_map(lambda a: a[0], st0)
            data = st.data.replace(qpos=x[:2], qvel=x[2:])
            info = {**st.info, "start_xy": start, "target_xy": target, "step_count": k}
            return inner._obs(data, info)["state"]

        T = cm.T
        ks = jp.arange(T)
        o_true = jax.jit(jax.vmap(lambda xs, s, t: jax.vmap(lambda x, k: true_obs(x, k, s, t))(xs, ks)))(
            jp.asarray(x_full[:, :T]), st0.info["start_xy"], st0.info["target_xy"])
        o_true, o_in = np.asarray(o_true), np.asarray(o["obs"])
        for i in range(len(sel)):
            np.testing.assert_allclose(o_in[i], _expected(o_true[i], d), rtol=0, atol=1e-5, err_msg=group)
        assert np.abs(o_in[:, d + 20:] - o_true[:, d + 20:]).max() > 1e-3


def test_delay_zero_wrapper_is_identity():
    """The delay wrapper with delay 0 (what DisturbanceEnv does in the base regime) records the same arrays bitwise."""
    import codol_measure as cm
    (norm, pol, _), nets, env, _ = mn_env.load_checkpoint(LIB_RL)
    forces, base, _ = cm.build_trials()
    outs = []
    for e in (env, DisturbanceEnv(env, "base", 0.0, 0)):
        R = cm.Runner(e, nets)
        rand, co, _, _ = cm.start_states(R)
        st0 = cm.gather(rand, co, base["co_push"][:16])
        outs.append(jax.tree_util.tree_map(np.asarray, R.run((norm, pol), st0,
                                                              jp.asarray(forces["co_push"][:16], jp.float32))))
    for k in outs[0]:
        np.testing.assert_array_equal(outs[0][k], outs[1][k], err_msg=k)


@pytest.mark.parametrize("run", [LIB_SL.name, LIB_RL.name])
def test_delay_zero_reproduces_library_recordings(tmp_path, run):
    """codol_measure.network with the changed code, library networks (no delay): every saved array equals the
    library recording results/motornet/codol/<run>.npz (recorded on an H100, matmul precision highest)."""
    import codol_measure as cm
    if jax.default_backend() != "gpu":
        pytest.skip("library recordings were made on a GPU")
    forces, base, _ = cm.build_trials()
    cell = run.split("__")[2]
    cm.network(cell, 0, {}, forces, base, tmp_path)
    new, ref = np.load(tmp_path / f"{run}.npz"), np.load(LIB_REC / f"{run}.npz")
    keys = sorted(k for k in ref.files if k != "features_json")
    assert sorted(k for k in new.files if k != "features_json") == keys
    for k in keys:
        np.testing.assert_array_equal(new[k], ref[k], err_msg=k)


# ---------------------------------------------------------------------------------------------------- analysis rounds
def test_round_r1_groups_unchanged():
    """--round r1 (the default) gives the first run's six groups, folders and output path."""
    import exp55_delay as x
    x.configure("r1")
    out = ROOT / "results/motornet/exp55"
    assert x.OUT == out
    assert x.GROUPS == [("SL 0 ms", "sl", 0, "codol-sl", list(range(8)), x.LIB_SIG),
                        ("RL 0 ms", "rl", 0, "codol", list(range(8)), x.LIB_SIG)] + [
        (f"{lr.upper()} {10 * d} ms", lr, d, f"codol-d{d}" + ("-sl" if lr == "sl" else ""), list(range(100, 108)),
         out / f"d{d}" / "sig") for d in (3, 6) for lr in ("sl", "rl")]
    assert x.cells(0) == {} and x.CFG["summary"] == "summary.json"


def test_round_with_new_no_delay_group(monkeypatch):
    """A no-delay group that is not the library one is recorded under <rec>/d0 and measured by measure --delay 0."""
    import exp55_delay as x
    monkeypatch.setitem(x.ROUNDS, "t", dict(x.ROUNDS["r1"], rec="results/motornet/exp55/t", summary="s.json",
                                            rl={3: "codol-d3-x", 6: "codol-d6-x"},
                                            rl0=("codol-x", list(range(100, 108)))))
    try:
        x.configure("t")
        assert x.cells(0) == {"rl": "codol-x"} and x.cells(3) == {"sl": "codol-d3-sl", "rl": "codol-d3-x"}
        g = {n[0]: n for n in x.GROUPS}
        assert g["SL 0 ms"][5] == x.LIB_SIG
        assert g["RL 0 ms"][3:] == ("codol-x", list(range(100, 108)), ROOT / "results/motornet/exp55/t/d0/sig")
    finally:
        x.configure("r1")


def test_round_r4_delays():
    """Round 4: delays 10 and 30 ms; the 30 ms groups and recording folder are round 2's; configure resets delays."""
    import exp55_delay as x
    try:
        for name, nd in (("r4_fig2nd", "r2_fig2nd"), ("r4_newnd", "r2_newnd")):
            x.configure(nd)
            g2 = {n[0]: n for n in x.GROUPS}
            x.configure(name)
            assert x.DELAYS == (1, 3) and x.OUT == ROOT / "results/motornet/exp55/r2"
            g = {n[0]: n for n in x.GROUPS}
            assert list(g) == ["SL 0 ms", "RL 0 ms", "SL 10 ms", "RL 10 ms", "SL 30 ms", "RL 30 ms"]
            for k in ("SL 0 ms", "RL 0 ms", "SL 30 ms", "RL 30 ms"):
                assert g[k] == g2[k], k
            assert g["SL 10 ms"][3] == "codol-d1-sl" and g["RL 10 ms"][3] == "codol-d1-ent4x"
        x.configure("r1")
        assert x.DELAYS == (3, 6)
    finally:
        x.configure("r1")


@pytest.mark.parametrize("name", ["r1", "r2_fig2nd", "r2_newnd", "r4_fig2nd", "r4_newnd", "r5_fig2nd", "r5_newnd"])
def test_round_cells_exist(name):
    """Every network of every group of a round has a trained run directory with its eval file."""
    import exp55_delay as x
    try:
        x.configure(name)
        for _, _, d, cell, seeds, _ in x.GROUPS:
            for s in seeds:
                run = CK / x.run_name(cell, s)
                assert (run / "params_final.pkl").exists() and (run / "codol_eval.json").exists(), run
                study = json.loads((run / "config.json").read_text()).get("study") or {}
                assert int(study.get("sensory_delay_steps", 0)) == d, run
    finally:
        x.configure("r1")


def test_aligned_distance():
    """Delay alignment: at delay 0 it equals the unaligned distance; a pure d-step shift of the command response and
    the filter kernel (hand part unchanged) gives distance 0 to the undelayed signature."""
    import exp55_delay as x
    import exp5_discrimination as e5
    import codol_measure as cm
    rng = np.random.default_rng(0)
    R, K = cm.RESP, 10
    hand = rng.normal(size=(x.N_PUSH, x.DH * R))
    cmd = rng.normal(size=(x.N_PUSH, R, x.DU))
    filt = rng.normal(size=(K, 6, 4))
    a = {"push": np.concatenate([hand, cmd.reshape(x.N_PUSH, -1)], 1).ravel(), "fb_filter|0": filt}
    b = {"push": rng.normal(size=a["push"].shape), "fb_filter|0": rng.normal(size=filt.shape)}
    assert np.isclose(x.aligned_distance("push_aligned", a, b, 0, 0), e5.d_euclid(a["push"], b["push"]))
    assert np.isclose(x.aligned_distance("filter_aligned", a, b, 0, 0), e5.d_euclid(filt, b["fb_filter|0"]))
    d = 3
    cmd_s = np.concatenate([np.zeros((x.N_PUSH, d, x.DU)), cmd[:, :R - d]], 1)
    filt_s = np.concatenate([np.zeros((d, 6, 4)), filt[:K - d]], 0)
    c = {"push": np.concatenate([hand, cmd_s.reshape(x.N_PUSH, -1)], 1).ravel(), "fb_filter|0": filt_s}
    for m in x.ALIGNED:
        assert x.aligned_distance(m, c, a, d, 0) < 1e-12, m
        assert x.aligned_distance(m, a, c, 0, d) < 1e-12, m
