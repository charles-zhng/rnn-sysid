"""exp_57 training-time sensory noise on task 2 (rnn_sysid.sensory_noise; --sensory-noise in both trainers).

- noise only on the arm-state channels (hand x/y, muscle lengths and velocities), SD = level x per-channel SD;
- redrawn every step and every episode;
- training env only: the RL trainer's brax eval env, the supervised trainer's evaluation, and mn_env.load_checkpoint
  are clean;
- off by default, and the default behaviour is bitwise the same as before the change (tests/data/exp57_pre holds the
  two trainers as they were before exp_57: one supervised update and the RL trainer's wrapped envs are compared).
"""

import importlib.util
import json
import pickle
import sys
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import pytest

from rnn_sysid import mn_codol, mn_env, sensory_noise as sn, train_supervised as ts

ROOT = Path(__file__).resolve().parents[1]
PRE = ROOT / "tests/data/exp57_pre"
N_OBS = 19
NOISY = np.array(sn.NOISY_CHANNELS)
CLEAN = np.array(sn.CLEAN_CHANNELS)


def _sd_file(tmp_path):
    sd = np.linspace(0.5, 2.3, N_OBS)          # distinct per channel, so a wrong index shows up
    p = tmp_path / "obs_sd.json"
    p.write_text(json.dumps({"sd": sd.tolist()}))
    return p, sd


def _load_pre(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------------------------------- the noise
def test_channels():
    assert list(NOISY) == [1, 2] + list(range(7, 19))            # hand x, y, 6 lengths, 6 velocities
    assert list(CLEAN) == [0, 3, 4, 5, 6]                        # go cue, start, target


def test_noise_std_only_on_arm_state_channels(tmp_path):
    p, sd = _sd_file(tmp_path)
    std = sn.noise_std(0.3, sn.load_sd(p))
    np.testing.assert_allclose(std[NOISY], 0.3 * sd[NOISY], rtol=1e-6)
    assert (std[CLEAN] == 0).all()


def test_off_by_default(tmp_path):
    p, _ = _sd_file(tmp_path)
    env = mn_codol.CodolReachEnv()
    assert sn.wrap(env, 0.0, p) is env and sn.study_entry(0.0, p) == {}
    from rnn_sysid import train_variants as tv
    for mod in (ts, tv):    # both trainers: the option defaults to 0 = off
        assert '"--sensory-noise", type=float, default=0.0' in Path(mod.__file__).read_text()


def test_noise_sd_and_independence(tmp_path):
    """Many reset keys: noisy - clean obs has mean ~0 and SD = level x sd on the noisy channels (within 4 %), exactly 0
    on the clean channels; the draw after one step is independent of the reset draw; the arm state is untouched."""
    p, sd = _sd_file(tmp_path)
    level = 0.2
    env = mn_codol.CodolReachEnv()
    wenv = sn.wrap(env, level, p)
    keys = jax.random.split(jax.random.PRNGKey(3), 4096)
    clean0 = jax.vmap(env.reset)(keys)
    noisy0 = jax.vmap(wenv.reset)(keys)
    u = jp.full((4096, 6), 0.1)
    clean1 = jax.vmap(env.step)(clean0, u)
    noisy1 = jax.vmap(wenv.step)(noisy0, u)
    for c, n in ((clean0, noisy0), (clean1, noisy1)):
        np.testing.assert_array_equal(np.asarray(c.data.qpos), np.asarray(n.data.qpos))
        np.testing.assert_array_equal(np.asarray(c.reward), np.asarray(n.reward))
        np.testing.assert_array_equal(np.asarray(c.obs["privileged_state"]), np.asarray(n.obs["privileged_state"]))
    d0 = np.asarray(noisy0.obs["state"] - clean0.obs["state"], np.float64)
    d1 = np.asarray(noisy1.obs["state"] - clean1.obs["state"], np.float64)
    for d in (d0, d1):
        assert (d[:, CLEAN] == 0).all()
        ratio = d[:, NOISY].std(0) / (level * sd[NOISY])
        assert np.all(np.abs(ratio - 1) < 0.04), ratio
        assert np.all(np.abs(d[:, NOISY].mean(0)) < 4 * level * sd[NOISY] / np.sqrt(4096) + 1e-6)
    z0, z1 = d0[:, NOISY] / (level * sd[NOISY]), d1[:, NOISY] / (level * sd[NOISY])
    corr = (z0 * z1).mean(0)
    assert np.all(np.abs(corr) < 0.08), corr                                     # redrawn every step
    zc = np.corrcoef(z0.T)[np.triu_indices(len(NOISY), 1)]
    assert np.abs(zc).max() < 0.08                                               # independent across channels


# ---------------------------------------------------------------------------------------------------- RL trainer
_ORIG = {}


def _rl_envs(monkeypatch, module, extra):
    """Run train_variants.main (MTA's trainer stubbed) and roll out the wrapped training and evaluation envs."""
    from motor_task_alignment import train as mta_train
    seen = {}
    orig = _ORIG.setdefault("mta", (mta_train.env_module.ReachingEnv, mta_train.training_wrapper,
                                    mta_train.make_network_factory))
    monkeypatch.setattr(mta_train.env_module, "ReachingEnv", orig[0])     # main() replaces these: start from the
    monkeypatch.setattr(mta_train, "training_wrapper", orig[1])           # originals on every call
    monkeypatch.setattr(mta_train, "make_network_factory", orig[2])
    monkeypatch.setattr(mta_train, "main", lambda cfg: seen.setdefault("cfg", cfg))
    argv = ["tv", "--task", "codol", "--regime", "base", "--seed", "100", "--total-steps", "6000000000",
            "--entropy-final", "0", "--ppo", "entropy_final=0.001", "--codol-init", "project"]
    monkeypatch.setattr(sys, "argv", argv + extra)
    module.main()
    out = {}
    for which in ("train", "eval"):          # brax wraps the training env first, then the eval env
        env = mta_train.env_module.ReachingEnv(body_model="2link_muscle_mn", task=mn_codol.TASK, config_overrides={})
        wenv = mta_train.training_wrapper(env, mn_codol.EPISODE_STEPS)
        st = wenv.reset(jax.random.split(jax.random.PRNGKey(5), 2))
        acts = jax.random.uniform(jax.random.PRNGKey(6), (40, 2, 6))

        def body(s, a):
            s = wenv.step(s, a)
            return s, (s.obs["state"], s.obs["privileged_state"][:, :N_OBS])

        _, (obs, priv) = jax.lax.scan(body, st, acts)
        out[which] = (np.asarray(obs), np.asarray(priv))
    return seen["cfg"], out


def test_rl_default_bitwise_unchanged(monkeypatch):
    """Default flags: the same run name, study meta, PPO settings and bitwise the same wrapped env rollouts as the
    trainer before exp_57."""
    from rnn_sysid import train_variants as tv
    pre = _load_pre("train_variants_pre_exp57", PRE / "train_variants_pre_exp57.py")
    cfg_new, env_new = _rl_envs(monkeypatch, tv, [])
    cfg_old, env_old = _rl_envs(monkeypatch, pre, [])
    assert cfg_new.run_name == cfg_old.run_name == "2link_muscle_mn__gru64__codol__s100"
    assert cfg_new.study_meta == cfg_old.study_meta and cfg_new.ppo == cfg_old.ppo
    assert cfg_new.total_timesteps == cfg_old.total_timesteps
    for w in ("train", "eval"):
        for a, b in zip(env_new[w], env_old[w]):
            np.testing.assert_array_equal(a, b, err_msg=w)
        np.testing.assert_array_equal(env_new[w][0], env_new[w][1])       # policy obs = clean obs


def test_rl_sensory_noise_training_env_only(monkeypatch, tmp_path):
    from rnn_sysid import train_variants as tv
    p, sd = _sd_file(tmp_path)
    cfg, envs = _rl_envs(monkeypatch, tv, ["--sensory-noise", "0.5", "--sensory-noise-sd", str(p)])
    assert cfg.run_name == "2link_muscle_mn__gru64__codol-sn0.5__s100"
    meta = json.loads(cfg.study_meta)
    assert meta["sn"] == 0.5 and meta["sn_sd"] == str(p)
    obs, priv = envs["train"]
    d = obs - priv
    assert (d[..., CLEAN] == 0).all()
    ratio = d[..., NOISY].reshape(-1, len(NOISY)).std(0) / (0.5 * sd[NOISY])
    assert np.all(np.abs(ratio - 1) < 0.35), ratio                     # 80 draws per channel
    obs, priv = envs["eval"]
    np.testing.assert_array_equal(obs, priv)                           # brax's eval env is clean
    monkeypatch.setattr(sys, "argv", ["tv", "--regime", "base", "--sensory-noise", "0.5", "--sensory-noise-sd", str(p)])
    with pytest.raises(SystemExit):
        tv.main()


# ---------------------------------------------------------------------------------------------------- SL trainer
SL_ARGS = ["--task", "codol", "--regime", "base", "--seeds", "100", "--updates", "2", "--eval-every", "1",
           "--ckpt-every", "1", "--batch", "2", "--lr", "1e-3", "--trial-clip", "10", "--codol-init", "project"]


def _sl_main(monkeypatch, module, root, extra=()):
    monkeypatch.setattr(module, "CKPT_ROOT", root)
    monkeypatch.setattr(sys, "argv", ["ts"] + SL_ARGS + list(extra))
    module.main()
    return root / ts.BODY / mn_codol.TASK


def test_supervised_default_bitwise_unchanged(monkeypatch, tmp_path):
    """Two updates of the Figure 2 supervised recipe (batch 2): the final weights, normaliser and metrics equal, bitwise,
    those of the trainer before exp_57; the config differs only in time / provenance fields."""
    pre = _load_pre("train_supervised_pre_exp57", PRE / "train_supervised_pre_exp57.py")
    d_new = _sl_main(monkeypatch, ts, tmp_path / "new") / "2link_muscle_mn__gru64__codol-sl__s100"
    d_old = _sl_main(monkeypatch, pre, tmp_path / "old") / "2link_muscle_mn__gru64__codol-sl__s100"
    a = pickle.load(open(d_new / "params_final.pkl", "rb"))
    b = pickle.load(open(d_old / "params_final.pkl", "rb"))
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    assert len(la) == len(lb)
    for x, y in zip(la, lb):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    ma = [r.split(",") for r in (d_new / "metrics.csv").read_text().splitlines()]
    mb = [r.split(",") for r in (d_old / "metrics.csv").read_text().splitlines()]
    t = ma[0].index("time")
    assert [r[:t] + r[t + 1:] for r in ma] == [r[:t] + r[t + 1:] for r in mb]
    ca, cb = json.loads((d_new / "config.json").read_text()), json.loads((d_old / "config.json").read_text())
    assert ca["study"] == cb["study"] and ca["ppo_kwargs"] == cb["ppo_kwargs"]
    assert {k: v for k, v in ca["trainer"].items() if not k.startswith("sensory_noise")} == cb["trainer"]
    assert ca["trainer"]["sensory_noise"] == 0.0


def test_supervised_sensory_noise_run(monkeypatch, tmp_path):
    """--sensory-noise: run name codol-sn<L>-sl, study keys, and load_checkpoint gives the clean env."""
    p, _ = _sd_file(tmp_path)
    run = _sl_main(monkeypatch, ts, tmp_path / "sn", ["--sensory-noise", "0.5", "--sensory-noise-sd", str(p)])
    run = run / "2link_muscle_mn__gru64__codol-sn0.5-sl__s100"
    cfg = json.loads((run / "config.json").read_text())
    assert cfg["study"]["sensory_noise_level"] == 0.5 and cfg["study"]["sensory_noise_sd_file"] == str(p)
    _, _, env, _ = mn_env.load_checkpoint(run)
    assert type(env) is mn_codol.CodolReachEnv                          # evaluation / recording are clean
    monkeypatch.setattr(sys, "argv", ["ts", "--regime", "base", "--sensory-noise", "0.5", "--sensory-noise-sd", str(p)])
    with pytest.raises(SystemExit):
        ts.main()


def test_supervised_episode_reads_noisy_obs(tmp_path):
    """make_episode on the wrapped env (what main() trains on): the network's input differs from the true observation
    of the same trial (replayed open loop) only on the noisy channels, by level x sd in SD; the gradient is finite."""
    p, sd = _sd_file(tmp_path)
    env, test_env, networks, _, _ = ts.build(64, 100, 0.01, 0.1, 1.0, task="codol")
    norm, policy, _ = ts.init_params(networks, env, 100)
    wenv = sn.wrap(env, 0.1, p)
    T, key = 200, jax.random.PRNGKey(11)
    out = jax.jit(ts.make_episode(wenv, networks, T, remat=False, action_noise=mn_codol.NOISE_STD_PAPER))(
        norm, policy, key)
    u = np.asarray(out["u"])

    def body(s, a):
        return env.step(s, a), s.obs["state"]

    _, o_true = jax.lax.scan(body, env.reset(key), jp.asarray(u))
    d = np.asarray(out["obs"]["state"], np.float64) - np.asarray(o_true, np.float64)
    assert np.abs(d[:, CLEAN]).max() < 1e-6
    ratio = d[:, NOISY].std(0) / (0.1 * sd[NOISY])
    assert np.all(np.abs(ratio - 1) < 0.25), ratio
    *_, trial_terms = ts.make_trainer(wenv, test_env, networks, T=100, batch=2, lr=1e-3, lr_final=1e-5, updates=10,
                                      clip=1.0, activity_cost=0.01, activity_derivative_cost=0.1, remat=True,
                                      trial_clip=10.0, action_noise=mn_codol.NOISE_STD_PAPER)
    g = jax.jit(jax.grad(lambda q: trial_terms(q, norm, jax.random.PRNGKey(2))[0]))(policy)
    flat = np.concatenate([np.asarray(x).ravel() for x in jax.tree_util.tree_leaves(g)])
    assert np.isfinite(flat).all() and np.abs(flat).max() > 0


# ---------------------------------------------------------------------------------------------------- exp57 script
def test_training_noise_reader():
    sys.path.insert(0, str(ROOT / "scripts"))
    import exp57_sensory_noise as e57
    assert e57.training_noise({"study": {"sensory_noise_level": 0.3, "sensory_noise_sd_file": "f"}}) == (0.3, "f", 0.0)
    assert e57.training_noise({"study": {"sn": 0.3, "sn_sd": "f", "plant": "mn_arm"}}) == (0.3, "f", 0.0)
    assert e57.training_noise({"study": {"command_noise_std": 0.4}}) == (0.0, None, 0.4)
    assert e57.training_noise({"study": {"plant": "mn_arm"}}) == (0.0, None, 0.0)
