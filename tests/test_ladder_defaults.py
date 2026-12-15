"""exp_41: the new options leave the existing learners unchanged.

PPO (`train_variants.py`): with the argv recorded in the config.json of existing runs (`codol` s0 and `codol-fs0.2`
s0), the training config handed to MTA resolves to the same PPO settings and run name as those runs; brax's PPO loss
is not replaced. `--a2c` changes only the update scheme (one epoch, one minibatch of all envs, no clipping) and the
name. Supervised (`train_supervised.py`): without --discount the loss is the undiscounted one; with it, the reward term
is -(1/T) sum_t g^t r_t and nothing else changes."""

import dataclasses
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CK = ROOT / "checkpoints/motornet/2link_muscle_mn/codol_reach"


def _capture(monkeypatch, tmp_path, argv):
    from motor_task_alignment import train as mta_train
    from rnn_sysid import train_variants as tv
    got = {}
    monkeypatch.setattr(mta_train, "main", lambda cfg: got.setdefault("cfg", cfg))
    monkeypatch.setattr(tv, "CKPT_ROOT", tmp_path)          # main() unlinks <run>/metrics.csv: keep it off real runs
    monkeypatch.setattr(sys, "argv", ["train_variants.py"] + argv)
    tv.main()
    return got["cfg"]


def _resolved(cfg):
    from motor_task_alignment import defaults
    return defaults.resolve_ppo_kwargs(cfg.body_model, dataclasses.asdict(cfg.ppo))


@pytest.mark.parametrize("run", ["2link_muscle_mn__gru64__codol-fs0.2__s0", "2link_muscle_mn__gru64__codol__s0"])
def test_ppo_default_path_unchanged(monkeypatch, tmp_path, run):
    saved = json.loads((CK / run / "config.json").read_text())
    argv = saved["provenance"]["argv"][1:]
    import brax.training.agents.recurrent_ppo.losses as L
    loss_before = L.compute_rnn_ppo_loss
    cfg = _capture(monkeypatch, tmp_path, argv)
    assert cfg.run_name == saved["run_id"]
    assert cfg.total_timesteps == saved["ppo_kwargs"]["total_timesteps"]
    res = _resolved(cfg)
    for k, v in saved["ppo_kwargs"].items():
        if k in ("total_timesteps", "seed"):
            continue
        assert res.get(k) == v, (k, res.get(k), v)
    assert L.compute_rnn_ppo_loss is loss_before
    assert json.loads(cfg.study_meta).get("learner") is None


def test_a2c_changes_only_the_update_scheme(monkeypatch, tmp_path):
    run = "2link_muscle_mn__gru64__codol-fs0.2__s0"
    saved = json.loads((CK / run / "config.json").read_text())
    cfg = _capture(monkeypatch, tmp_path, saved["provenance"]["argv"][1:] + ["--a2c"])
    assert cfg.run_name == run.replace("codol-fs0.2", "codol-fs0.2-a2c")
    res = _resolved(cfg)
    changed = {k for k, v in saved["ppo_kwargs"].items() if k not in ("total_timesteps", "seed") and res.get(k) != v}
    assert changed == {"update_epochs", "num_minibatches", "batch_size", "clip_eps"}, changed
    assert (res["update_epochs"], res["num_minibatches"], res["batch_size"]) == (1, 1, res["num_envs"])
    assert res["clip_eps"] >= 1e9
    assert json.loads(cfg.study_meta)["learner"] == "a2c"


def test_supervised_discount_option():
    from rnn_sysid import train_supervised as ts
    env, test_env, networks, _, _ = ts.build(64, 0, 0.01, 0.1, 1.0, task="codol")
    normalizer, policy, _ = ts.init_params(networks, env, 0)
    T, key = 60, jax.random.PRNGKey(3)
    kw = dict(T=T, batch=1, lr=1e-3, lr_final=1e-5, updates=10, clip=1.0, activity_cost=0.01,
              activity_derivative_cost=0.1, command_noise=0.2)
    tt0 = ts.make_trainer(env, test_env, networks, **kw)[4]
    tt1 = ts.make_trainer(env, test_env, networks, discount=0.99, **kw)[4]
    ep = ts.make_episode(env, networks, T, remat=True, command_noise=0.2)
    out = ep(normalizer, policy, key)
    h = out["h"]
    reg = 0.01 * jp.mean(jp.square(h)) + 0.1 * jp.mean(jp.square(h[1:] - h[:-1]))
    l0, a0 = jax.jit(tt0)(policy, normalizer, key)
    l1, a1 = jax.jit(tt1)(policy, normalizer, key)
    np.testing.assert_allclose(float(l0), float(-jp.mean(out["reward"]) + reg), rtol=1e-5)
    np.testing.assert_allclose(float(l1), float(-jp.mean(0.99 ** jp.arange(T) * out["reward"]) + reg), rtol=1e-5)
    assert float(l1) != float(l0)
    np.testing.assert_allclose(float(a0["reward"]), float(a1["reward"]), rtol=1e-6)   # logged reward: undiscounted
