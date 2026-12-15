"""exp_51: separate learning rates for actor and critic in brax recurrent PPO (rnn_sysid.split_lr; train_variants.py
--critic-lr). The optimizer is built as brax builds it (chain(clip_by_global_norm, inject_hyperparams(adam)) with the
LINEAR schedule written into the injected learning rate before each step) and compared with separately built Adams."""

import dataclasses
import json
import shlex
import sys
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import optax
import pytest
from brax.training.agents.ppo import optimizer as ppo_optimizer
from brax.training.agents.recurrent_ppo.losses import RNNPPONetworkParams

from rnn_sysid import split_lr

ROOT = Path(__file__).resolve().parents[1]
CK = ROOT / "checkpoints/motornet/2link_muscle_mn/codol_reach"
ACTOR, CRITIC = (3e-4 / 45, 1e-5 / 45), (3e-4, 1e-5)
PROGRESS = (0.0, 0.1, 0.37, 0.8)


def _toy(seed=0):
    rng = np.random.default_rng(seed)
    p = RNNPPONetworkParams(policy={"w": jp.asarray(rng.normal(size=(4, 3)), jp.float32),
                                    "b": jp.asarray(rng.normal(size=(3,)), jp.float32)},
                            value={"w": jp.asarray(rng.normal(size=(5, 2)), jp.float32)})
    grads = [jax.tree_util.tree_map(lambda x, i=i: jp.asarray(np.random.default_rng(10 + i).normal(size=x.shape) * 3,
                                                              jp.float32), p) for i in range(len(PROGRESS))]
    return p, grads


def _brax_style(inject, actor, params, grads):
    """brax recurrent_ppo.train: chain(clip 0.5, inject(adam)); linear_learning_rate before every update."""
    opt = optax.chain(optax.clip_by_global_norm(0.5), inject(optax.adam)(learning_rate=actor[0]))
    st = opt.init(params)
    for g, pr in zip(grads, PROGRESS):
        st, _ = ppo_optimizer.linear_learning_rate(st, jp.float32(pr), actor[0], actor[1])
        u, st = opt.update(g, st)
        params = optax.apply_updates(params, u)
    return params


def _separate(actor, critic, params, grads):
    """Joint global-norm clip, then one Adam per subtree with its own linear rate."""
    clip = optax.clip_by_global_norm(0.5)
    oa, oc = optax.inject_hyperparams(optax.adam)(learning_rate=actor[0]), optax.inject_hyperparams(optax.adam)(
        learning_rate=critic[0])
    sclip, sa, sc = clip.init(params), oa.init(params.policy), oc.init(params.value)
    for g, pr in zip(grads, PROGRESS):
        g, sclip = clip.update(g, sclip)
        sa.hyperparams["learning_rate"] = jp.float32(actor[0] + (actor[1] - actor[0]) * pr)
        sc.hyperparams["learning_rate"] = jp.float32(critic[0] + (critic[1] - critic[0]) * pr)
        ua, sa = oa.update(g.policy, sa)
        uc, sc = oc.update(g.value, sc)
        params = RNNPPONetworkParams(policy=optax.apply_updates(params.policy, ua),
                                     value=optax.apply_updates(params.value, uc))
    return params


def _proxy_inject(actor, critic):
    return split_lr._OptaxProxy(actor, critic).inject_hyperparams


def test_actor_and_critic_get_their_own_rates():
    p, grads = _toy()
    got = _brax_style(_proxy_inject(ACTOR, CRITIC), ACTOR, p, grads)
    ref = _separate(ACTOR, CRITIC, p, grads)
    for a, b in zip(jax.tree_util.tree_leaves(got), jax.tree_util.tree_leaves(ref)):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-9)
    # and they differ from one shared rate: the critic moves about 45 times further than under the actor's rate
    shared = _brax_style(optax.inject_hyperparams, ACTOR, p, grads)
    dv = np.abs(np.asarray(got.value["w"] - p.value["w"])).sum() / np.abs(np.asarray(shared.value["w"] - p.value["w"])).sum()
    assert 40 < dv < 50, dv
    np.testing.assert_allclose(np.asarray(got.policy["w"]), np.asarray(shared.policy["w"]), rtol=1e-6, atol=1e-10)


def test_equal_rates_equal_existing_update():
    p, grads = _toy(1)
    got = _brax_style(_proxy_inject(CRITIC, CRITIC), CRITIC, p, grads)
    ref = _brax_style(optax.inject_hyperparams, CRITIC, p, grads)
    for a, b in zip(jax.tree_util.tree_leaves(got), jax.tree_util.tree_leaves(ref)):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-6, atol=1e-10)


def test_proxy_passes_everything_else_through():
    px = split_lr._OptaxProxy(ACTOR, CRITIC)
    assert px.chain is optax.chain and px.clip_by_global_norm is optax.clip_by_global_norm
    assert px.adam is optax.adam and px.apply_updates is optax.apply_updates


def _capture(monkeypatch, tmp_path, argv):
    from motor_task_alignment import train as mta_train
    from rnn_sysid import ppo_diag, train_variants as tv
    import brax.training.agents.recurrent_ppo.losses as L
    import brax.training.agents.recurrent_ppo.train as T
    monkeypatch.setattr(L, "compute_rnn_ppo_loss", L.compute_rnn_ppo_loss)
    monkeypatch.setattr(T, "train", T.train)
    monkeypatch.setattr(T, "optax", T.optax)
    got = {}
    monkeypatch.setattr(mta_train, "main", lambda cfg: got.setdefault("cfg", cfg))
    monkeypatch.setattr(split_lr, "install", lambda a, c: got.setdefault("install", (a, c)))
    monkeypatch.setattr(tv, "CKPT_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["train_variants.py"] + argv)
    tv.main()
    return got


@pytest.mark.parametrize("k", [45, 60])
def test_cell_matches_exp45_cell_except_critic_rate(monkeypatch, tmp_path, k):
    """Each exp_51 task line resolves to the saved PPO settings of the matching exp_45 cell (seed 0) and installs the
    split with actor = that cell's (learning_rate, lr_final) and critic = standard codol-fs0.2's (3e-4, 1e-5)."""
    from motor_task_alignment import defaults
    line = (ROOT / f"jobs/tasks_exp51_alr{k}_24e9.txt").read_text().splitlines()[0]
    got = _capture(monkeypatch, tmp_path, shlex.split(line)[2:])
    cfg = got["cfg"]
    ref = f"2link_muscle_mn__gru64__codol-fs0.2-noclip-lr{k}-24e9__s0"
    assert cfg.run_name == ref.replace(f"-noclip-lr{k}-", f"-noclip-alr{k}-")
    saved = json.loads((CK / ref / "config.json").read_text())["ppo_kwargs"]
    std = json.loads((CK / "2link_muscle_mn__gru64__codol-fs0.2__s0" / "config.json").read_text())["ppo_kwargs"]
    res = defaults.resolve_ppo_kwargs(cfg.body_model, dataclasses.asdict(cfg.ppo))
    assert cfg.total_timesteps == saved["total_timesteps"]
    assert {n for n, v in saved.items() if n not in ("seed", "total_timesteps") and res.get(n) != v} == set()
    a, c = got["install"]
    assert a == (saved["learning_rate"], saved["lr_final"])
    assert tuple(c) == (std["learning_rate"], std["lr_final"]) == (3e-4, 1e-5)


def test_install_replaces_brax_inject(monkeypatch):
    import brax.training.agents.recurrent_ppo.train as T
    monkeypatch.setattr(T, "optax", T.optax)
    split_lr.install(ACTOR, CRITIC)
    p, grads = _toy(2)
    got = _brax_style(T.optax.inject_hyperparams, ACTOR, p, grads)
    ref = _separate(ACTOR, CRITIC, p, grads)
    for a, b in zip(jax.tree_util.tree_leaves(got), jax.tree_util.tree_leaves(ref)):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-9)
