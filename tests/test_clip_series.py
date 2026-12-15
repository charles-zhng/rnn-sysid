"""exp_42: PPO clipping series on task 2.

1. The new cells (`--regime-suffix=-clip<e> --ppo entropy_final=0.001 clip_eps=<e>`) differ from `codol-fs0.2` only in
   clip_eps and the run name; `--log-policy-change` does not change the training config.
2. `ppo_diag.ratio_metrics` computes what it says; the loss wrapper passes the original loss and metrics through,
   records exactly one log_prob call and restores the distribution.
3. End to end (tiny run): training with `--log-policy-change` gives the same parameters and brax metrics as without,
   and the new metrics agree with brax's own KL (approx_kl and kl_mean estimate the same KL for a fixed SD)."""

import dataclasses
import json
import pickle
import subprocess
import sys
import types
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CK = ROOT / "checkpoints/motornet/2link_muscle_mn/codol_reach"
REF = "2link_muscle_mn__gru64__codol-fs0.2__s0"


def cell_argv(eps, seed=0, extra=()):
    return ["--task", "codol", "--regime", "base", "--total-steps", "6000000000", "--entropy-final", "0",
            "--codol-init", "project", "--fixed-std", "0.2", f"--regime-suffix=-clip{eps:g}",
            "--ppo", "entropy_final=0.001", f"clip_eps={eps:g}", "--seed", str(seed), *extra]


def _capture(monkeypatch, tmp_path, argv):
    from motor_task_alignment import train as mta_train
    from rnn_sysid import train_variants as tv
    import brax.training.agents.recurrent_ppo.losses as L
    monkeypatch.setattr(L, "compute_rnn_ppo_loss", L.compute_rnn_ppo_loss)   # restored after the test
    got = {}
    monkeypatch.setattr(mta_train, "main", lambda cfg: got.setdefault("cfg", cfg))
    monkeypatch.setattr(tv, "CKPT_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["train_variants.py"] + argv)
    tv.main()
    return got["cfg"]


@pytest.mark.parametrize("eps", [0.03, 0.05, 0.3, 1.0])
@pytest.mark.parametrize("diag", [False, True])
def test_clip_cell_changes_only_clip_eps(monkeypatch, tmp_path, eps, diag):
    from motor_task_alignment import defaults
    saved = json.loads((CK / REF / "config.json").read_text())
    cfg = _capture(monkeypatch, tmp_path, cell_argv(eps, extra=["--log-policy-change"] if diag else []))
    assert cfg.run_name == REF.replace("codol-fs0.2", f"codol-fs0.2-clip{eps:g}")
    assert cfg.total_timesteps == saved["ppo_kwargs"]["total_timesteps"]
    res = defaults.resolve_ppo_kwargs(cfg.body_model, dataclasses.asdict(cfg.ppo))
    changed = {k for k, v in saved["ppo_kwargs"].items() if k not in ("total_timesteps", "seed") and res.get(k) != v}
    assert changed == {"clip_eps"}, changed
    assert res["clip_eps"] == eps
    assert "learner" not in json.loads(cfg.study_meta)


def test_ratio_metrics():
    from rnn_sysid import ppo_diag
    rng = np.random.default_rng(0)
    b = rng.normal(size=(20, 30)).astype(np.float32)
    t = b + 0.3 * rng.normal(size=b.shape).astype(np.float32)
    m = ppo_diag.ratio_metrics(jp.asarray(t), jp.asarray(b), 0.1)
    rho = np.exp(t - b)
    np.testing.assert_allclose(float(m["approx_kl"]), np.mean(rho - 1 - (t - b)), rtol=1e-5)
    np.testing.assert_allclose(float(m["clip_frac"]), np.mean(np.abs(rho - 1) > 0.1), rtol=1e-6)
    for e in ppo_diag.BANDS:
        np.testing.assert_allclose(float(m[f"ratio_out_{e:g}"]), np.mean(np.abs(rho - 1) > e), rtol=1e-6)


def test_wrapper_passes_through():
    from rnn_sysid import ppo_diag

    class Dist:
        def log_prob(self, parameters, actions):
            return jp.sum(parameters * actions, -1)

    dist = Dist()
    net = types.SimpleNamespace(parametric_action_distribution=dist)
    B, T = 4, 5
    logits = jp.ones((T, B, 3)) * 0.1
    acts = jp.arange(T * B * 3, dtype=jp.float32).reshape(T, B, 3) / 50
    behav_bt = jp.zeros((B, T))
    data = types.SimpleNamespace(extras={"policy_extras": {"log_prob": behav_bt}})

    def orig(params, normalizer_params, data, rng, progress, rnn_ppo_network, clipping_epsilon):
        lp = rnn_ppo_network.parametric_action_distribution.log_prob(logits * params, acts)
        return jp.sum(lp), {"total_loss": jp.sum(lp), "kl_mean": jp.array(0.5)}

    wrapped = ppo_diag.wrap_loss(orig)
    l0, m0 = orig(2.0, None, data, None, 0.0, rnn_ppo_network=net, clipping_epsilon=0.1)
    l1, m1 = wrapped(2.0, None, data, None, 0.0, rnn_ppo_network=net, clipping_epsilon=0.1)
    assert float(l0) == float(l1) and float(m1["kl_mean"]) == 0.5
    g0 = jax.grad(lambda p: orig(p, None, data, None, 0.0, rnn_ppo_network=net, clipping_epsilon=0.1)[0])(2.0)
    g1 = jax.grad(lambda p: wrapped(p, None, data, None, 0.0, rnn_ppo_network=net, clipping_epsilon=0.1)[0])(2.0)
    assert float(g0) == float(g1)
    target = jp.sum(logits * 2.0 * acts, -1)
    ref = ppo_diag.ratio_metrics(target, jp.swapaxes(behav_bt, 0, 1), 0.1)
    for k, v in ref.items():
        assert float(m1[k]) == pytest.approx(float(v))
    assert "log_prob" not in vars(dist)          # class method restored


TINY = ["--total-steps", "262144", "--ppo", "entropy_final=0.001", "clip_eps=0.1", "num_envs=1024", "batch_size=64",
        "num_evals=3"]
RUN = """
import sys
from pathlib import Path
import rnn_sysid.train_variants as tv
tv.CKPT_ROOT = Path(sys.argv[1])
sys.argv = ["train_variants.py"] + sys.argv[2:]
tv.main()
"""


def _tiny(root, diag):
    argv = ["--task", "codol", "--regime", "base", "--entropy-final", "0", "--codol-init", "project",
            "--fixed-std", "0.2", "--seed", "0", "--tag", "_tiny"] + TINY + (["--log-policy-change"] if diag else [])
    subprocess.run([sys.executable, "-c", RUN, str(root)] + argv, check=True, cwd=ROOT)
    run = next((root / "2link_muscle_mn" / "codol_reach").iterdir())
    params = pickle.loads((run / "params_final.pkl").read_bytes())
    hist = pickle.loads((run / "metrics_history.pkl").read_bytes())
    return params, hist


def _leaf_diffs(p0, p1):
    l0 = jax.tree_util.tree_leaves_with_path(p0)
    l1 = jax.tree_util.tree_leaves_with_path(p1)
    assert [k for k, _ in l0] == [k for k, _ in l1]
    return {jax.tree_util.keystr(k): float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))))
            for (k, a), (_, b) in zip(l0, l1)}


def test_logging_does_not_change_training(tmp_path):
    p0, h0 = _tiny(tmp_path / "plain", False)
    p0b, h0b = _tiny(tmp_path / "plain2", False)
    p1, h1 = _tiny(tmp_path / "diag", True)
    rep = _leaf_diffs(p0, p0b)
    dif = _leaf_diffs(p0, p1)
    print("max |param diff| plain vs plain (run-to-run):", rep)
    print("max |param diff| plain vs logging:", dif)
    tol = max(1e-6, 10 * max(rep.values()))
    assert max(dif.values()) <= tol, (dif, rep)
    last0, last1 = h0[-1], h1[-1]
    assert "training/approx_kl" not in last0
    for k in ("training/kl_mean", "training/policy_loss", "eval/episode_reward"):   # GPU runs are not bit-reproducible
        rr = abs(h0b[-1][k] - last0[k])
        print(k, "plain", last0[k], "plain again", h0b[-1][k], "logging", last1[k])
        assert abs(last1[k] - last0[k]) <= max(10 * rr, 1e-2 * abs(last0[k])), k
    for k in ["training/approx_kl", "training/clip_frac"] + [f"training/ratio_out_{e:g}" for e in (0.03, 0.1, 0.3, 1)]:
        assert k in last1, k
    print({k: v for k, v in last1.items() if k.startswith("training/")})
    assert last1["training/clip_frac"] == last1["training/ratio_out_0.1"]
    np.testing.assert_allclose(last1["training/approx_kl"], last1["training/kl_mean"], rtol=0.25)
