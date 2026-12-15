"""rnn_sysid.ppo_vmap (exp_58): the seed-batched recurrent PPO trainer against brax recurrent_ppo.train.

- the brax keyword arguments it builds equal the ones train_variants -> MTA pass to brax (--task codol);
- one training step from the same seed (same init, env states and keys) matches brax's step;
- a seed run inside a batch matches the same seed run alone;
- seeds in a batch are independent (changing one seed leaves the others bitwise unchanged);
- the files it writes have MTA's layout and load with mn_env.load_checkpoint.

Small batches (32 envs, 8-step unrolls) on the real task-2 env; run on a GPU node.
"""

import json
import pickle
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rnn_sysid import mn_env, ppo_vmap

BASE = ["--total-steps", "6000000000", "--entropy-final", "0", "--codol-init", "project"]
SMALL = {"num_envs": 32, "batch_size": 8, "num_minibatches": 4, "unroll_length": 8, "num_updates_per_batch": 2,
         "num_eval_envs": 4, "num_evals": 2}


def _sd_file(tmp_path):
    """exp_57's per-channel SD file (read only), by a short relative path: train_variants caps its study metadata, which
    holds the path, at 255 characters. Without it, a synthetic file in tmp_path."""
    real = Path("results/motornet/exp57/obs_sd.json")
    if real.exists():
        return real
    p = tmp_path / "obs_sd.json"
    p.write_text(json.dumps({"sd": np.linspace(0.5, 2.3, 19).tolist()}))
    return p


def _variant(name, tmp_path=None):
    """(flags, --ppo items) of the variants the experiments use: the recipe; exp55/56's x4 entropy schedule with
    the exp55 sensory delay and exp57 sensory noise; the paper initialisation."""
    if name == "recipe":
        return [], ["entropy_final=0.001"]
    if name == "exp55_exp57":
        return (["--delay", "3", "--sensory-noise", "0.5", "--sensory-noise-sd", str(_sd_file(tmp_path))],
                ["ent_coef=0.02", "entropy_final=0.004"])
    if name == "paper":
        return ["--codol-init", "paper"], ["entropy_final=0.001"]
    raise KeyError(name)


def _argv(name, tmp_path=None):
    flags, ppo = _variant(name, tmp_path)
    return BASE + flags + ["--ppo"] + ppo


def _kwargs(argv, steps_per_epoch=1, **small):
    args = ppo_vmap.build_parser().parse_args(["--seeds", "0"] + argv)
    ppo_kwargs, env, wrap, _, _ = ppo_vmap.resolve(args)
    from motor_task_alignment import train as mta_train
    kw = ppo_vmap.brax_train_kwargs(ppo_kwargs, env, ppo_vmap.network_factory_from(ppo_kwargs, args.codol_init == "paper"),
                                    wrap, mta_train._build_entropy_cost(ppo_kwargs),
                                    mta_train._build_noise_std_schedule(ppo_kwargs))
    if small is not None:
        kw.update({**SMALL, **small})
        per_step = kw["batch_size"] * kw["unroll_length"] * kw["num_minibatches"]
        kw["num_timesteps"] = per_step * steps_per_epoch * max(kw["num_evals"] - 1, 1)
    return kw


def _max_diff(a, b):
    """Largest |a - b| over the leaves, relative to the leaf's largest |b| (leaves such as the normaliser's summed
    variance are large)."""
    la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
    assert jax.tree.structure(a) == jax.tree.structure(b)
    out = 0.0
    for x, y in zip(la, lb):
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        if x.size:
            out = max(out, float(np.max(np.abs(x - y)) / max(np.max(np.abs(y)), 1e-6)))
    return out


def _bitwise(a, b):
    return all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))


def _run(kw, seeds, epochs=1):
    tr = ppo_vmap.VmapPPO(**kw)
    state = tr.init(seeds)
    for _ in range(epochs):
        state, metrics, _ = tr.epoch(state)
    return tr, state, metrics


# ------------------------------------------------------------------ the recipe as train_variants -> MTA pass it


@pytest.mark.parametrize("variant", ["recipe", "exp55_exp57", "paper"])
def test_kwargs_match_train_variants(variant, tmp_path, monkeypatch):
    from brax.training.agents.recurrent_ppo import train as brax_rppo
    from rnn_sysid import train_variants
    captured = {}

    class Stop(Exception):
        pass

    def fake_train(**kw):
        captured.update(kw)
        raise Stop

    from motor_task_alignment import train as mta_train
    monkeypatch.setattr(brax_rppo, "train", fake_train)
    monkeypatch.setattr(train_variants, "CKPT_ROOT", tmp_path)
    for name in ("training_wrapper", "make_network_factory"):   # train_variants.main replaces these; restore after
        monkeypatch.setattr(mta_train, name, getattr(mta_train, name))
    monkeypatch.setattr(mta_train.env_module, "ReachingEnv", mta_train.env_module.ReachingEnv)
    tv_argv = ["--task", "codol", "--regime", "base", "--seed", "3"] + _argv(variant, tmp_path)
    monkeypatch.setattr(sys, "argv", ["train_variants"] + tv_argv)
    with pytest.raises(Stop):
        train_variants.main()
    args = ppo_vmap.build_parser().parse_args(["--seeds", "3"] + _argv(variant, tmp_path))
    ppo_kwargs, env, wrap, _, _ = ppo_vmap.resolve(args)
    from motor_task_alignment import train as mta_train
    ours = ppo_vmap.brax_train_kwargs(ppo_kwargs, env, ppo_vmap.network_factory_from(ppo_kwargs, variant == "paper"),
                                      wrap, mta_train._build_entropy_cost(ppo_kwargs),
                                      mta_train._build_noise_std_schedule(ppo_kwargs))
    for k, v in ours.items():
        if k in ("environment", "wrap_env_fn", "network_factory", "entropy_cost", "noise_std_schedule"):
            continue
        assert captured[k] == v, (k, captured[k], v)
    assert set(captured) - set(ours) == {"progress_fn", "policy_params_fn", "seed", "wrap_env"}
    assert captured["seed"] == 3 and captured["wrap_env"] is True
    for p in (0.0, 0.3, 1.0):
        assert float(captured["entropy_cost"](p)) == float(ours["entropy_cost"](p))
    assert captured["noise_std_schedule"] is None and ours["noise_std_schedule"] is None
    # same networks: same init from the same key, same outputs
    size = captured["environment"].observation_size
    obs = {k: (v,) if isinstance(v, int) else tuple(v) for k, v in size.items()}
    na = captured["network_factory"](obs, 6)
    nb = ours["network_factory"](obs, 6)
    key = jax.random.PRNGKey(7)
    assert _bitwise(na.policy_network.init(key), nb.policy_network.init(key))
    assert _bitwise(na.value_network.init(key), nb.value_network.init(key))
    # same wrapped envs (training env first, then eval env), same states after a few steps
    for _ in range(2):
        ea = captured["wrap_env_fn"](captured["environment"], 500, 1, None)
        eb = ours["wrap_env_fn"](ours["environment"], 500, 1, None)
        keys = jax.random.split(jax.random.PRNGKey(1), 4)
        sa, sb = jax.jit(ea.reset)(keys), jax.jit(eb.reset)(keys)
        u = 0.3 * jnp.ones((4, 6))
        for _ in range(5):
            sa, sb = jax.jit(ea.step)(sa, u), jax.jit(eb.step)(sb, u)
        assert _bitwise(sa.obs, sb.obs)


# ------------------------------------------------------------------ one step against brax


@pytest.mark.parametrize("variant", ["recipe", "exp55_exp57", "paper"])
def test_one_step_matches_brax(variant, tmp_path):
    """One training step (rollout of 32 envs x 8 steps, 2 epochs x 4 minibatches) from seed 5 in brax and here.
    Adam's first updates are lr * g / (|g| + eps) per coordinate, so float-level differences in near-zero gradient
    coordinates can move a parameter by up to ~lr; parameters are therefore compared in units of the learning rate,
    the normaliser and the loss metrics relative to their size."""
    from brax.training.agents.recurrent_ppo import train as brax_rppo
    seed = 5
    kw_b = _kwargs(_argv(variant, tmp_path))
    brax_metrics = {}
    _, brax_params, _ = brax_rppo.train(**kw_b, seed=seed, run_evals=False,
                                        progress_fn=lambda step, m: brax_metrics.update(m))
    tr, state, metrics = _run(_kwargs(_argv(variant, tmp_path)), [seed])
    assert tr.num_training_steps_per_epoch == 1
    ours = _seed0(tr.inference_params(state))
    # the starting point is identical (same keys, same init functions)
    _, init_params, _ = brax_rppo.train(**{**_kwargs(_argv(variant, tmp_path)), "num_timesteps": 0}, seed=seed)
    init_ours = _seed0(tr.inference_params(tr.init([seed])))
    assert _bitwise(init_params, init_ours)
    lr = kw_b["learning_rate"]
    d_norm = _max_diff(brax_params[0], ours[0])
    d_pol = max(float(np.max(np.abs(np.asarray(x) - np.asarray(y)))) for x, y in
                zip(jax.tree.leaves(brax_params[1]), jax.tree.leaves(ours[1])))
    d_val = max(float(np.max(np.abs(np.asarray(x) - np.asarray(y)))) for x, y in
                zip(jax.tree.leaves(brax_params[2]), jax.tree.leaves(ours[2])))
    move = max(float(np.max(np.abs(np.asarray(x) - np.asarray(y)))) for x, y in
               zip(jax.tree.leaves(brax_params[1:]), jax.tree.leaves(init_params[1:])))
    keys = [k for k in brax_metrics if k.startswith("training/") and k[9:] in metrics and "sps" not in k]
    d_met = {k[9:]: abs(float(brax_metrics[k]) - float(metrics[k[9:]][0])) / max(abs(float(brax_metrics[k])), 1e-8)
             for k in keys}
    print(f"[{variant}] one training step vs brax: bitwise {_bitwise(brax_params, ours)} | normaliser max rel diff "
          f"{d_norm:.2g} | policy max |diff| {d_pol / lr:.3g} lr, value {d_val / lr:.3g} lr (largest parameter move "
          f"{move / lr:.3g} lr) | loss metrics max rel diff {max(d_met.values()):.2g} "
          f"({max(d_met, key=d_met.get)}; {len(d_met)} metrics)")
    assert d_norm < 1e-5
    assert d_pol < 0.5 * lr and d_val < 0.5 * lr
    assert max(v for k, v in d_met.items() if k != "learning_rate") < 1e-3 and d_met["learning_rate"] < 1e-6


def _seed0(tree):
    return jax.tree.map(lambda x: x[0], tree)


# ------------------------------------------------------------------ batching


@pytest.mark.parametrize("steps,tol", [(1, 1e-5), (4, 1e-3)])
def test_seed_in_batch_matches_single_seed(steps, tol):
    """Same seed alone and in a batch of 3 (other seeds before and after it), after `steps` training steps."""
    epochs = 1 if steps == 1 else 2
    tr1, s1, m1 = _run(_kwargs(_argv("recipe"), steps_per_epoch=steps // epochs), [11], epochs=epochs)
    tr3, s3, m3 = _run(_kwargs(_argv("recipe"), steps_per_epoch=steps // epochs), [4, 11, 9], epochs=epochs)
    a, b = _seed0(tr1.inference_params(s1)), jax.tree.map(lambda x: x[1], tr3.inference_params(s3))
    exact = _bitwise(a, b)
    d = _max_diff(a, b)
    print(f"seed 11 alone vs in a batch of 3, after {steps} training steps: bitwise {exact}, "
          f"max relative |diff| {d:.3g}")
    assert d < tol
    assert abs(float(m1["total_loss"][0]) - float(m3["total_loss"][1])) < 1e-3


def test_seeds_independent():
    kw = _kwargs(_argv("recipe"), steps_per_epoch=2)
    tr, sa, _ = _run(kw, [1, 2, 3], epochs=2)
    tr2, sb, _ = _run(_kwargs(_argv("recipe"), steps_per_epoch=2), [1, 77, 3], epochs=2)
    pa, pb = tr.inference_params(sa), tr2.inference_params(sb)
    for i in (0, 2):
        assert _bitwise(jax.tree.map(lambda x: x[i], pa), jax.tree.map(lambda x: x[i], pb))
    assert not _bitwise(jax.tree.map(lambda x: x[1], pa), jax.tree.map(lambda x: x[1], pb))
    assert _bitwise(jax.tree.map(lambda x: x[0], sa["env"].obs), jax.tree.map(lambda x: x[0], sb["env"].obs))


# ------------------------------------------------------------------ files


def test_files_load(tmp_path):
    argv = ["--seeds", "3,4", "--total-steps", "4096", "--entropy-final", "0", "--codol-init", "project",
            "--regime-suffix=-vmaptest", "--output-root", str(tmp_path), "--ppo", "entropy_final=0.001",
            "num_envs=32", "batch_size=8", "num_minibatches=4", "num_steps=8", "update_epochs=2", "num_evals=5",
            "num_eval_envs=4"]
    ppo_vmap.main(argv)
    root = tmp_path / "2link_muscle_mn" / "codol_reach"
    runs = sorted(root.iterdir())
    assert [r.name for r in runs] == [f"2link_muscle_mn__gru64__codol-vmaptest__s{s}" for s in (3, 4)]
    for r in runs:
        names = {p.name for p in r.iterdir()}
        steps = sorted(int(n[len("params_step_"):-4]) for n in names if n.startswith("params_step_"))
        assert len(steps) == 4 and steps == [1024 * (i + 1) for i in range(4)], steps
        assert {"config.json", "metrics.csv", "metrics_history.pkl", "checkpoints.json", "params_init.pkl",
                "params_milestone_80.pkl", "params_milestone_90.pkl", "params_milestone_100.pkl",
                "params_final.pkl", "summary.json", "training_curves.png"} <= names
        cfg = json.loads((r / "config.json").read_text())
        assert cfg["rl_trainer"] == {"name": "ppo_vmap", "seeds_trained_together": [3, 4]} and "trainer" not in cfg
        assert cfg["seed"] == int(r.name[-1])
        assert cfg["ppo_kwargs"]["seed"] == cfg["seed"]
        hist = pickle.loads((r / "metrics_history.pkl").read_bytes())
        assert len(hist) == 5 and "training/clip_frac" in hist[-1] and "eval/episode_reward" in hist[0]
        params, nets, env, config = mn_env.load_checkpoint(r)
        out, h = nets.policy_network.apply(params[0], params[1], {"state": jnp.zeros(19)}, jnp.zeros(64))
        assert out.shape == (12,) and bool(jnp.all(jnp.isfinite(out)))
        final = pickle.loads((r / "params_final.pkl").read_bytes())
        last = pickle.loads((r / f"params_step_{steps[-1]}.pkl").read_bytes())
        assert _bitwise(final, last)
    # the two seeds trained differently
    a = pickle.loads((runs[0] / "params_final.pkl").read_bytes())
    b = pickle.loads((runs[1] / "params_final.pkl").read_bytes())
    assert not _bitwise(a[1], b[1])


def test_checkpoint_tree_matches_brax_run():
    """A params pickle has the pytree structure, shapes and dtypes of an existing brax codol checkpoint."""
    from pathlib import Path
    from rnn_sysid.train_variants import CKPT_ROOT
    ref = CKPT_ROOT / "2link_muscle_mn" / "codol_reach" / "2link_muscle_mn__gru64__codol__s0" / "params_init.pkl"
    if not ref.exists():
        pytest.skip("no brax codol checkpoint")
    brax_p = pickle.loads(Path(ref).read_bytes())
    tr = ppo_vmap.VmapPPO(**_kwargs(_argv("recipe")))
    ours = ppo_vmap.host_params(jax.device_get(tr.inference_params(tr.init([0]))), 0)
    assert jax.tree.structure(brax_p) == jax.tree.structure(ours)
    for x, y in zip(jax.tree.leaves(brax_p), jax.tree.leaves(ours)):
        assert np.shape(x) == np.shape(y) and np.asarray(x).dtype == np.asarray(y).dtype
    # brax seed 0's initial policy is our seed 0's initial policy (same key derivation; that run was initialised on an
    # H100, whose orthogonal-init QR differs from other GPUs in the last bits)
    assert _max_diff(brax_p[1:], ours[1:]) < 1e-5
