"""exp_40: supervised training on task 2 (Codol random reaches) with the similarity penalty of Qian and Pehlevan 2025
(`similarity_penalty.py`), from random (project) starting weights or from a trained checkpoint.

Same recipe as `train_supervised.py --task codol --codol-init project` (BPTT through the arm, paper's small held
action noise, batch 256, per-trial clip 10, global clip 1, Adam, linear decay lr -> 1e-5), plus

    grad = clipped_mean_trials(grad task loss) + lam * grad penalty

The penalty is computed on P extra trials per update (own random reaches, same noise kind), pooled over trials and all
500 steps; the references are driven by the new network's observations on those trials (see similarity_penalty.py).
The penalty gradient is split into one term per penalty trial (dS/dh_i pulled back through trial i), and each term is
clipped to --pen-clip x the median term norm: single trials' backward passes through the arm occasionally explode
(seen up to 1e13 without this), as for the task gradient (per-trial clip 10).
lam = 0 gives exactly the plain trainer's update (the penalty trials use a separate key), so random init + lam 0
reproduces `codol-sl` of the same seed.

Many networks in one compiled program: every combination of --seeds x --lams x --srcs, vmapped.
Run name: 2link_muscle_mn__gru64__<cell>__s<seed>, cell = --name.format(lam=..., src=...).
--init: "random" or a cell format (e.g. "codol-x40r-lam{src}-sl"); params_final.pkl of <init cell>__s<seed> is the start
(observation normalizer and policy; fresh Adam state).

    python -m rnn_sysid.train_penalty --seeds 0-3 --lams 0,0.01,0.1 --name "codol-x40r-lam{lam}-sl" --updates 15000
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import pickle
import sys
import time
from datetime import datetime

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jp
import numpy as np
import optax
from brax.training.acme import running_statistics

from rnn_sysid import similarity_penalty as sp
from rnn_sysid import train_supervised as ts
from rnn_sysid.train_variants import BODY, CKPT_ROOT

jax.config.update("jax_default_matmul_precision", "highest")


def run_dir(cell, seed):
    from rnn_sysid import mn_codol
    return CKPT_ROOT / BODY / mn_codol.TASK / f"{BODY}__gru64__{cell}__s{seed}"


def load(cell, seed, file="params_final.pkl"):
    with open(run_dir(cell, seed) / file, "rb") as f:
        return pickle.load(f)                      # (normalizer, policy, value)


def make_trainer(train_env, test_env, networks, *, T, batch, pen_batch, lr, lr_final, updates, clip, trial_clip,
                 activity_cost, activity_derivative_cost, action_noise, unroll=5, pen_clip=5.0):
    """Functions of ONE network's state {policy, opt_state, normalizer, key, lam}; refs = (ref_norm, ref_policy) stacked
    over references (shared by all networks; not vmapped)."""
    opt = optax.chain(optax.clip_by_global_norm(clip), optax.adam(optax.linear_schedule(lr, lr_final, updates)))
    episode = ts.make_episode(train_env, networks, T, remat=True, unroll=unroll, action_noise=action_noise)
    test_episode = ts.make_episode(test_env, networks, T, remat=False, unroll=unroll)

    def trial_terms(policy, normalizer, key):
        out = episode(normalizer, policy, key)
        h = out["h"]
        act, dact = jp.mean(jp.square(h)), jp.mean(jp.square(h[1:] - h[:-1]))
        reward = jp.mean(out["reward"])
        go = jp.max(out["go"])
        aux = dict(reward=reward, activity=act, activity_derivative=dact, nan=jp.max(out["nan"]), go=go,
                   success=out["success"][-1] * go, final_dist=out["dist"][-1] * go,
                   obs=jax.lax.stop_gradient(out["obs"]))
        return -reward + activity_cost * act + activity_derivative_cost * dact, aux

    def pen_fn(policy, normalizer, keys, refs):
        out = jax.vmap(lambda k: episode(normalizer, policy, k))(keys)
        obs = jax.lax.stop_gradient(out["obs"]["state"])                       # [P, T, d]
        ref_h = jax.vmap(lambda n_, p_: sp.reference_hidden(networks, n_, p_, obs))(*refs)
        ref_K = jax.vmap(sp.readout)(refs[1])
        S, S_each = sp.penalty(out["h"], policy, ref_h, ref_K)
        return S, S_each

    def pen_grad(policy, normalizer, keys, refs):
        """Gradient of the pooled penalty, split into one term per trial (chain rule: dS/dh_i pulled back through
        trial i's closed loop) plus the direct readout term; each trial's term is clipped to pen_clip x the median
        trial norm (non-finite trials dropped), as the task gradient is clipped per trial. Sum of unclipped terms =
        the exact gradient (test)."""
        out = jax.vmap(lambda k: episode(normalizer, policy, k))(keys)
        obs = jax.lax.stop_gradient(out["obs"]["state"])
        ref_h = jax.vmap(lambda n_, p_: sp.reference_hidden(networks, n_, p_, obs))(*refs)
        ref_K = jax.vmap(sp.readout)(refs[1])
        (S, S_each), (g_h, g_direct) = jax.value_and_grad(
            lambda hh, pp: sp.penalty(hh, pp, ref_h, ref_K), argnums=(0, 1), has_aux=True)(
            jax.lax.stop_gradient(out["h"]), policy)

        def trial_g(k, ct):
            _, vjp = jax.vjp(lambda p: episode(normalizer, p, k)["h"], policy)
            return vjp(ct)[0]
        g_trials = jax.vmap(trial_g)(keys, g_h)
        norms = jax.vmap(optax.global_norm)(g_trials)
        finite = jp.isfinite(norms)
        c = pen_clip * jp.nanmedian(jp.where(finite, norms, jp.nan))
        scale = jp.where(finite, jp.minimum(1.0, c / jp.maximum(norms, 1e-12)), 0.0)
        g = jax.tree_util.tree_map(
            lambda gt, gd: jp.sum(jp.where(finite.reshape((-1,) + (1,) * (gt.ndim - 1)), gt, 0.0)
                                  * scale.reshape((-1,) + (1,) * (gt.ndim - 1)), 0) + gd, g_trials, g_direct)
        raw = jax.tree_util.tree_map(lambda gt, gd: jp.sum(gt, 0) + gd, g_trials, g_direct)
        return S, S_each, g, dict(pen_grad_raw=optax.global_norm(raw), pen_trials_clipped=jp.mean(scale < 1.0),
                                  pen_trial_max=jp.max(norms))

    def init(policy, normalizer, seed, lam, data_offset):
        return dict(policy=policy, opt_state=opt.init(policy), normalizer=normalizer, lam=lam,
                    key=jax.random.PRNGKey(10_000 + seed + data_offset))

    def update(state, refs):
        key, k = jax.random.split(state["key"])
        policy, opt_state, normalizer, lam = state["policy"], state["opt_state"], state["normalizer"], state["lam"]
        keys = jax.random.split(k, batch)
        (losses, aux), g_trials = jax.vmap(jax.value_and_grad(trial_terms, has_aux=True),
                                           in_axes=(None, None, 0))(policy, normalizer, keys)
        loss = jp.mean(losses)
        g_task, tnorm = ts.clipped_mean(g_trials, trial_clip)
        pkeys = jax.random.split(jax.random.fold_in(k, 777), pen_batch)
        S, S_each, g_pen, pinfo = pen_grad(policy, normalizer, pkeys, refs)
        pen_ok = jp.isfinite(optax.global_norm(g_pen))
        grads = jax.tree_util.tree_map(lambda a, b: a + jp.where((lam > 0) & pen_ok, lam * b, 0.0), g_task, g_pen)
        finite = jp.isfinite(optax.global_norm(grads)) & jp.isfinite(loss)
        grads = jax.tree_util.tree_map(lambda g: jp.where(finite, g, 0.0), grads)
        upd, new_opt = opt.update(grads, opt_state, policy)
        new_policy = optax.apply_updates(policy, upd)
        keep = lambda new, old: jax.tree_util.tree_map(lambda a, b: jp.where(finite, a, b), new, old)
        new_norm = running_statistics.update(normalizer, aux.pop("obs"))
        n_go = jp.maximum(jp.sum(aux["go"]), 1.0)
        m = dict(loss=loss, reward=jp.mean(aux["reward"]), activity=jp.mean(aux["activity"]),
                 activity_derivative=jp.mean(aux["activity_derivative"]), nan=jp.mean(aux["nan"]),
                 success=jp.sum(aux["success"]) / n_go, final_dist=jp.sum(aux["final_dist"]) / n_go,
                 grad_norm=optax.global_norm(jax.tree_util.tree_map(lambda g: jp.mean(g, 0), g_trials)),
                 task_grad_norm=optax.global_norm(g_task), pen_grad_norm=optax.global_norm(g_pen),
                 S=S, S_min=jp.min(S_each), S_max=jp.max(S_each), pen_nonfinite=1.0 - pen_ok, **pinfo,
                 skipped=1.0 - finite, skipped_large=jp.float32(0.0),
                 trial_grad_max=jp.max(tnorm), trial_grad_median=jp.median(tnorm),
                 trials_clipped=jp.mean(tnorm > trial_clip), trials_nonfinite=jp.mean(~jp.isfinite(tnorm)))
        new_state = dict(policy=keep(new_policy, policy), opt_state=keep(new_opt, opt_state),
                         normalizer=keep(new_norm, normalizer), key=key, lam=lam)
        return new_state, m

    def chunk(state, refs, n):
        state, m = jax.lax.scan(lambda s, _: update(s, refs), state, None, length=n)
        last = jax.tree_util.tree_map(lambda x: x[-1], m)
        return state, {**last, "skipped": jp.sum(m["skipped"]), "grad_norm_max": jp.max(m["grad_norm"]),
                       "pen_grad_raw_max": jp.max(m["pen_grad_raw"]), "pen_grad_max": jp.max(m["pen_grad_norm"]),
                       "pen_trials_clipped_mean": jp.mean(m["pen_trials_clipped"]),
                       "S_mean_chunk": jp.mean(m["S"]), "pen_nonfinite": jp.sum(m["pen_nonfinite"])}

    def evaluate(state):
        out = jax.vmap(lambda k: test_episode(state["normalizer"], state["policy"], k))(
            jax.random.split(jax.random.PRNGKey(0), 64))
        return dict(test_success=jp.mean(out["success"][:, -1]), test_final_dist=jp.mean(out["dist"][:, -1]),
                    test_reward=jp.mean(jp.sum(out["reward"], 1)), test_peak_u=jp.max(out["u"]))

    return init, update, chunk, evaluate, pen_fn, pen_grad


def main():
    from rnn_sysid import mn_codol
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-3")
    ap.add_argument("--lams", default="0", help="comma-separated penalty weights")
    ap.add_argument("--srcs", default="", help="comma-separated values substituted for {src} in --init/--name")
    ap.add_argument("--init", default="random", help='"random" or a cell format with {src}/{lam}')
    ap.add_argument("--name", required=True, help="cell format, e.g. codol-x40r-lam{lam}-sl")
    ap.add_argument("--refs", default="codol-sl", help="reference cell")
    ap.add_argument("--ref-seeds", default="0-15")
    ap.add_argument("--updates", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--pen-batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-final", type=float, default=1e-5)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--trial-clip", type=float, default=10.0)
    ap.add_argument("--pen-clip", type=float, default=5.0,
                    help="each trial's penalty-gradient term clipped to this multiple of the median trial norm")
    ap.add_argument("--data-offset", type=int, default=0, help="added to the data-key seed (0 = plain trainer's keys)")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--bench", type=int, default=0, help="time this many chunks, write nothing")
    args = ap.parse_args()
    assert args.updates % args.eval_every == 0 and args.ckpt_every % args.eval_every == 0
    jax.config.update("jax_compilation_cache_dir", ts.JAX_CACHE)

    seeds = ts.parse_seeds(args.seeds)
    lams = [float(x) for x in args.lams.split(",")]
    srcs = args.srcs.split(",") if args.srcs else [""]
    nets = list(itertools.product(seeds, lams, srcs))
    fmt = lambda f, lam, src: f.format(lam=f"{lam:g}", src=src)
    cells = [fmt(args.name, lam, src) for _, lam, src in nets]
    assert len(set(zip(cells, [n[0] for n in nets]))) == len(nets), "run names collide"
    for c, (s, _, _) in zip(cells, nets):
        assert not (run_dir(c, s) / "params_final.pkl").exists() or args.bench, f"{run_dir(c, s)} exists"

    built = ts.build(64, seeds[0], 0.01, 0.1, 1.0, 0.0, "codol", False)
    env, test_env, networks, _, mta_train = built
    T = int(env._config.episode_length)
    init, _, chunk, evaluate, _, _ = make_trainer(
        env, test_env, networks, T=T, batch=args.batch, pen_batch=args.pen_batch, lr=args.lr, lr_final=args.lr_final,
        updates=args.updates, clip=args.clip, trial_clip=args.trial_clip, activity_cost=0.01,
        activity_derivative_cost=0.1, action_noise=mn_codol.NOISE_STD_PAPER, pen_clip=args.pen_clip)

    starts, configs = [], []
    for s, lam, src in nets:
        cfg = ts.build(64, s, 0.01, 0.1, 1.0, 0.0, "codol", False)[3]
        if args.init == "random":
            starts.append(ts.init_params(networks, env, s))
        else:
            starts.append(load(fmt(args.init, lam, src), s))
        configs.append(cfg)
    ref_seeds = ts.parse_seeds(args.ref_seeds)
    refs_l = [load(args.refs, r) for r in ref_seeds]
    refs = (ts.stack([r[0] for r in refs_l]), ts.stack([r[1] for r in refs_l]))

    state = jax.jit(jax.vmap(init, in_axes=(0, 0, 0, 0, None)))(
        ts.stack([p[1] for p in starts]), ts.stack([p[0] for p in starts]), jp.asarray([n[0] for n in nets]),
        jp.asarray([n[1] for n in nets], jp.float32), args.data_offset)
    chunk_v = jax.jit(jax.vmap(lambda st, rf: chunk(st, rf, args.eval_every), in_axes=(0, None)), donate_argnums=0)
    evaluate_v = jax.jit(jax.vmap(evaluate))
    tags = [f"{c}__s{s}" for c, (s, _, _) in zip(cells, nets)]

    if args.bench:
        t0 = time.time()
        state, m = chunk_v(state, refs)
        jax.block_until_ready(m)
        tc = time.time() - t0
        t0 = time.time()
        for _ in range(args.bench):
            state, m = chunk_v(state, refs)
        jax.block_until_ready(m)
        dt = (time.time() - t0) / (args.bench * args.eval_every)
        print(f"BENCH networks={len(nets)} first_chunk_s={tc:.1f} s_per_update={dt:.4f}", flush=True)
        m = jax.device_get(m)
        for i, t in enumerate(tags):
            print(f"  {t}: S={m['S'][i]:.4f} [{m['S_min'][i]:.4f}, {m['S_max'][i]:.4f}] task_g={m['task_grad_norm'][i]:.4g}"
                  f" pen_g={m['pen_grad_norm'][i]:.4g} lam_eq={m['task_grad_norm'][i] / max(m['pen_grad_norm'][i], 1e-12):.4g}"
                  f" R={m['reward'][i]:.5f}", flush=True)
        return

    dirs = []
    for (s, lam, src), cell, cfg in zip(nets, cells, configs):
        d = run_dir(cell, s)
        d.mkdir(parents=True, exist_ok=True)
        cfg.update(run_id=d.name, start_time=datetime.now().isoformat(), jax_devices=[str(x) for x in jax.devices()],
                   trainer={"kind": "supervised_bptt_similarity_penalty", **vars(args), "seed": s, "lam": lam,
                            "src": src, "init_run": "random" if args.init == "random" else
                            run_dir(fmt(args.init, lam, src), s).name,
                            "references": [run_dir(args.refs, r).name for r in ref_seeds], "rho": sp.RHO,
                            "episode_steps": T, "networks_trained_together": tags,
                            "loss": "-mean(reward) + 0.01 mean(h^2) + 0.1 mean(dh^2); grad += lam * grad mean_j "
                                    "S(null(h), null(h_ref_j)) on pen_batch extra trials"},
                   study={"project": "rnn-sysid", "experiment": "exp_40", "regime": "base", "task": mn_codol.TASK,
                          "action_noise_std": mn_codol.NOISE_STD_PAPER, "init": "project"},
                   provenance={"rnn_sysid": "not a git repository", "packages": mta_train._package_versions(),
                               "slurm": mta_train._slurm_provenance(), "argv": sys.argv})
        (d / "config.json").write_text(json.dumps(cfg, indent=2, default=str))
        dirs.append(d)
    print(f"networks={tags}\nargs={vars(args)}\ndevices={jax.devices()}", flush=True)

    def save(name):
        host = jax.device_get((state["normalizer"], state["policy"]))
        for i, d in enumerate(dirs):
            with open(d / name, "wb") as f:
                pickle.dump((ts.index(host[0], i), ts.index(host[1], i), starts[i][2]), f)

    save("params_init.pkl")
    fields, t0 = None, time.time()
    for it in range(args.eval_every, args.updates + 1, args.eval_every):
        state, m = chunk_v(state, refs)
        ev = evaluate_v(state)
        m, ev = jax.device_get((m, ev))
        rows = []
        for i, d in enumerate(dirs):
            row = {"update": it, "time": time.time() - t0, "trials": it * args.batch,
                   **{k: float(v[i]) for k, v in m.items()}, **{k: float(v[i]) for k, v in ev.items()}}
            row["episode_reward"] = row["reward"] * T
            if fields is None:
                fields = list(row)
            with open(d / "metrics.csv", "w" if it == args.eval_every else "a", newline="") as f:
                w = csv.DictWriter(f, fields)
                if it == args.eval_every:
                    w.writeheader()
                w.writerow(row)
            rows.append(row)
        if it % 500 == 0 or it == args.eval_every:
            print(f"update={it} time={time.time() - t0:.0f}s " + " | ".join(
                f"{t}: test_R={r['test_reward']:.2f} succ={r['test_success']:.2f} S={r['S']:.3f} "
                f"tg={r['task_grad_norm']:.2g} pg={r['pen_grad_norm']:.2g} skip={r['skipped']:.0f}"
                for t, r in zip(tags, rows)), flush=True)
        if it % args.ckpt_every == 0:
            save(f"params_step_{it}.pkl")
    save("params_final.pkl")
    for d, row in zip(dirs, rows):
        (d / "summary.json").write_text(json.dumps({"training_time_s": time.time() - t0, "final": row,
                                                    "end_time": datetime.now().isoformat()}, indent=2))
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
