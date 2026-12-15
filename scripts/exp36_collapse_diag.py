"""What are the late collapses of supervised training (exp_36)?

Phase 1: trains the given networks exactly as `train_supervised` does (same make_trainer, vmapped over seeds) but
records EVERY update (batch gradient norm before clipping, loss, reward, parameter step norm, learning rate) and
keeps the full training state (weights, Adam moments, normalizer, key) at every chunk of 100 updates.
Phase 2: for each seed, the first update whose batch gradient norm exceeds --thresh (after update 500): replays
up to the update before it, then for that batch: per-trial loss and gradient norm, and for the worst trial and the
median trial a per-step record of the arm (joint angles/velocities, limits, muscle lengths/velocities, activations,
commands, hand distance) and the adjoints dL/dh_t, dL/d(arm state)_t (how the backward pass grows over time).
Writes <out>/diag_<regime>.npz + .pkl and prints a summary. Writes no checkpoints.

Usage: python scripts/exp36_collapse_diag.py --regime base --seeds 0-3 --lr 3e-3 --batch 64 --updates 15000
"""
import argparse
import pickle
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import optax

from rnn_sysid import mn_arm, mn_env, train_supervised as ts

jax.config.update("jax_default_matmul_precision", "highest")
OUT = Path("scratch/exp36_collapse_diag")

ap = argparse.ArgumentParser()
ap.add_argument("--regime", default="base")
ap.add_argument("--seeds", default="0-3")
ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--updates", type=int, default=15000)
ap.add_argument("--st-width", type=float, default=0.01)
ap.add_argument("--command-noise", type=float, default=0.0)
ap.add_argument("--clip", type=float, default=1.0)
ap.add_argument("--thresh", type=float, default=1e3)
ap.add_argument("--tag", default="")
ap.add_argument("--reuse", action="store_true", help="skip phase 1: load the recorded updates and snapshots")
ap.add_argument("--after", type=int, default=500, help="dissect the first exploding update after this one")
ap.add_argument("--only-seeds", default="", help="dissect only these seeds")
args = ap.parse_args()
jax.config.update("jax_compilation_cache_dir", ts.JAX_CACHE)
OUT.mkdir(parents=True, exist_ok=True)
name = f"diag_{args.regime}{args.tag}"

seeds = ts.parse_seeds(args.seeds)
built = [ts.build(64, s, 0.01, 0.1, 1.0) for s in seeds]
env, test_env, networks, _, _ = built[0]
train_env = ts.train_env_for(env, args.regime, mn_env.force_radius_N(env.arm))
T = 300
kw = dict(T=T, batch=args.batch, lr=args.lr, lr_final=1e-5, updates=args.updates, clip=args.clip, activity_cost=0.01,
          activity_derivative_cost=0.1, remat=True, unroll=5, command_noise=args.command_noise, st_width=args.st_width)
init, update, _, evaluate, trial_terms = ts.make_trainer(train_env, test_env, networks, **kw)
schedule = optax.linear_schedule(args.lr, 1e-5, args.updates)
params = [ts.init_params(networks, env, s) for s in seeds]
state = jax.jit(jax.vmap(init))(ts.stack([p[1] for p in params]), ts.stack([p[0] for p in params]), jp.asarray(seeds))


def update_rec(st, _=None):
    new, m = update(st)
    m["step_norm"] = optax.global_norm(jax.tree_util.tree_map(lambda a, b: a - b, new["policy"], st["policy"]))
    return new, m


chunk_v = jax.jit(jax.vmap(lambda st: jax.lax.scan(update_rec, st, None, length=100)))
evaluate_v = jax.jit(jax.vmap(evaluate))
update_v = jax.jit(jax.vmap(update_rec))

# ---------------- phase 1: train, record every update ----------------
if args.reuse:
    R = dict(np.load(OUT / f"{name}_updates.npz"))
    test_R = R.pop("test_R")
    with open(OUT / f"{name}_snaps.pkl", "rb") as f:
        snaps = pickle.load(f)
else:
    snaps, rec, ev = {0: jax.device_get(state)}, [], []
    for c in range(0, args.updates, 100):
        state, m = chunk_v(state)
        m = jax.device_get(m)
        rec.append({k: np.asarray(m[k]) for k in ("grad_norm", "loss", "reward", "step_norm", "skipped")})
        ev.append(np.asarray(jax.device_get(evaluate_v(state))["test_reward"]))
        snaps[c + 100] = jax.device_get(state)
        if (c + 100) % 1000 == 0:
            g = rec[-1]["grad_norm"]
            print(f"update {c + 100}: test_R {np.round(ev[-1], 0).tolist()} max |g| in chunk {g.max(1).tolist()}", flush=True)
    R = {k: np.concatenate([r[k] for r in rec], 1) for k in rec[0]}       # [S, U]
    test_R = np.stack(ev, 1)                                               # [S, U/100]
    np.savez(OUT / f"{name}_updates.npz", test_R=test_R, **R)
    with open(OUT / f"{name}_snaps.pkl", "wb") as f:
        pickle.dump(snaps, f)
print("\nper 1000 updates, number of updates with batch |g| > 10 / 100 / 1e3 (per seed):")
for i, s in enumerate(seeds):
    W = min(1000, args.updates)
    g = R["grad_norm"][i].reshape(-1, W)
    print(f"  s{s}: " + " ".join(f"{int((r > 10).sum())}/{int((r > 100).sum())}/{int((r > 1e3).sum())}" for r in g))
    print(f"  s{s} test reward every 1000: {np.round(test_R[i, 9::10], 0).tolist()}")
    print(f"  s{s} median |g| per 1000: {np.round(np.median(g, 1), 2).tolist()}; median step norm per 1000: "
          f"{np.round(np.median(R['step_norm'][i].reshape(-1, W), 1), 5).tolist()}")


# ---------------- phase 2: dissect the first exploding batch of each seed ----------------
n_act, n_h = 6, 64
dist_fn = networks.parametric_action_distribution


def probe_episode(normalizer, policy, key, dh, dx):
    """The training episode (same as make_episode) with additive perturbations dh[T, n] on the hidden state and
    dx[T, 10] on the arm state (q, qd, act) before each step; returns the trial loss and per-step records."""
    st = train_env.reset(key)
    eps = (args.command_noise * jax.random.normal(jax.random.fold_in(key, 40_000), (T, n_act)) if args.command_noise > 0
           else jp.zeros((T, n_act)))
    arm = mn_env.body_arm(env.arm, st.info["body"]) if "body" in st.info else env.arm

    def step(carry, x):
        s, h = carry
        e, dh_t, dx_t = x
        logits, h_new = networks.policy_network.apply(normalizer, policy, {"state": s.obs["state"]}, h)
        h_new = h_new + dh_t
        u = dist_fn.postprocess(logits[..., :n_act] + e) if args.command_noise > 0 else dist_fn.mode(logits)
        d = s.data
        s_in = s.replace(data=d.replace(qpos=d.qpos + dx_t[:2], qvel=d.qvel + dx_t[2:4], act=d.act + dx_t[4:]))
        s2 = jax.checkpoint(train_env.step)(s_in, u)
        length, vel, _ = mn_arm.geometry(arm, s2.data.qpos, s2.data.qvel)
        L, _, _, _ = mn_arm.muscle_curves(arm, length, vel)
        out = dict(reward=s2.reward, h=h_new, u=u, q=s2.data.qpos, qd=s2.data.qvel, act=s2.data.act, L=L,
                   V=vel / arm.vmax, dist=s2.metrics["objective_distance"], effort=env._control_effort(u),
                   go=s2.metrics["go_cue"])
        return (s2, h_new), out

    _, out = jax.lax.scan(step, (st, jp.zeros(n_h)), (eps, dh, dx))
    h = out["h"]
    loss = -jp.mean(out["reward"]) + 0.01 * jp.mean(h ** 2) + 0.1 * jp.mean((h[1:] - h[:-1]) ** 2)
    if args.st_width > 0:
        loss = loss - jp.mean(ts.straight_through(train_env, out["dist"], out["effort"], args.st_width))
    return loss, out


@jax.jit
def probe(normalizer, policy, key):
    z = (jp.zeros((T, n_h)), jp.zeros((T, 10)))
    (loss, out), (g_dh, g_dx) = jax.value_and_grad(lambda a, b: probe_episode(normalizer, policy, key, a, b),
                                                   argnums=(0, 1), has_aux=True)(*z)
    g_w = jax.grad(lambda p: probe_episode(normalizer, p, key, *z)[0])(policy)
    return loss, out, jp.linalg.norm(g_dh, axis=1), jp.abs(g_dx), optax.global_norm(g_w)


per_trial = jax.jit(lambda pol, norm, keys: jax.vmap(jax.value_and_grad(trial_terms, has_aux=True),
                                                     in_axes=(None, None, 0))(pol, norm, keys))
q_lo, q_hi = np.asarray(env.arm.q_lo), np.asarray(env.arm.q_hi)
results = {}
for i, s in enumerate(seeds):
    if args.only_seeds and s not in ts.parse_seeds(args.only_seeds):
        continue
    g = R["grad_norm"][i]
    big = np.nonzero((g > args.thresh) & (np.arange(len(g)) >= args.after))[0]
    if not len(big):
        print(f"\nseed {s}: no update with |g| > {args.thresh:g}; max |g| {g.max():.3g}")
        continue
    u_star = int(big[0])                 # index: the (u_star+1)-th update
    c = (u_star // 100) * 100
    st = jax.device_put(snaps[c])
    for _ in range(u_star - c):
        st, _ = update_v(st)
    one = ts.index(st, i)
    _, k = jax.random.split(one["key"])
    keys = jax.random.split(k, args.batch)
    (losses, aux), g_trials = per_trial(one["policy"], one["normalizer"], keys)
    tn = np.asarray(jax.vmap(optax.global_norm)(g_trials))
    g_mean = optax.global_norm(jax.tree_util.tree_map(lambda x: jp.mean(x, 0), g_trials))
    order = np.argsort(tn)[::-1]
    worst, med = int(order[0]), int(order[len(order) // 2])
    g_wo = optax.global_norm(jax.tree_util.tree_map(lambda x: (jp.sum(x, 0) - x[worst]) / (args.batch - 1), g_trials))
    lr_now = float(schedule(u_star))
    print(f"\n=== seed {s}: first |g| > {args.thresh:g} at update {u_star + 1} (|g| logged {g[u_star]:.3g}; replayed "
          f"batch mean |g| {float(g_mean):.3g}); learning rate then {lr_now:.3g} ({lr_now / args.lr:.3f} of the start); "
          f"loss {float(jp.mean(losses)):.4f} (finite: {bool(np.all(np.isfinite(np.asarray(losses))))})")
    print(f"  test reward before: {np.round(test_R[i, max(0, u_star // 100 - 5):u_star // 100 + 1], 0).tolist()}, "
          f"after: {np.round(test_R[i, u_star // 100 + 1:u_star // 100 + 8], 0).tolist()}")
    print(f"  per-trial |g|: top 5 {np.array2string(tn[order[:5]], precision=3)}, median {np.median(tn):.3g}, "
          f"10th pct {np.percentile(tn, 10):.3g}; batch |g| without the worst trial {float(g_wo):.3g}")
    print(f"  per-trial loss: worst trial {float(losses[worst]):.4f}, batch range [{float(losses.min()):.3f}, "
          f"{float(losses.max()):.3f}]; trials with |g| > 100: {int((tn > 100).sum())}")
    print(f"  |g| over the 20 updates before: {np.array2string(g[max(0, u_star - 20):u_star], precision=2)}")
    print(f"  |g| over the 20 updates from it: {np.array2string(g[u_star:u_star + 20], precision=2)}")
    print(f"  parameter step norm 20 before / 20 from: {np.array2string(R['step_norm'][i][u_star - 20:u_star], precision=4)} / "
          f"{np.array2string(R['step_norm'][i][u_star:u_star + 20], precision=4)}")
    nrm = one["normalizer"]
    seed_res = dict(u_star=u_star, trial_gnorm=tn, losses=np.asarray(losses), lr=lr_now,
                    norm_mean=np.asarray(nrm.mean["state"]), norm_std=np.asarray(nrm.std["state"]))
    for label, j in (("worst", worst), ("median", med)):
        loss, out, adj_h, adj_x, gw = jax.device_get(probe(one["normalizer"], one["policy"], keys[j]))
        q, qd, L, V, act, u = (np.asarray(out[k]) for k in ("q", "qd", "L", "V", "act", "u"))
        at_lim = (q <= q_lo + 1e-6) | (q >= q_hi - 1e-6)
        t_peak = int(np.argmax(adj_h))
        grid = np.arange(0, T, 20)
        go = np.asarray(out["go"])
        st0 = jax.jit(train_env.reset)(keys[j])
        if "body" in st0.info:
            print(f"  [{label}] body: " + ", ".join(f"{k} {np.array2string(np.asarray(v), precision=2)}" for k, v in st0.info["body"].items()))
        print(f"  [{label}] go cue from step {int(np.argmax(go > 0)) if go.max() > 0 else 'none (catch trial)'}; every 20 steps: "
              f"dist (cm) {np.array2string(100 * np.asarray(out['dist'])[grid], precision=1, max_line_width=250)}; "
              f"log10|dL/dh| {np.array2string(np.log10(adj_h[grid] + 1e-30), precision=1, max_line_width=250)}; "
              f"|qd| {np.array2string(np.abs(qd[grid]).max(1), precision=2, max_line_width=250)}")
        print(f"  [{label} trial {j}] |g| {tn[j]:.3g} (probe {float(gw):.3g}), loss {float(loss):.4f}, "
              f"final dist {100 * float(out['dist'][-1]):.2f} cm, max |qd| {np.abs(qd).max():.2f} rad/s, "
              f"steps at a joint limit (shoulder, elbow) {at_lim.sum(0).tolist()}, min / max normalized muscle length "
              f"{np.round(L.min(0), 3).tolist()} / {np.round(L.max(0), 3).tolist()}, steps with any |V| >= 1 "
              f"{int((np.abs(V) >= 1).any(1).sum())}, steps with any u > 0.99 {int((u > 0.99).any(1).sum())}")
        print(f"     |dL/dh_t| at t = 0, 50, 100, 150, 200, 250, 299: "
              f"{np.array2string(adj_h[[0, 50, 100, 150, 200, 250, 299]], precision=3)}; peak {adj_h.max():.3g} at "
              f"step {t_peak}; |dL/dqd_t| (max over joints) at those steps "
              f"{np.array2string(adj_x[[0, 50, 100, 150, 200, 250, 299]][:, 2:4].max(1), precision=3)}")
        lo, hi = max(0, t_peak - 15), min(T, t_peak + 15)
        a2s = lambda x, p: np.array2string(np.asarray(x, dtype=np.float64), precision=p, max_line_width=250, suppress_small=True)
        print(f"     around the peak (steps {lo}-{hi}): log10|dL/dh| {a2s(np.log10(adj_h[lo:hi] + 1e-30), 1)}")
        print(f"       q (shoulder; elbow) {a2s(q[lo:hi, 0], 2)}; {a2s(q[lo:hi, 1], 2)}")
        print(f"       qd {a2s(qd[lo:hi, 0], 1)}; {a2s(qd[lo:hi, 1], 1)}")
        print(f"       min L {a2s(L[lo:hi].min(1), 3)}  max|V| {a2s(np.abs(V[lo:hi]).max(1), 2)}  max u {a2s(u[lo:hi].max(1), 2)}")
        seed_res[label] = dict(trial=j, adj_h=adj_h, adj_x=adj_x, **{k: np.asarray(v) for k, v in out.items()})
    results[s] = seed_res
with open(OUT / f"{name}_dissect_after{args.after}.pkl", "wb") as f:
    pickle.dump(results, f)
print("done", flush=True)
