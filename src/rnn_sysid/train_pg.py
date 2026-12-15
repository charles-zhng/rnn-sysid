"""Plain policy gradient on task 2 (exp_41 rung 2): REINFORCE with returns-to-go from whole sampled trials, no critic,
one gradient step per batch, no importance ratio.

The learner is PPO's (`train_variants.py --fixed-std s`, brax recurrent PPO) with three parts removed: the critic (and
GAE), the reuse of a batch over several epochs and minibatches, and the clipped ratio. What stays as in PPO:

  policy        GRU-64, same factory and starting weights (seed s -> the RL run's weights), sampling
                action = sigmoid(loc + s * eps), eps ~ N(0, 1) redrawn every step (`rl_noise.fixed_std_networks`)
  advantage     A_t = G_t - b_t, G_t = sum_{k >= t} gamma^(k-t) * reward_scale * r_k within the trial (gamma 0.99,
                reward_scale 10), b_t = mean of G_t over the OTHER trials of the batch still running at step t
                (leave-one-out, so the estimate stays unbiased); then standardized over the batch (as PPO; option)
                exp_43 (--linear-baseline, regime codol-fs<s>-pglin): b_t = linear regression of G_t on hand-chosen
                features of the state at t (baseline_features), refit in closed form on each batch and cross-fitted
                over the two halves of the batch (linear_baseline); no value network, no bootstrapping
                exp_50 (--critic-baseline, regime codol-fs<s>-pgcritic): b_t = V(s_t) of a learned critic (brax's MLP
                on privileged_state, starting from the RL run's value weights), trained with brax's value loss
                0.5 * 0.5 * mean (G_t - V(s_t))^2 on the Monte Carlo returns-to-go (critic_terms); no bootstrapping
  loss          -mean(log pi(a_t) * A_t) - entropy_weight * mean(entropy) + activity_cost * mean(h^2)
                + activity_derivative_cost * mean((h_t - h_{t-1})^2), means over the steps of the trial up to its end;
                log pi and entropy as brax computes them (entropy: one sample of the sigmoid's log-Jacobian), entropy
                weight linear in training progress (0.005 -> 0.001); the gradient flows through the network only
                (observations, actions and rewards are data)
  optimizer     Adam, global gradient-norm clip 0.5, learning rate linear in progress from --lr to 1e-5
  normalizer    running mean / std of the observations, updated with each batch (steps up to the trial end) BEFORE the
                gradient step, as brax does; the replay that gives log pi uses the updated normalizer

What differs from PPO, necessarily: a batch is B whole trials of T = 500 steps from reset (PPO: 8192 parallel envs,
64-step windows of a continuing env with resets); steps after the trial's end are simulated but masked. Env steps are
counted as simulated steps, B x 500 per update.

Many networks train in one compiled program (vmap over --seeds), as in train_supervised.py. Checkpoints and logs use
the supervised layout (params_init.pkl, params_step_<update>.pkl incl. the one at 80 % of the updates, params_final.pkl, metrics.csv with `update` and
`test_reward`, config.json with `trainer.updates`), so scripts/codol_pilot_eval.py and codol_plateau_ckpt.py read them.
Regime name `codol-fs<s>-pg`.

    python -m rnn_sysid.train_pg --seeds 0-1 --fixed-std 0.2 --batch 1024 --total-steps 6000000000 --lr 1e-3
"""

from __future__ import annotations

import argparse
import csv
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

from rnn_sysid import rl_noise
from rnn_sysid.train_supervised import (JAX_CACHE, build, index, init_params, make_episode, parse_seeds, stack)
from rnn_sysid.train_variants import BODY, CKPT_ROOT

jax.config.update("jax_default_matmul_precision", "highest")


def returns_to_go(rewards, gamma: float):
    """[..., T] -> G_t = sum_{k >= t} gamma^(k-t) r_k (rewards after a trial's end are 0 already)."""
    def step(g, r):
        g = r + gamma * g
        return g, g
    _, out = jax.lax.scan(step, jp.zeros(rewards.shape[:-1]), jp.moveaxis(rewards, -1, 0), reverse=True)
    return jp.moveaxis(out, 0, -1)


def advantages(G, valid, baseline: bool = True, normalize: bool = True):
    """[B, T] advantages from returns-to-go G and the mask of steps inside the trial (valid, 0/1).
    baseline: subtract b_t = mean of G_t over the other valid trials at step t (leave-one-out; 0 if none).
    normalize: standardize over the valid entries (mean 0, SD 1), as PPO does per minibatch."""
    valid = valid.astype(G.dtype)
    A = G
    if baseline:
        n = jp.sum(valid, 0, keepdims=True)
        s = jp.sum(G * valid, 0, keepdims=True)
        b = jp.where(n > 1, (s - G * valid) / jp.maximum(n - valid, 1.0), 0.0)
        A = G - b
    if normalize:
        m = jp.sum(A * valid) / jp.maximum(jp.sum(valid), 1.0)
        sd = jp.sqrt(jp.sum(jp.square(A - m) * valid) / jp.maximum(jp.sum(valid), 1.0))
        A = (A - m) / (sd + 1e-8)
    return A * valid


def baseline_features(obs):
    """[..., T, F] hand-chosen features of the state at each step (exp_43 linear baseline), from the env's observation
    at step t (before action t): obs["state"] = [go, hand x, y, start x, y, target x, y, ...], obs["privileged_state"]
    = state + [x*_t - hand (2), steps held / 80, step / 500]. Fixed scales (no batch statistics), so a trial's
    features depend on its own past only. Hand speed from the hand positions at t and t-1 (0 at t = 0)."""
    s, p = obs["state"], obs["privileged_state"]
    go, hand, target = s[..., 0], s[..., 1:3], s[..., 5:7]
    tau, held = p[..., -1], p[..., -2]
    e = jp.linalg.norm(p[..., -4:-2], axis=-1) / 0.2                  # distance to the current objective / 20 cm
    D = jp.linalg.norm(target - hand, axis=-1) / 0.2                  # distance to the final target / 20 cm
    dh = jp.concatenate([jp.zeros_like(hand[..., :1, :]), hand[..., 1:, :] - hand[..., :-1, :]], -2)
    v = jp.linalg.norm(dh, axis=-1) / 0.01 / 2.0                      # hand speed / (2 m/s)
    one = jp.ones_like(tau)
    return jp.stack([one, tau, tau ** 2, go, e, e ** 2, D, D ** 2, v, v ** 2, held, held ** 2, e * v, D * tau], -1)


def linear_baseline(G, X, valid, ridge: float = 1e-4):
    """[B, T] baseline b = X w from a least-squares fit of G on the features X [B, T, F] over the valid steps,
    cross-fitted: w fit on the first half of the trials is applied to the second half and vice versa, so no trial's
    baseline depends on its own actions (the policy-gradient estimate stays unbiased). Small ridge for stability."""
    valid = valid.astype(G.dtype)
    B = G.shape[0]
    h = B // 2

    def fit(Xh, Gh, vh):
        Xw = Xh * vh[..., None]
        XtX = jp.einsum("btf,btg->fg", Xw, Xh)
        Xty = jp.einsum("btf,bt->f", Xw, Gh)
        F = XtX.shape[0]
        return jp.linalg.solve(XtX + ridge * (jp.trace(XtX) / F + 1e-12) * jp.eye(F, dtype=G.dtype), Xty)

    w1 = fit(X[:h], G[:h], valid[:h])
    w2 = fit(X[h:], G[h:], valid[h:])
    b = jp.concatenate([X[:h] @ w2, X[h:] @ w1], 0)
    return b * valid


def critic_terms(G, V, valid, vf_coef):
    """exp_50 (--critic-baseline): the learned critic's value V [B, T] used as a baseline only. Returns the
    unstandardized advantage A0 = G - stop_gradient(V) and the value loss 0.5 * vf_coef * mean over valid steps of
    (G - V)^2 (brax recurrent PPO's value loss, mean over the trial's valid steps). The target is the sampled Monte Carlo
    return-to-go G of the whole trial: no value of a later step enters A0 or the target (no bootstrapping)."""
    valid = valid.astype(G.dtype)
    A0 = (G - jax.lax.stop_gradient(V)) * valid
    v_loss = 0.5 * vf_coef * jp.sum(jp.square(G - V) * valid) / jp.maximum(jp.sum(valid), 1.0)
    return A0, v_loss


def pg_surrogate(logp, A, valid):
    """-mean over valid steps of log pi * A (A treated as data): its gradient is the REINFORCE estimate."""
    valid = valid.astype(logp.dtype)
    return -jp.sum(logp * jax.lax.stop_gradient(A) * valid) / jp.maximum(jp.sum(valid), 1.0)


def make_trainer(env, test_env, networks, *, T, batch, lr, lr_final, updates, max_grad_norm, gamma, reward_scale,
                 ent_init, ent_final, activity_cost, activity_derivative_cost, fixed_std, baseline=True,
                 normalize=True, linear=False, critic=False, vf_coef=0.5, value_fn=None):
    """Functions of ONE network's training state {policy, opt_state, normalizer, key, update}; vmap over seeds.
    linear: exp_43 baseline (linear_baseline on baseline_features, cross-fitted) in place of the per-step mean.
    critic: exp_50 baseline = the learned critic's value (critic_terms); the state also holds `value`, and one Adam
    with one global gradient-norm clip runs over {policy, value} (as brax recurrent PPO); the critic is trained on the
    Monte Carlo returns-to-go with brax's value loss (vf_coef 0.5) and the same learning-rate schedule.
    value_fn(value_params, normalizer, data) -> V [B, T] replaces the critic (default: networks.value_network on the
    recorded observations; tests use it to substitute another baseline)."""
    assert not (critic and linear), "--critic-baseline and --linear-baseline are exclusive"
    n = int(networks.rnn_hidden_size)
    n_act = int(env.action_size)
    dist = networks.parametric_action_distribution
    sched = optax.linear_schedule(lr, lr_final, updates)
    opt = optax.chain(optax.clip_by_global_norm(max_grad_norm), optax.adam(sched))
    test_episode = make_episode(test_env, networks, T, remat=False)

    def sample_trial(normalizer, policy, key):
        """One trial with sampled actions; returns obs (dict), raw actions [T, n_act], rewards [T], valid [T]."""
        k_env, k_eps = jax.random.split(key)
        st0 = env.reset(k_env)
        eps = jax.random.normal(k_eps, (T, n_act))

        def step(carry, e):
            st, h, alive = carry
            logits, h2 = networks.policy_network.apply(normalizer, policy, {"state": st.obs["state"]}, h)
            raw = logits[..., :n_act] + fixed_std * e
            st2 = env.step(st, dist.postprocess(raw))
            out = dict(obs=st.obs, raw=raw, reward=st2.reward, valid=alive, success=st2.metrics["success"])
            return (st2, h2, alive * (1.0 - st2.done)), out

        _, out = jax.lax.scan(step, (st0, jp.zeros(n), jp.array(1.0)), eps, length=T)
        return out

    def replay(policy, normalizer, obs, raw, key):
        """log pi(raw_t) [T], entropy [T] and h [T, n] along the recorded observations (gradient: network only)."""
        def step(h, x):
            o, a = x
            logits, h2 = networks.policy_network.apply(normalizer, policy, {"state": o}, h)
            return h2, (dist.log_prob(logits, a), logits, h2)
        _, (logp, logits, h) = jax.lax.scan(step, jp.zeros(n), (obs, raw))
        return logp, dist.entropy(logits, key), h

    if value_fn is None:
        def value_fn(value, normalizer, data):
            return networks.value_network.apply(normalizer, value, data["obs"], None)[0]

    def loss_fn(policy, normalizer, data, key, ent_w):
        """policy: the policy parameters; with critic, {"policy": ..., "value": ...}."""
        value = None
        if critic:
            policy, value = policy["policy"], policy["value"]
        keys = jax.random.split(key, data["raw"].shape[0])
        logp, ent, h = jax.vmap(lambda o, a, k: replay(policy, normalizer, o, a, k))(data["obs"]["state"], data["raw"], keys)
        valid = data["valid"]
        nv = jp.maximum(jp.sum(valid), 1.0)
        G = returns_to_go(reward_scale * data["reward"], gamma)
        v_loss = 0.0
        if critic:
            A0, v_loss = critic_terms(G, value_fn(value, normalizer, data), valid, vf_coef)
        elif linear:
            A0 = advantages(G - linear_baseline(G, baseline_features(data["obs"]), valid), valid, False, False)
        else:
            A0 = advantages(G, valid, baseline, False)
        A = advantages(A0, valid, False, normalize)

        def var(x):
            m = jp.sum(x * valid) / nv
            return jp.sum(jp.square(x - m) * valid) / nv
        baseline_r2 = 1.0 - var(A0) / (var(G) + 1e-12)     # share of the variance of G removed by the baseline
        policy_loss = pg_surrogate(logp, A, valid)
        entropy = jp.sum(ent * valid) / nv
        act = jp.sum(jp.mean(jp.square(h), -1) * valid) / nv
        pair = valid[:, 1:] * valid[:, :-1]
        dact = jp.sum(jp.mean(jp.square(h[:, 1:] - h[:, :-1]), -1) * pair) / jp.maximum(jp.sum(pair), 1.0)
        loss = policy_loss - ent_w * entropy + activity_cost * act + activity_derivative_cost * dact + v_loss
        aux = dict(policy_loss=policy_loss, entropy=entropy, activity=act, activity_derivative=dact,
                   baseline_r2=jax.lax.stop_gradient(baseline_r2))
        if critic:
            aux["v_loss"] = jax.lax.stop_gradient(v_loss)
        return loss, aux

    def init(policy, normalizer, seed, value=None):
        """With critic, `value` (the critic's starting parameters) is required."""
        params = dict(policy=policy, value=value) if critic else policy
        st = dict(policy=policy, opt_state=opt.init(params), normalizer=normalizer,
                  key=jax.random.PRNGKey(20_000 + seed), update=jp.array(0, jp.int32))
        if critic:
            st["value"] = value
        return st

    def update(state, _=None):
        key, k_roll, k_ent = jax.random.split(state["key"], 3)
        progress = state["update"].astype(jp.float32) / updates
        ent_w = ent_init + (ent_final - ent_init) * progress
        data = jax.vmap(lambda k: sample_trial(state["normalizer"], state["policy"], k))(jax.random.split(k_roll, batch))
        data = jax.lax.stop_gradient(data)
        normalizer = running_statistics.update(state["normalizer"], data["obs"], weights=data["valid"])
        params = dict(policy=state["policy"], value=state["value"]) if critic else state["policy"]
        (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, normalizer, data, k_ent, ent_w)
        gnorm = optax.global_norm(grads)
        upd, opt_state = opt.update(grads, state["opt_state"], params)
        params = optax.apply_updates(params, upd)
        new = dict(policy=params["policy"] if critic else params, opt_state=opt_state, normalizer=normalizer,
                   key=key, update=state["update"] + 1)
        if critic:
            new["value"] = params["value"]
            aux["grad_norm_policy"] = optax.global_norm(grads["policy"])
            aux["grad_norm_value"] = optax.global_norm(grads["value"])
        ended = jp.max(data["success"], 1)
        return new, dict(loss=loss, grad_norm=gnorm, reward=jp.mean(data["reward"]), ended=jp.mean(ended),
                         trial_steps=jp.mean(jp.sum(data["valid"], 1)), entropy_weight=ent_w,
                         learning_rate=sched(state["update"]), **aux)

    def chunk(state, k: int):
        state, m = jax.lax.scan(update, state, None, length=k)
        return state, {**jax.tree_util.tree_map(lambda x: x[-1], m), "grad_norm_max": jp.max(m["grad_norm"])}

    def evaluate(state):
        """64 deterministic test trials (as train_supervised.py)."""
        out = jax.vmap(lambda k: test_episode(state["normalizer"], state["policy"], k))(
            jax.random.split(jax.random.PRNGKey(0), 64))
        return dict(test_success=jp.mean(out["success"][:, -1]), test_final_dist=jp.mean(out["dist"][:, -1]),
                    test_reward=jp.mean(jp.sum(out["reward"], 1)), test_peak_u=jp.max(out["u"]))

    return init, update, chunk, evaluate, dict(sample_trial=sample_trial, replay=replay, loss_fn=loss_fn)


def pg_regime_name(fixed_std, linear, critic, activity_cost=0.01, suffix=""):
    """Regime (cell) name of a train_pg run, e.g. codol-fs0.2-pglin; `suffix` (exp_54) is appended last."""
    return f"codol-fs{fixed_std:g}-pg" + ("lin" if linear else "") + ("critic" if critic else "") + (
        f"-ac{activity_cost:g}" if activity_cost != 0.01 else "") + suffix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0", help='networks trained together, e.g. "0-15"')
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--fixed-std", type=float, default=0.2, help="pre-sigmoid SD of the sampled actions")
    ap.add_argument("--batch", type=int, default=1024, help="whole trials per gradient step (per network)")
    ap.add_argument("--total-steps", type=float, default=6e9, help="simulated env steps (batch x 500 per update)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-final", type=float, default=1e-5)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--reward-scale", type=float, default=10.0)
    ap.add_argument("--ent-init", type=float, default=0.005)
    ap.add_argument("--ent-final", type=float, default=0.001)
    ap.add_argument("--activity-cost", type=float, default=0.01)
    ap.add_argument("--activity-derivative-cost", type=float, default=0.1)
    ap.add_argument("--no-baseline", action="store_true", help="A = G (no per-step batch-mean baseline)")
    ap.add_argument("--no-normalize", action="store_true", help="do not standardize the advantages")
    ap.add_argument("--linear-baseline", action="store_true",
                    help="exp_43: baseline = cross-fitted linear regression of G on state features (baseline_features), "
                         "refit on every batch; regime name codol-fs<s>-pglin")
    ap.add_argument("--critic-baseline", action="store_true",
                    help="exp_50: baseline = the learned critic's value (brax's MLP critic on privileged_state, brax's "
                         "value loss, vf_coef 0.5, one Adam and one gradient clip over policy and critic, same "
                         "learning-rate schedule), trained on the Monte Carlo returns-to-go, no bootstrapping; regime "
                         "name codol-fs<s>-pgcritic")
    ap.add_argument("--vf-coef", type=float, default=0.5, help="value-loss weight with --critic-baseline (brax default)")
    ap.add_argument("--regime-suffix", default="",
                    help="exp_54: appended to the regime name (e.g. -eq48e9), so a variant gets a cell name of its "
                         "own (default: none)")
    ap.add_argument("--matmul-precision", choices=["highest", "unset"], default="highest",
                    help="exp_54: jax_default_matmul_precision for training. highest: as before (set at import); "
                         "unset: JAX's default, as the brax PPO runs of train_variants.py (which never set it)")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--tag", default="")
    ap.add_argument("--bench", type=int, default=0, help="benchmark only: time this many chunks, write nothing")
    args = ap.parse_args()
    if args.matmul_precision == "unset":
        jax.config.update("jax_default_matmul_precision", None)
    jax.config.update("jax_compilation_cache_dir", JAX_CACHE)

    seeds = parse_seeds(args.seeds)
    built = [build(args.hidden, s, args.activity_cost, args.activity_derivative_cost, 1.0, task="codol") for s in seeds]
    env, test_env, networks, _, mta_train = built[0]
    networks = rl_noise.fixed_std_networks(networks, args.fixed_std)
    T = int(env._config.episode_length)
    updates = int(round(args.total_steps / (args.batch * T)))
    updates -= updates % (5 * args.eval_every)       # so that 80 % of the updates is an evaluation point
    if updates == 0:
        raise SystemExit("--total-steps too small for one chunk of 5 x --eval-every updates")

    init, _, chunk, evaluate, _ = make_trainer(
        env, test_env, networks, T=T, batch=args.batch, lr=args.lr, lr_final=args.lr_final, updates=updates,
        max_grad_norm=args.max_grad_norm, gamma=args.gamma, reward_scale=args.reward_scale, ent_init=args.ent_init,
        ent_final=args.ent_final, activity_cost=args.activity_cost,
        activity_derivative_cost=args.activity_derivative_cost, fixed_std=args.fixed_std,
        baseline=not args.no_baseline, normalize=not args.no_normalize, linear=args.linear_baseline,
        critic=args.critic_baseline, vf_coef=args.vf_coef)
    params = [init_params(networks, env, s) for s in seeds]
    values = [p[2] for p in params]
    if args.critic_baseline:      # the critic starts from the RL run's value-network weights of the same seed
        state = jax.jit(jax.vmap(init))(stack([p[1] for p in params]), stack([p[0] for p in params]),
                                        jp.asarray(seeds), stack(values))
    else:
        state = jax.jit(jax.vmap(init))(stack([p[1] for p in params]), stack([p[0] for p in params]), jp.asarray(seeds))
    chunk_v = jax.jit(jax.vmap(lambda st: chunk(st, args.eval_every)), donate_argnums=0)
    evaluate_v = jax.jit(jax.vmap(evaluate))

    if args.bench:
        t0 = time.time()
        state, m = chunk_v(state)
        jax.block_until_ready(m)
        t_compile = time.time() - t0
        t0 = time.time()
        for _ in range(args.bench):
            state, m = chunk_v(state)
        jax.block_until_ready(m)
        dt = (time.time() - t0) / (args.bench * args.eval_every)
        stats = jax.devices()[0].memory_stats() or {}
        print(f"BENCH networks={len(seeds)} batch={args.batch} first_chunk_s={t_compile:.1f} s_per_update={dt:.4f} "
              f"env_steps_per_s={len(seeds) * args.batch * T / dt:.3g} updates_planned={updates} "
              f"hours_planned={updates * dt / 3600:.2f} peak_gpu_GB={stats.get('peak_bytes_in_use', 0) / 1e9:.2f} "
              f"reward={np.asarray(m['reward']).round(5).tolist()} ended={np.asarray(m['ended']).round(3).tolist()}",
              flush=True)
        return

    regime_name = pg_regime_name(args.fixed_std, args.linear_baseline, args.critic_baseline, args.activity_cost,
                                 args.regime_suffix)
    run_dirs = []
    for s, (_, _, _, config, _) in zip(seeds, built):
        run_name = f"{BODY}__gru{args.hidden}__{regime_name}__s{s}{args.tag}"
        run_dir = CKPT_ROOT / BODY / env._config.task / run_name
        if (run_dir / "params_final.pkl").exists():
            raise SystemExit(f"{run_dir} has a finished run; not overwriting")
        run_dir.mkdir(parents=True, exist_ok=True)
        config.update(
            run_id=run_name, start_time=datetime.now().isoformat(), jax_devices=[str(d) for d in jax.devices()],
            trainer={"kind": "policy_gradient", **vars(args), "seed": s, "seeds_trained_together": seeds,
                     "episode_steps": T, "updates": updates, "env_steps": updates * args.batch * T,
                     "loss": "-mean(logpi * standardized(G - " + (
                         "cross-fitted linear regression of G on baseline_features(state_t)" if args.linear_baseline
                         else "stop_gradient(V(s_t)), learned critic" if args.critic_baseline
                         else "leave-one-out batch mean of G at t") + ")) - ent_w * entropy "
                             "+ activity_cost*mean(h^2) + activity_derivative_cost*mean(dh^2)" + (
                             " + 0.5*vf_coef*mean((G - V)^2)" if args.critic_baseline else "")},
            study={"project": "rnn-sysid", "experiment": "exp_50" if args.critic_baseline else
                   "exp_43" if args.linear_baseline else "exp_41", "rung": 2,
                   "task": env._config.task,
                   "fixed_std": args.fixed_std, "init": "project"},
            provenance={"mta": mta_train._git_provenance(), "rnn_sysid": "not a git repository",
                        "packages": mta_train._package_versions(), "slurm": mta_train._slurm_provenance(),
                        "argv": sys.argv})
        (run_dir / "config.json").write_text(json.dumps(config, indent=2, default=str))
        run_dirs.append(run_dir)
    print(f"run_dirs={[str(d) for d in run_dirs]}\nargs={vars(args)} updates={updates}\ndevices={jax.devices()}",
          flush=True)

    def save(name):
        host = jax.device_get((state["normalizer"], state["policy"], state.get("value")))
        for i, run_dir in enumerate(run_dirs):
            with open(run_dir / name, "wb") as f:     # with the critic: its trained value parameters
                pickle.dump((index(host[0], i), index(host[1], i),
                             values[i] if host[2] is None else index(host[2], i)), f)

    save("params_init.pkl")
    fields, rows, t0 = None, None, time.time()
    for it in range(args.eval_every, updates + 1, args.eval_every):
        state, m = chunk_v(state)
        ev = evaluate_v(state)
        m, ev = jax.device_get((m, ev))
        elapsed = time.time() - t0
        rows = []
        for i, run_dir in enumerate(run_dirs):
            row = {"update": it, "time": elapsed, "env_steps": it * args.batch * T,
                   **{k: float(v[i]) for k, v in m.items()}, **{k: float(v[i]) for k, v in ev.items()}}
            if fields is None:
                fields = list(row)
            if it == args.eval_every:
                with open(run_dir / "metrics.csv", "w", newline="") as f:
                    csv.DictWriter(f, fields).writeheader()
            with open(run_dir / "metrics.csv", "a", newline="") as f:
                csv.DictWriter(f, fields).writerow(row)
            rows.append(row)
        print(f"update={it} time={elapsed:.0f}s " + " | ".join(
            f"s{s}: R={r['reward']:.4f} ended={r['ended']:.2f} test_R={r['test_reward']:.2f} "
            f"succ={r['test_success']:.2f} d={100 * r['test_final_dist']:.2f}cm g={r['grad_norm_max']:.3g}"
            for s, r in zip(seeds, rows)), flush=True)
        if it % args.ckpt_every == 0 or it == int(0.8 * updates):     # the 80 % one for the plateau check
            save(f"params_step_{it}.pkl")
    save("params_final.pkl")
    stats = jax.devices()[0].memory_stats() or {}
    for run_dir, row in zip(run_dirs, rows):
        (run_dir / "summary.json").write_text(json.dumps(
            {"training_time_s": time.time() - t0, "networks_trained_together": len(seeds),
             "peak_gpu_bytes": stats.get("peak_bytes_in_use"), "final": row,
             "end_time": datetime.now().isoformat()}, indent=2))
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
