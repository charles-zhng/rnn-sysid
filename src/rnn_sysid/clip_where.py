"""exp_49: which samples does PPO's ratio clipping act on? Replay of instrumented PPO updates from a checkpoint.

A sample is one (env, time step) of a minibatch. In brax's clipped objective -min(r A, clip(r, 1-eps, 1+eps) A) a
sample gives zero policy gradient ("clipped") when r > 1 + eps with A > 0, or r < 1 - eps with A < 0, where
r = pi_current(a|s) / pi_behaviour(a|s) (joint 6-d action) and A is the advantage after brax's per-minibatch
normalisation (the A the loss uses).

Route (replay from a checkpoint; nothing in brax, MTA or the training code is edited):
  * the checkpoint (normaliser, policy, value) of a run; env, networks (with the run's fixed pre-sigmoid SD),
    loss settings, optimiser (clip_by_global_norm -> Adam with an injected linearly falling learning rate) and
    entropy schedule rebuilt from the run's config.json exactly as `train_variants.py` + MTA + brax build them;
  * the Adam state, the env states and the RNG are not saved. Fresh envs start from reset and `n_warm` ordinary
    PPO updates run first (they fill Adam's moments and spread the envs over trial phases), then `n_meas`
    instrumented updates. Learning rate and entropy weight follow the training progress of the checkpoint;
  * one update = brax's `training_step` for one device: one 64-step unroll of all envs, observation-normaliser
    update, 4 epochs x 16 minibatches (permutation of the sequences per epoch), each minibatch one Adam step on the
    gradient of brax's own `compute_rnn_ppo_loss` (unchanged);
  * the per-sample ratio and advantage come from `per_sample`, a copy of the loss's forward pass, evaluated with the
    same parameters as the loss; it recomputes the policy loss, which is returned beside brax's `policy_loss` metric
    so that every minibatch checks the copy.

Trial phase of a sample (from the env state the action was computed from; `mn_codol`: go cue at step 20, the
episode ends after 80 steps in a row inside the 1 cm target):
  0 hold_start   step_count < GO_STEP (go cue not yet shown);
  1 reach        go cue shown and the hand has not yet been inside the target radius since the go cue;
  2 hold_target  go cue shown and the hand has been inside the target radius at least once (the reach ends at
                 the first step whose observation has the hand inside the target; later steps count as hold even
                 if the hand drifts out again).
"""

from __future__ import annotations

import functools
import json
import pickle
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np

GO_STEP = 20
PHASES = ("hold_start", "reach", "hold_target")

# Binned variables (edges; last bin open). noise: |z| of the 6-d action-noise draw in units of the SD (chi with 6
# dof, mean 2.35); err_*: m; abs_adv: normalised |A|; time: step in the trial; logratio: log r.
BINS = {
    "noise": np.array([0.0, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75, 4.5, np.inf]),
    "err_target": np.array([0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, np.inf]),
    "err_objective": np.array([0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, np.inf]),
    "abs_adv": np.array([0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, np.inf]),
    "time": np.append(np.arange(0, 501, 10), np.inf).astype(float),
    "logratio": np.append(np.append(-np.inf, np.linspace(-0.5, 0.5, 41)), np.inf),
}
# Accumulated per (phase, advantage sign, bin): number of samples, clipped samples, sum |A|, sum |A| of clipped
# samples, samples with |r - 1| > eps (either side, whatever A).
STATS = ("n", "clipped", "sum_abs_adv", "sum_abs_adv_clipped", "ratio_out")
RAW_FIELDS = ("phase", "step", "ratio", "adv", "noise", "err_target", "err_objective", "clipped")
RAW_PER_MINIBATCH = 64


# ---------------------------------------------------------------- definitions (tested on synthetic inputs)

def clipped_mask(ratio, adv, eps):
    """True where the clipped PPO objective gives this sample zero policy gradient."""
    return ((adv > 0) & (ratio > 1.0 + eps)) | ((adv < 0) & (ratio < 1.0 - eps))


def phase_index(step_count, entered, go_step: int = GO_STEP):
    """0 hold_start / 1 reach / 2 hold_target (module doc). Works on numpy and jax arrays."""
    xp = jp if isinstance(step_count, jax.Array) else np
    return xp.where(step_count < go_step, 0, xp.where(entered, 2, 1))


def bin_index(x, edges):
    """Index of the bin [edges[i], edges[i+1]) holding x, clipped into 0 .. len(edges) - 2."""
    xp = jp if isinstance(x, jax.Array) else np
    return xp.clip(xp.searchsorted(xp.asarray(edges[1:-1]), x, side="right"), 0, len(edges) - 2)


def accumulate(phase, sign_pos, binned, clipped, abs_adv, out, nbins):
    """[len(STATS), 3, 2, nbins] sums over samples (flat arrays)."""
    idx = (phase * 2 + sign_pos.astype(jp.int32)) * nbins + binned
    w = jp.stack([jp.ones_like(abs_adv), clipped.astype(jp.float32), abs_adv, abs_adv * clipped,
                  out.astype(jp.float32)])
    s = jax.vmap(lambda v: jax.ops.segment_sum(v, idx, num_segments=3 * 2 * nbins))(w)
    return s.reshape(len(STATS), 3, 2, nbins)


# ---------------------------------------------------------------- env wrapper recording the end of the reach

class PhaseFlagEnv:
    """`mn_codol.CodolReachEnv` with info["entered"]: the hand has been inside the target radius at some step since
    the go cue (mn_codol's `held` > 0). Only `info` changes; observations, rewards and dones are the env's own."""

    def __init__(self, env):
        self.env = env

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, rng):
        s = self.env.reset(rng)
        return s.replace(info={**s.info, "entered": jp.array(False)})

    def step(self, state, action):
        new = self.env.step(state, action)
        entered = state.info["entered"] | (new.info["held"] > 0)
        return new.replace(info={**new.info, "entered": entered})


# ---------------------------------------------------------------- building a run's training pieces

def load_config(run_dir):
    return json.loads((Path(run_dir) / "config.json").read_text())


def build(cfg):
    """env (wrapped as in training), networks, optimiser, partial loss without clip eps, entropy schedule."""
    import optax
    from brax.training.agents.recurrent_ppo import losses as L
    from motor_task_alignment import rollout as mta_rollout
    from motor_task_alignment import train as mta_train
    from rnn_sysid import mn_codol, rl_noise

    ppo = cfg["ppo_kwargs"]
    assert cfg["task"] == mn_codol.TASK and ppo["rnn_type"] == "gru" and not ppo.get("noise_std_sched")
    assert ppo["lr_schedule"] == "LINEAR" and ppo["entropy_schedule"] == "linear"
    assert ppo["critic_obs"] == "privileged_state" and not ppo.get("critic_layer_sizes")
    assert ppo.get("feature_gamma", 1.0) == 1.0
    base = mn_codol.CodolReachEnv()
    env = mta_train.training_wrapper(PhaseFlagEnv(base), episode_length=int(base._config.episode_length),
                                     action_repeat=1)
    nets = mta_rollout.create_networks(cfg, base)
    fs = cfg["study"].get("fixed_std")
    if fs is not None:
        nets = rl_noise.fixed_std_networks(nets, fs)
    optimizer = optax.chain(optax.clip_by_global_norm(ppo["max_grad_norm"]),
                            optax.inject_hyperparams(optax.adam)(learning_rate=ppo["learning_rate"]))
    entropy_cost = mta_train._build_entropy_cost(ppo)
    loss_kw = dict(rnn_ppo_network=nets, entropy_cost=entropy_cost, discounting=ppo["gamma"],
                   reward_scaling=ppo["reward_scale"], gae_lambda=ppo["gae_lambda"], normalize_advantage=True,
                   vf_coefficient=0.5, clipping_epsilon_value=None, activity_cost=ppo["activity_cost"],
                   activity_derivative_cost=ppo["activity_derivative_cost"], feature_gamma=1.0, weight_decay=0.0)
    return dict(env=env, nets=nets, optimizer=optimizer, loss=functools.partial(L.compute_rnn_ppo_loss, **loss_kw),
                ppo=ppo)


# ---------------------------------------------------------------- per-sample forward pass (copy of brax's loss)

def per_sample(params, normalizer_params, data, nets, discounting, gae_lambda, reward_scaling):
    """(rho, normalised advantage), both [T, B], computed as in `compute_rnn_ppo_loss` (data [B, T])."""
    from brax.training.agents.ppo import losses as ppo_losses

    policy_network, value_network = nets.policy_network, nets.value_network
    pe = data.extras["policy_extras"]
    h0 = pe["initial_policy_hidden"]
    h0 = h0[:, 0] if h0.ndim > 2 else h0
    sw = lambda x: jp.swapaxes(x, 0, 1)
    obs = jax.tree_util.tree_map(sw, data.observation)
    next_obs = jax.tree_util.tree_map(sw, data.next_observation)
    discount, reward = sw(data.discount), sw(data.reward)
    raw_action, logp_b = sw(pe["raw_action"]), sw(pe["log_prob"])
    truncation = sw(data.extras["state_extras"]["truncation"])
    done = discount < 0.5
    prng = pe.get("policy_rng")
    if prng is not None:
        prng = sw(prng)
        prng = prng[:, 0] if prng.ndim == 3 else (prng[0] if prng.ndim == 2 else prng)

    def step(h, inp):
        if prng is None:
            o, d = inp
            out, hn = policy_network.apply(normalizer_params, params.policy, o, h)
        else:
            o, d, r = inp
            out, hn = policy_network.apply(normalizer_params, params.policy, o, h, rng=r)
        return jp.where(d[..., None], 0.0, hn), out

    xs = (obs, done) if prng is None else (obs, done, prng)
    _, logits = jax.lax.scan(step, h0, xs)
    baseline, _ = value_network.apply(normalizer_params, params.value, obs, None)
    bootstrap, _ = value_network.apply(normalizer_params, params.value,
                                       jax.tree_util.tree_map(lambda x: x[-1], next_obs), None)
    termination = (1 - discount) * (1 - truncation)
    _, adv = ppo_losses.compute_gae(truncation=truncation, termination=termination, rewards=reward * reward_scaling,
                                    values=baseline, bootstrap_value=bootstrap, lambda_=gae_lambda,
                                    discount=discounting)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    logp_t = nets.parametric_action_distribution.log_prob(logits, raw_action)
    return jp.exp(logp_t - logp_b), adv


def minibatch_record(rho, adv, data, eps, sd, key):
    """Binned sums and a random subsample of raw samples for one minibatch ([T, B] arrays; data [B, T])."""
    sw = lambda x: jp.swapaxes(x, 0, 1)
    se = data.extras["state_extras"]
    pe = data.extras["policy_extras"]
    step = sw(se["x_step"])
    phase = phase_index(step, sw(se["x_entered"]))
    st = sw(data.observation["state"])          # [go, hand x, y, start x, y, target x, y, ...] (raw, m)
    priv = sw(data.observation["privileged_state"])
    err_t = jp.linalg.norm(st[..., 5:7] - st[..., 1:3], axis=-1)
    err_o = jp.linalg.norm(priv[..., 19:21], axis=-1)                 # objective (start / target) - hand
    loc = sw(pe["distribution_params"])[..., :6]
    noise = jp.linalg.norm((sw(pe["raw_action"]) - loc) / sd, axis=-1)
    clipped = clipped_mask(rho, adv, eps)
    out = jp.abs(rho - 1.0) > eps
    vals = {"noise": noise, "err_target": err_t, "err_objective": err_o, "abs_adv": jp.abs(adv),
            "time": step.astype(jp.float32), "logratio": jp.log(rho)}
    f = lambda x: x.reshape(-1)
    binned = {k: accumulate(f(phase), f(adv > 0), bin_index(f(v), BINS[k]), f(clipped), f(jp.abs(adv)), f(out),
                            len(BINS[k]) - 1) for k, v in vals.items()}
    pick = jax.random.choice(key, rho.size, (RAW_PER_MINIBATCH,), replace=False)
    raw = jp.stack([f(x)[pick].astype(jp.float32) for x in
                    (phase, step, rho, adv, noise, err_t, err_o, clipped)], -1)
    return binned, raw


# ---------------------------------------------------------------- one PPO update (brax training_step, 1 device)

def make_update(b):
    """jit-compiled update(ts, env_state, hidden, key, progress, eps) -> (ts, env_state, hidden, record)."""
    import optax
    from brax.training import types
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import optimizer as ppo_optimizer
    from brax.training.agents.recurrent_ppo import networks as rnn_net
    from brax.training.agents.recurrent_ppo import train as rnn_train

    env, nets, optimizer, ppo = b["env"], b["nets"], b["optimizer"], b["ppo"]
    T, n_mb, n_ep = ppo["num_steps"], ppo["num_minibatches"], ppo["update_epochs"]
    assert ppo["batch_size"] * n_mb == ppo["num_envs"]      # one unroll window per update, as in the recipe
    make_policy = rnn_net.make_inference_fn(nets, compute_value=False)
    sd = jp.float32(nets.parametric_action_distribution.fixed_std)
    lr0, lr1 = ppo["learning_rate"], ppo["lr_final"]

    def unroll(state, policy, hidden, key):
        def f(carry, _):
            st, h, k = carry
            k, k_next = jax.random.split(k)
            actions, extras, h_new = policy(st.obs, h, k)
            nst = env.step(st, actions)
            tr = types.Transition(
                observation=st.obs, action=actions, reward=nst.reward, discount=1 - nst.done,
                next_observation=nst.obs,
                extras={"policy_extras": extras,
                        "state_extras": {"truncation": nst.info["truncation"], "x_step": st.info["step_count"],
                                         "x_entered": st.info["entered"]}})
            h_new = rnn_train._reset_hidden_on_done(h_new, nst.done, nets)
            return (nst, h_new, k_next), tr
        (state, hidden, _), data = jax.lax.scan(f, (state, hidden, key), (), length=T)
        return state, data, hidden

    def update(ts, env_state, hidden, key, progress, eps):
        opt_state, params, norm = ts
        key_sgd, key_unroll, _ = jax.random.split(key, 3)
        policy = make_policy((norm, params.policy, params.value))
        h_start = hidden
        env_state, data, hidden = unroll(env_state, policy, hidden, key_unroll)
        data = jax.tree_util.tree_map(lambda x: jp.swapaxes(x, 0, 1), data)          # [B, T]
        pe = dict(data.extras["policy_extras"])
        pe.pop("policy_hidden", None)
        pe.pop("value_hidden", None)
        pe["initial_policy_hidden"] = h_start
        pe["initial_value_hidden"] = None
        data = data._replace(extras={"policy_extras": pe, "state_extras": data.extras["state_extras"]})
        norm = running_statistics.update(norm, data.observation)
        loss_fn = functools.partial(b["loss"], clipping_epsilon=eps)

        def minibatch_step(carry, mb):
            opt_state, params, key = carry
            key, key_loss, key_raw = jax.random.split(key, 3)
            (_, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, norm, mb, key_loss, progress)
            rho, adv = per_sample(params, norm, mb, nets, ppo["gamma"], ppo["gae_lambda"], ppo["reward_scale"])
            pl = -jp.mean(jp.minimum(rho * adv, jp.clip(rho, 1 - eps, 1 + eps) * adv))
            binned, raw = minibatch_record(rho, adv, mb, eps, sd, key_raw)
            opt_state, lr = ppo_optimizer.linear_learning_rate(opt_state, progress, lr0, lr1)
            upd, opt_state = optimizer.update(grads, opt_state)
            params = optax.apply_updates(params, upd)
            logr = jp.log(rho)
            scal = jp.stack([metrics["policy_loss"], pl, metrics["kl_mean"], jp.mean(rho - 1 - logr),
                             jp.mean((jp.abs(rho - 1) > eps).astype(jp.float32)),
                             jp.mean(clipped_mask(rho, adv, eps).astype(jp.float32)), lr,
                             metrics["entropy_cost"], metrics["total_loss"]])
            return (opt_state, params, key), (binned, raw, scal)

        def sgd_step(carry, _):
            opt_state, params, key = carry
            key, key_perm, key_grad = jax.random.split(key, 3)
            shuf = jax.tree_util.tree_map(
                lambda x: jp.reshape(jax.random.permutation(key_perm, x), (n_mb, -1) + x.shape[1:]), data)
            (opt_state, params, _), rec = jax.lax.scan(minibatch_step, (opt_state, params, key_grad), shuf)
            binned, raw, scal = rec
            return (opt_state, params, key), (jax.tree_util.tree_map(lambda x: x.sum(0), binned), raw, scal)

        (opt_state, params, _), (binned, raw, scal) = jax.lax.scan(
            sgd_step, (opt_state, params, key_sgd), (), length=n_ep)
        # binned: {var: [epoch, stat, phase, sign, bin]}; raw: [epoch, minibatch, k, field]; scal: [epoch, mb, 9]
        return (opt_state, params, norm), env_state, hidden, (binned, raw, scal)

    return jax.jit(update)


SCALARS = ("policy_loss_brax", "policy_loss_copy", "kl_mean", "approx_kl", "ratio_out_eps", "clip_frac_signed",
           "learning_rate", "entropy_cost", "total_loss")


def replay(run_dir, params_file, n_warm, n_meas, seed, update=None, b=None):
    """Warm-up + instrumented updates from one checkpoint. Returns dict of numpy arrays (instrumented updates)."""
    from brax.training.agents.recurrent_ppo import losses as L

    run_dir = Path(run_dir)
    cfg = load_config(run_dir)
    if b is None:
        b = build(cfg)
    if update is None:
        update = make_update(b)
    ppo = b["ppo"]
    with open(run_dir / params_file, "rb") as fh:
        norm, pol, val = pickle.load(fh)
    params = L.RNNPPONetworkParams(policy=pol, value=val)
    step0 = 0 if params_file == "params_init.pkl" else int(params_file.split("_")[-1].split(".")[0])
    total = ppo["total_timesteps"]
    per_update = ppo["batch_size"] * ppo["num_steps"] * ppo["num_minibatches"]
    eps = jp.float32(ppo["clip_eps"])
    key = jax.random.PRNGKey(seed)
    key, k_env = jax.random.split(key)
    env_state = jax.jit(b["env"].reset)(jax.random.split(k_env, ppo["num_envs"]))
    hidden = b["nets"].policy_network.init_hidden(ppo["num_envs"])
    ts = (b["optimizer"].init(params), params, norm)
    out = {"binned": [], "raw": [], "scal": [], "warm_scal": []}
    for i in range(n_warm + n_meas):
        progress = jp.float32(min(np.float32(step0 + i * per_update) / np.float32(total), 1.0))
        key, k = jax.random.split(key)
        ts, env_state, hidden, (binned, raw, scal) = update(ts, env_state, hidden, k, progress, eps)
        if i < n_warm:
            out["warm_scal"].append(np.asarray(scal))
        else:
            out["binned"].append({k_: np.asarray(v) for k_, v in binned.items()})
            out["raw"].append(np.asarray(raw))
            out["scal"].append(np.asarray(scal))
    res = {f"binned_{k}": np.stack([d[k] for d in out["binned"]]) for k in BINS}
    res["raw"] = np.stack(out["raw"])
    res["scal"] = np.stack(out["scal"])
    res["warm_scal"] = np.stack(out["warm_scal"]) if out["warm_scal"] else np.zeros((0,))
    res["step0"] = np.int64(step0)
    res["progress0"] = np.float64(step0 / total)
    res["clip_eps"] = np.float64(ppo["clip_eps"])
    return res
