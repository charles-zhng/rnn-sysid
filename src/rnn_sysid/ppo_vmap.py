"""Recurrent PPO for many independent seeds in one compiled program (exp_58).

The task 2 (`codol`) recipe of `rnn_sysid.train_variants` -> MTA `train.main` -> brax `recurrent_ppo.train`, with a
leading seed axis: `VmapPPO` holds S fully independent runs (params, Adam state, observation normaliser, env states,
hidden states and keys per seed) and advances all of them with one `jax.jit(jax.vmap(training_epoch))` call per eval.
The pieces are brax's and MTA's own: the network factory, `compute_rnn_ppo_loss`, `generate_unroll_rnn`,
`running_statistics`, the optimizer chain and LR schedules, MTA's `training_wrapper` (full_reset) and its schedule,
entropy-schedule and bookkeeping helpers. Only brax `train()`'s training step, epoch scan and outer loop are
re-written here, line for line, with the pmap collectives dropped (one device: pmean/psum over an axis of size 1 are
identities) and every key derived from the seed exactly as brax does, so seed s starts from brax's seed-s
initialisation, env states and key sequence.

Also logged (cheap, gradient-free; `rnn_sysid.ppo_diag`): approx_kl, clip_frac and ratio_out_<e> per batch.

Each seed writes the files MTA writes, in the same layout (checkpoints/motornet/2link_muscle_mn/codol_reach/<run>/):
config.json (+ "rl_trainer": {"name": "ppo_vmap", "seeds_trained_together": [...]}; a top-level "trainer" key
would mark a supervised run for scripts such as exp47_cocontraction_ckpt.py), metrics.csv, metrics_history.pkl, checkpoints.json,
params_init.pkl, params_step_<N>.pkl, params_milestone_{80,90,100}.pkl, params_final.pkl, summary.json,
training_curves.png.

Usage (same flags as train_variants --task codol, one run per seed in --seeds):
  python -m rnn_sysid.ppo_vmap --seeds 100-107 --total-steps 6000000000 --entropy-final 0 \
      --ppo entropy_final=0.001 --codol-init project [--delay 3] [--sensory-noise L --sensory-noise-sd FILE]
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import os
import pickle
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

# One trainer per GPU: preallocate the pool. With on-demand growth the BFC allocator fragments and S >= 24 seeds fail to
# get one large XLA temp buffer on a 40 GB A100 although they need only ~0.5 GiB per seed (exp_58).
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "true")

import jax
import jax.numpy as jnp
import numpy as np
import optax

from brax.training import acting, types
from brax.training.acme import running_statistics, specs
from brax.training.agents.ppo import optimizer as ppo_optimizer
from brax.training.agents.recurrent_ppo import losses as rnn_ppo_losses
from brax.training.agents.recurrent_ppo import networks as rnn_ppo_networks
from brax.training.agents.recurrent_ppo import train as brax_rppo
from brax import envs
# bound at import: train_variants.main replaces motor_task_alignment.train.training_wrapper with its own wrapper
from motor_task_alignment.train import training_wrapper as mta_training_wrapper

TRAINER = "ppo_vmap"


def _stack(trees):
    return jax.tree.map(lambda *x: jnp.stack(x), *trees)


def _seed_slice(tree, i):
    return jax.tree.map(lambda x: x[i], tree)


class VmapPPO:
    """brax `recurrent_ppo.train` for a batch of seeds. The constructor takes the keyword arguments MTA passes to
    brax (`brax_train_kwargs`); options MTA never sets (pixels, bootstrap_on_timeout, value clipping, resets per eval,
    domain randomisation, weight decay) are not supported."""

    def __init__(self, *, environment, num_timesteps, wrap_env_fn, episode_length, action_repeat=1, num_envs,
                 batch_size, num_minibatches, unroll_length, num_updates_per_batch, learning_rate, entropy_cost,
                 noise_std_schedule=None, discounting, gae_lambda, clipping_epsilon, max_grad_norm,
                 activity_cost, activity_derivative_cost, feature_gamma=1.0, reward_scaling,
                 normalize_observations, normalize_advantage=True, learning_rate_schedule=None,
                 learning_rate_final=None, desired_kl=0.01, network_factory, num_evals, num_eval_envs,
                 deterministic_eval, vf_loss_coefficient=0.5, normalize_observations_std_eps=0.0,
                 normalize_observations_mode="welford", learning_rate_schedule_min_lr=1e-5,
                 learning_rate_schedule_max_lr=1e-2, policy_change_metrics=True):
        assert batch_size * num_minibatches % num_envs == 0
        self.num_timesteps = num_timesteps
        self.num_envs, self.num_eval_envs = num_envs, num_eval_envs
        self.env_step_per_training_step = batch_size * unroll_length * num_minibatches * action_repeat
        self.num_evals = num_evals
        self.num_evals_after_init = max(num_evals - 1, 1)
        self.num_training_steps_per_epoch = int(np.ceil(
            num_timesteps / (self.num_evals_after_init * self.env_step_per_training_step)))
        self.normalize_observations_std_eps = normalize_observations_std_eps
        self.normalize_observations_mode = normalize_observations_mode

        # brax wraps the training env first, then the eval env (train.py:598, :1050); train_variants relies on it
        wrap = functools.partial(wrap_env_fn, episode_length=episode_length, action_repeat=action_repeat,
                                 randomization_fn=None)
        self.env = env = wrap(environment)
        eval_env = envs.training.EvalWrapper(wrap(environment))
        self.action_size = env.action_size

        self._obs_struct = jax.eval_shape(env.reset, jax.ShapeDtypeStruct((1, 2), jnp.uint32)).obs
        obs_shape = jax.tree_util.tree_map(lambda x: x.shape[1:], self._obs_struct)
        normalize = running_statistics.normalize if normalize_observations else (lambda x, y: x)
        self.network = net = network_factory(obs_shape, env.action_size, preprocess_observations_fn=normalize)
        if net.feature_gamma != feature_gamma:
            raise ValueError(f"feature_gamma {feature_gamma} != network's {net.feature_gamma}")
        self.make_policy = make_policy = rnn_ppo_networks.make_inference_fn(net, compute_value=False)

        # Optimizer: brax train.py:651-675
        base_optimizer = optax.adam(learning_rate=learning_rate)
        lr_schedule = ppo_optimizer.LRSchedule(learning_rate_schedule or ppo_optimizer.LRSchedule.NONE)
        lr_is_adaptive_kl = lr_schedule == ppo_optimizer.LRSchedule.ADAPTIVE_KL
        lr_is_linear = lr_schedule == ppo_optimizer.LRSchedule.LINEAR
        if lr_is_linear and learning_rate_final is None:
            raise ValueError("learning_rate_final is required by the LINEAR schedule")
        if lr_is_adaptive_kl or lr_is_linear:
            base_optimizer = optax.inject_hyperparams(optax.adam)(learning_rate=learning_rate)
        transforms = []
        if noise_std_schedule is not None:
            transforms.append(optax.masked(optax.set_to_zero(), brax_rppo._std_leaf_mask))
        if max_grad_norm is not None:
            transforms.append(optax.clip_by_global_norm(max_grad_norm))
        self.optimizer = optimizer = optax.chain(*transforms, base_optimizer) if transforms else base_optimizer

        loss = rnn_ppo_losses.compute_rnn_ppo_loss
        if policy_change_metrics:      # adds approx_kl / clip_frac / ratio_out_*; loss value and gradients unchanged
            from rnn_sysid import ppo_diag
            loss = ppo_diag.wrap_loss(loss)
        loss_fn = functools.partial(
            loss, rnn_ppo_network=net, entropy_cost=entropy_cost, discounting=discounting,
            reward_scaling=reward_scaling, gae_lambda=gae_lambda, clipping_epsilon=clipping_epsilon,
            normalize_advantage=normalize_advantage, vf_coefficient=vf_loss_coefficient,
            clipping_epsilon_value=None, activity_cost=activity_cost,
            activity_derivative_cost=activity_derivative_cost, feature_gamma=feature_gamma, weight_decay=0.0)
        loss_and_grad = jax.value_and_grad(loss_fn, has_aux=True)

        # ---- brax train.py:707-944, per seed (no pmap axis) ----
        def minibatch_step(carry, data, normalizer_params, progress):
            optimizer_state, params, key = carry
            key, key_loss = jax.random.split(key)
            (_, metrics), grads = loss_and_grad(params, normalizer_params, data, key_loss, progress)
            if lr_is_adaptive_kl:
                optimizer_state, lr = ppo_optimizer.adaptive_kl_learning_rate(
                    optimizer_state, metrics["kl_mean"], desired_kl,
                    min_learning_rate=learning_rate_schedule_min_lr,
                    max_learning_rate=learning_rate_schedule_max_lr)
            elif lr_is_linear:
                optimizer_state, lr = ppo_optimizer.linear_learning_rate(
                    optimizer_state, progress, learning_rate, learning_rate_final)
            else:
                lr = jnp.array(learning_rate)
            metrics["learning_rate"] = lr
            updates, optimizer_state = optimizer.update(grads, optimizer_state)
            params = optax.apply_updates(params, updates)
            if noise_std_schedule is not None:
                params = params.replace(
                    policy=brax_rppo._force_std_leaf(params.policy, noise_std_schedule(progress)))
            return (optimizer_state, params, key), metrics

        def sgd_step(carry, unused_t, data, normalizer_params, progress):
            optimizer_state, params, key = carry
            key, key_perm, key_grad = jax.random.split(key, 3)

            def convert_data(x):
                x = jax.random.permutation(key_perm, x)
                return jnp.reshape(x, (num_minibatches, -1) + x.shape[1:])

            shuffled = jax.tree_util.tree_map(convert_data, data)
            (optimizer_state, params, _), metrics = jax.lax.scan(
                functools.partial(minibatch_step, normalizer_params=normalizer_params, progress=progress),
                (optimizer_state, params, key_grad), shuffled, length=num_minibatches)
            return (optimizer_state, params, key), metrics

        def training_step(carry, unused_t):
            training_state, state, policy_hidden, key = carry
            key_sgd, key_generate_unroll, new_key = jax.random.split(key, 3)
            policy = make_policy((training_state.normalizer_params, training_state.params.policy,
                                  training_state.params.value))

            def f(carry, unused_t):
                current_state, current_hidden, current_key = carry
                current_key, next_key = jax.random.split(current_key)
                next_state, data, new_hidden = brax_rppo.generate_unroll_rnn(
                    env, current_state, policy, current_hidden, current_key, unroll_length,
                    extra_fields=("truncation", "episode_metrics", "episode_done"),
                    store_initial_hidden=False, rnn_ppo_network=net)
                return (next_state, new_hidden, next_key), (data, current_hidden)

            (state, policy_hidden, _), (data, initial_policy_hidden) = jax.lax.scan(
                f, (state, policy_hidden, key_generate_unroll), (),
                length=batch_size * num_minibatches // num_envs)
            data = jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 1, 2), data)
            data = jax.tree_util.tree_map(lambda x: jnp.reshape(x, (-1,) + x.shape[2:]), data)
            initial_policy_hidden = jax.tree_util.tree_map(lambda x: jnp.reshape(x, (-1,) + x.shape[2:]),
                                                           initial_policy_hidden)
            policy_extras = dict(data.extras["policy_extras"])
            policy_extras.pop("policy_hidden", None)
            policy_extras.pop("value_hidden", None)
            policy_extras["initial_policy_hidden"] = initial_policy_hidden
            policy_extras.setdefault("initial_value_hidden", None)
            data = data._replace(extras={"policy_extras": policy_extras,
                                         "state_extras": data.extras["state_extras"]})

            normalizer_params = training_state.normalizer_params
            if not lr_is_adaptive_kl:
                normalizer_params = running_statistics.update(
                    normalizer_params, brax_rppo._remove_pixels(data.observation))
            env_steps_f32 = (jnp.asarray(training_state.env_steps.hi, jnp.float32) * jnp.float32(2.0 ** 32)
                             + jnp.asarray(training_state.env_steps.lo, jnp.float32))
            progress = jnp.minimum(env_steps_f32 / jnp.float32(max(num_timesteps, 1)), jnp.float32(1.0))
            (optimizer_state, params, _), metrics = jax.lax.scan(
                functools.partial(sgd_step, data=data, normalizer_params=normalizer_params, progress=progress),
                (training_state.optimizer_state, training_state.params, key_sgd), (),
                length=num_updates_per_batch)
            if lr_is_adaptive_kl:
                normalizer_params = running_statistics.update(
                    normalizer_params, brax_rppo._remove_pixels(data.observation))
            new_training_state = brax_rppo.TrainingState(
                optimizer_state=optimizer_state, params=params, normalizer_params=normalizer_params,
                env_steps=training_state.env_steps + self.env_step_per_training_step)
            return (new_training_state, state, policy_hidden, new_key), metrics

        def training_epoch(training_state, state, policy_hidden, key):
            (training_state, state, policy_hidden, _), loss_metrics = jax.lax.scan(
                training_step, (training_state, state, policy_hidden, key), (),
                length=self.num_training_steps_per_epoch)
            return training_state, state, policy_hidden, jax.tree_util.tree_map(jnp.mean, loss_metrics)

        self.training_step = training_step       # per seed, for tests
        self.training_epoch = jax.jit(jax.vmap(training_epoch), donate_argnums=(0, 1, 2))

        # ---- evaluation: brax RecurrentEvaluator, per seed ----
        eval_policy_fn = functools.partial(make_policy, deterministic=deterministic_eval)

        def generate_eval_unroll(policy_params, key):
            first = eval_env.reset(jax.random.split(key, num_eval_envs))
            hidden = net.policy_network.init_hidden(num_eval_envs)
            final_state, _, _ = brax_rppo.generate_unroll_rnn(
                eval_env, first, eval_policy_fn(policy_params), hidden, key,
                unroll_length=episode_length // action_repeat, store_initial_hidden=False, rnn_ppo_network=net)
            return final_state.info["eval_metrics"]

        self._eval_unroll = jax.jit(jax.vmap(generate_eval_unroll))
        self._eval_steps_per_unroll = episode_length * num_eval_envs
        self._split2 = jax.jit(jax.vmap(lambda k: jax.random.split(k)))
        self._epoch_key = jax.jit(jax.vmap(lambda k: jax.random.split(k, 1)[0]))   # brax: split(epoch_key, 1 device)
        self._env_reset = jax.jit(env.reset)

    # ---------------------------------------------------------------- state
    def init_seed(self, seed: int):
        """One seed's (training_state, env_state, policy_hidden, local_key, eval_key), built as brax train.py:588-1048."""
        key = jax.random.PRNGKey(seed)
        global_key, local_key = jax.random.split(key)
        local_key = jax.random.fold_in(local_key, 0)            # process_id 0
        local_key, key_env, eval_key = jax.random.split(local_key, 3)
        key_policy, key_value = jax.random.split(global_key)
        env_state = self._env_reset(jax.random.split(key_env, self.num_envs))
        init_params = rnn_ppo_losses.RNNPPONetworkParams(policy=self.network.policy_network.init(key_policy),
                                                         value=self.network.value_network.init(key_value))
        obs_spec = jax.tree_util.tree_map(lambda x: specs.Array(x.shape[-1:], jnp.dtype("float32")), self._obs_struct)
        training_state = brax_rppo.TrainingState(
            optimizer_state=self.optimizer.init(init_params), params=init_params,
            normalizer_params=running_statistics.init_state(
                brax_rppo._remove_pixels(obs_spec), std_eps=self.normalize_observations_std_eps,
                mode=self.normalize_observations_mode),
            env_steps=types.UInt64(hi=0, lo=0))
        hidden = self.network.policy_network.init_hidden(self.num_envs)
        return training_state, env_state, hidden, local_key, eval_key

    def init(self, seeds):
        """Stacked state of all seeds: dict(ts, env, hidden, local_key, eval_key)."""
        parts = [self.init_seed(int(s)) for s in seeds]
        ts, env_state, hidden, local_key, eval_key = (_stack([p[i] for p in parts]) for i in range(5))
        ts, env_state, hidden = brax_rppo._strip_weak_type((ts, env_state, hidden))
        return dict(ts=ts, env=env_state, hidden=hidden, local_key=local_key, eval_key=eval_key)

    @staticmethod
    def inference_params(state):
        ts = state["ts"]
        return ts.normalizer_params, ts.params.policy, ts.params.value

    @staticmethod
    def env_steps(state) -> int:
        return int(_seed_slice(state["ts"].env_steps, 0))

    # ---------------------------------------------------------------- steps
    def epoch(self, state):
        """One training epoch for every seed (brax train.py:1104-1111). Returns (state, per-seed metrics dict of
        [S] arrays, training seconds)."""
        t = time.time()
        epoch_key, local_key = jnp.moveaxis(self._split2(state["local_key"]), 1, 0)
        ts, env_state, hidden = brax_rppo._strip_weak_type((state["ts"], state["env"], state["hidden"]))
        ts, env_state, hidden, metrics = self.training_epoch(ts, env_state, hidden, self._epoch_key(epoch_key))
        ts, env_state, hidden, metrics = brax_rppo._strip_weak_type((ts, env_state, hidden, metrics))
        metrics = jax.device_get(metrics)
        return dict(state, ts=ts, env=env_state, hidden=hidden, local_key=local_key), metrics, time.time() - t

    def evaluate(self, state):
        """Deterministic eval on num_eval_envs envs per seed (brax Evaluator.run_evaluation). Returns (state with the
        advanced eval keys, list of per-seed metric dicts without training metrics, seconds)."""
        keys = self._split2(state["eval_key"])
        eval_key, unroll_key = keys[:, 0], keys[:, 1]
        t = time.time()
        em = jax.device_get(self._eval_unroll(self.inference_params(state), unroll_key))
        dt = time.time() - t
        out = []
        for i in range(len(eval_key)):
            lengths = np.maximum(em.episode_steps[i], 1.0).astype(float)
            m = {}
            for fn in (np.mean, np.std):
                suffix = "_std" if fn == np.std else ""
                for name, value in em.episode_metrics.items():
                    m[f"eval/episode_{name}{suffix}"] = acting._agg_fn(
                        value[i], fn, True, name.endswith("per_step"), lengths)
            m["eval/avg_episode_length"] = np.mean(em.episode_steps[i])
            m["eval/std_episode_length"] = np.std(em.episode_steps[i])
            m["eval/epoch_eval_time"] = dt
            m["eval/sps"] = self._eval_steps_per_unroll * len(eval_key) / dt
            out.append(m)
        return dict(state, eval_key=eval_key), out, dt


# -------------------------------------------------------------------- configuration (train_variants --task codol)


def brax_train_kwargs(ppo_kwargs: dict, env, network_factory, wrap_env_fn, entropy_cost, noise_std_schedule) -> dict:
    """The keyword arguments MTA `train.main` passes to brax `recurrent_ppo.train` (train.py:669-704), minus the
    callbacks and the seed."""
    return dict(
        environment=env, num_timesteps=ppo_kwargs["total_timesteps"], wrap_env_fn=wrap_env_fn,
        episode_length=int(env._config.episode_length), action_repeat=int(env._config.action_repeat),
        num_envs=ppo_kwargs["num_envs"], batch_size=ppo_kwargs["batch_size"],
        num_minibatches=ppo_kwargs["num_minibatches"], unroll_length=ppo_kwargs["num_steps"],
        num_updates_per_batch=ppo_kwargs["update_epochs"], learning_rate=ppo_kwargs["learning_rate"],
        entropy_cost=entropy_cost, noise_std_schedule=noise_std_schedule, discounting=ppo_kwargs["gamma"],
        gae_lambda=ppo_kwargs["gae_lambda"], clipping_epsilon=ppo_kwargs["clip_eps"],
        max_grad_norm=ppo_kwargs["max_grad_norm"], activity_cost=ppo_kwargs["activity_cost"],
        activity_derivative_cost=ppo_kwargs["activity_derivative_cost"],
        feature_gamma=ppo_kwargs.get("feature_gamma", 1.0), reward_scaling=ppo_kwargs["reward_scale"],
        normalize_observations=ppo_kwargs["normalize_observations"], normalize_advantage=True,
        learning_rate_schedule=ppo_kwargs["lr_schedule"], learning_rate_final=ppo_kwargs["lr_final"],
        desired_kl=ppo_kwargs["desired_kl"], network_factory=network_factory, num_evals=ppo_kwargs["num_evals"],
        num_eval_envs=ppo_kwargs["num_eval_envs"], deterministic_eval=ppo_kwargs["deterministic_eval"])


def network_factory_from(ppo_kwargs: dict, paper_init: bool):
    """MTA train.py:551-583 (+ train_variants' --codol-init paper bias patch)."""
    from motor_task_alignment.network import make_network_factory
    from rnn_sysid import mn_codol
    cell_type = {"vanilla": "simple", "gru": "gru", "lstm": "lstm", "simple": "simple", "mgu": "mgu",
                 "ln": "ln"}[ppo_kwargs["rnn_type"].lower()]
    out_dim = ppo_kwargs.get("policy_output_dim", 0)
    critic_layers = ppo_kwargs.get("critic_layer_sizes")
    factory = make_network_factory(
        policy_rnn_hidden_size=ppo_kwargs["hidden_dim"],
        policy_output_layer_sizes=(out_dim,) if out_dim > 0 else (),
        value_hidden_layer_sizes=(tuple(critic_layers) if critic_layers
                                  else (ppo_kwargs["critic_hidden_dim"],) * ppo_kwargs["critic_num_layers"]),
        cell_type=cell_type, policy_obs_key="state",
        value_obs_key=ppo_kwargs.get("critic_obs") or "privileged_state",
        distribution_type=ppo_kwargs["distribution_type"], noise_std_type=ppo_kwargs["noise_std_type"],
        init_noise_std=ppo_kwargs["init_noise_std"], state_dependent_std=ppo_kwargs["state_dependent_std"],
        orthogonal_gain=ppo_kwargs.get("orthogonal_gain"), output_bias_init=ppo_kwargs.get("output_bias_init"),
        recurrent_gain=ppo_kwargs.get("recurrent_gain"), feature_gamma=ppo_kwargs.get("feature_gamma", 1.0))
    if paper_init:
        return lambda *a, **k: mn_codol.paper_init_networks(factory(*a, **k))
    return factory


def parse_seeds(text: str) -> list[int]:
    """"100-107" or "0,3,5" or "0-3,8"."""
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    assert len(set(out)) == len(out), out
    return out


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", required=True, help="e.g. 100-107 or 0,2,5; one independent run per seed")
    ap.add_argument("--task", choices=["codol"], default="codol")
    ap.add_argument("--regime", choices=["base"], default="base")
    ap.add_argument("--codol-init", choices=["project", "paper"], default="project")
    ap.add_argument("--arm-scale", type=float, default=1.0)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--total-steps", type=int, default=1_500_000_000)
    ap.add_argument("--tag", default="")
    ap.add_argument("--delay", type=int, default=0, help="sensory delay in 10 ms control steps (exp_55)")
    ap.add_argument("--sensory-noise", type=float, default=0.0, help="exp_57 training-time sensory noise level")
    ap.add_argument("--sensory-noise-sd", default=None)
    ap.add_argument("--activity-cost", type=float, default=0.01)
    ap.add_argument("--recurrent-gain", type=float, default=1.0)
    ap.add_argument("--activity-derivative-cost", type=float, default=0.1)
    ap.add_argument("--entropy-final", type=float, default=None)
    ap.add_argument("--ppo", nargs="*", default=[], metavar="FIELD=VALUE", help="PPOOverrides fields")
    ap.add_argument("--regime-suffix", default="")
    ap.add_argument("--output-root", default=None, help="default: checkpoints/motornet (as train_variants)")
    ap.add_argument("--no-checkpoints", action="store_true",
                    help="benchmarking: skip the params_step_*.pkl files (init, milestones and final are kept)")
    return ap


def resolve(args):
    """(ppo_kwargs, env, wrap_env_fn, regime_name, study_meta dict) as train_variants + MTA resolve them for
    --task codol."""
    from motor_task_alignment import defaults, train as mta_train
    from rnn_sysid import mn_arm, mn_codol, mn_env, sensory_noise
    from rnn_sysid.train_variants import BODY, DisturbanceEnv, parse_ppo_overrides
    paper_init = args.codol_init == "paper"
    if paper_init and args.recurrent_gain != 1.0:
        raise SystemExit("--codol-init paper sets the recurrent gain itself")
    if args.sensory_noise and not args.sensory_noise_sd:
        raise SystemExit("--sensory-noise needs --sensory-noise-sd")

    ppo = dict(hidden_dim=args.hidden, rnn_type="gru", orthogonal_gain=2.0, recurrent_gain=args.recurrent_gain,
               activity_cost=args.activity_cost, activity_derivative_cost=args.activity_derivative_cost,
               num_evals=31, ent_coef=0.005, output_bias_init=0.0, lr_schedule="LINEAR", lr_final=1e-5,
               **({"entropy_schedule": "linear", "entropy_final": args.entropy_final}
                  if args.entropy_final is not None else {}))
    if paper_init:
        ppo.update(mn_codol.PAPER_INIT_PPO)
    ppo.update(parse_ppo_overrides(args.ppo, mta_train.PPOOverrides))
    cli_ppo = dataclasses.asdict(mta_train.PPOOverrides(**ppo))
    cli_ppo["total_timesteps"] = args.total_steps
    ppo_kwargs = defaults.resolve_ppo_kwargs(BODY, cli_ppo)

    arm = mn_codol.scaled_arm(args.arm_scale) if args.arm_scale != 1.0 else None
    env = mn_codol.CodolReachEnv(arm=arm, config_overrides=defaults.resolve_env_overrides(mn_codol.TASK, {}))
    n_wrapped = [0]

    def wrap_env_fn(env, episode_length, action_repeat=1, randomization_fn=None):
        # train_variants.main.wrapper for --task codol: first call = training env, second = eval env
        n_wrapped[0] += 1
        if args.delay:
            env = DisturbanceEnv(env, "base", mn_env.force_radius_N(mn_arm.Arm()), args.delay, None)
        if args.sensory_noise and n_wrapped[0] == 1:
            env = sensory_noise.wrap(env, args.sensory_noise, args.sensory_noise_sd)
        return mta_training_wrapper(env, episode_length, action_repeat, randomization_fn)

    regime_name = "codol" + (f"-m{args.arm_scale:g}" if args.arm_scale != 1.0 else "") + (
        "-pinit" if paper_init else "") + (f"-d{args.delay}" if args.delay else "") + (
        f"-sn{args.sensory_noise:g}" if args.sensory_noise else "") + (
        f"-ac{args.activity_cost:g}" if args.activity_cost != 0.01 else "") + (
        f"-rg{args.recurrent_gain:g}" if args.recurrent_gain != 1.0 else "") + (
        f"-adc{args.activity_derivative_cost:g}" if args.activity_derivative_cost != 0.1 else "") + args.regime_suffix
    meta = {"plant": "mn_arm", "regime": "base", "activity_cost": args.activity_cost,
            "force_radius_N": round(mn_env.force_radius_N(mn_arm.Arm()), 3), "task": mn_codol.TASK}
    if paper_init:
        meta["init"] = "paper"
    if args.arm_scale != 1.0:
        meta["arm_scale"] = args.arm_scale
    if args.delay:
        meta["sensory_delay_steps"] = args.delay
    if args.sensory_noise:
        meta["sn"] = args.sensory_noise
        meta["sn_sd"] = args.sensory_noise_sd
    return ppo_kwargs, env, wrap_env_fn, regime_name, meta


# -------------------------------------------------------------------- per-seed files (MTA train.main, sections 3, 5, 6)


class SeedRun:
    """One seed's run directory and the files MTA's train.main writes, in the same format."""

    def __init__(self, run_dir: Path, config_json: dict, schedule: dict, milestones=(0.8, 0.9, 1.0)):
        from motor_task_alignment import train as mta_train
        self.mta = mta_train
        self.dir = run_dir
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "metrics.csv").unlink(missing_ok=True)     # MTA appends; a restart would concatenate curves
        with (run_dir / "config.json").open("w") as f:
            json.dump(config_json, f, indent=2, default=str)
        self.num_evals = config_json["ppo_kwargs"]["num_evals"]
        self.requested = int(config_json["ppo_kwargs"]["total_timesteps"])
        self.effective_total = int(schedule["effective_total_env_steps"])
        self.milestones = list(milestones)
        self.pending = sorted(float(f) for f in milestones)
        self.records: list[dict] = []
        self.history: list[dict] = []
        self.fieldnames = ["step", "time"]

    def _write_records(self):
        tmp = self.dir / "checkpoints.json.tmp"
        with tmp.open("w") as f:
            json.dump({"effective_total_env_steps": self.effective_total,
                       "requested_total_timesteps": self.requested, "checkpoints": self.records}, f, indent=2)
        os.replace(tmp, self.dir / "checkpoints.json")

    def progress(self, step: int, metrics: dict, elapsed: float):
        row = {"step": int(step), "time": elapsed}
        for k, v in metrics.items():
            try:
                row[k] = float(v)
            except (TypeError, ValueError):
                row[k] = v
        self.history.append(row)
        if self.fieldnames == ["step", "time"]:
            self.fieldnames = ["step", "time"] + sorted(k for k in row if k not in ("step", "time"))
        self.mta._append_csv_row(self.dir / "metrics.csv", row, self.fieldnames)
        self.mta._save_pickle(self.dir / "metrics_history.pkl", self.history)   # MTA writes it only at the end
        if len(self.history) % max(self.num_evals // 5, 1) == 0:
            self.mta._plot_training_curves(self.history, self.dir / "training_curves.png")

    def params(self, step: int, params, save_step: bool = True):
        save = self.mta._save_pickle
        if step <= 0:
            if self.milestones:
                save(self.dir / "params_init.pkl", params)
                self.records.append({"kind": "init", "requested_fraction": 0.0, "env_step": 0,
                                     "file": "params_init.pkl"})
                self._write_records()
            return
        if save_step:
            save(self.dir / f"params_step_{step}.pkl", params)
        while self.pending and step >= self.pending[0] * self.effective_total - 0.5:
            frac = self.pending.pop(0)
            name = f"params_milestone_{int(round(frac * 100))}.pkl"
            save(self.dir / name, params)
            self.records.append({"kind": "milestone", "requested_fraction": frac, "env_step": int(step),
                                 "actual_fraction": float(step) / self.effective_total, "file": name})
            self._write_records()

    def finish(self, params, training_time: float, final_metrics: dict):
        save = self.mta._save_pickle
        save(self.dir / "params_final.pkl", params)
        if self.milestones:
            self.records.append({"kind": "final", "requested_fraction": 1.0, "env_step": self.effective_total,
                                 "file": "params_final.pkl", "unreached_milestones": self.pending})
            self._write_records()
        save(self.dir / "metrics_history.pkl", self.history)
        self.mta._plot_training_curves(self.history, self.dir / "training_curves.png")
        summary = {"training_time_s": training_time,
                   "final_metrics": {k: float(v) for k, v in final_metrics.items()
                                     if np.isscalar(v) or hasattr(v, "item")},
                   "end_time": datetime.now().isoformat()}
        with (self.dir / "summary.json").open("w") as f:
            json.dump(summary, f, indent=2, default=str)


def host_params(tree, i):
    """Seed i's slice of a host (numpy) pytree as jax arrays, the leaf type brax's pickled checkpoints hold."""
    return jax.tree.map(lambda x: jnp.asarray(x[i]), tree)


def main(argv=None):
    args = build_parser().parse_args(argv)
    from motor_task_alignment import models, train as mta_train
    from rnn_sysid import mn_codol
    from rnn_sysid.train_variants import BODY, CKPT_ROOT
    seeds = parse_seeds(args.seeds)
    ppo_kwargs, env, wrap_env_fn, regime_name, meta = resolve(args)
    output_root = Path(args.output_root) if args.output_root else CKPT_ROOT
    schedule = mta_train._summarize_schedule(ppo_kwargs, int(env._config.action_repeat))
    entropy_cost = mta_train._build_entropy_cost(ppo_kwargs)
    noise_std_schedule = mta_train._build_noise_std_schedule(ppo_kwargs)
    factory = network_factory_from(ppo_kwargs, args.codol_init == "paper")
    kw = brax_train_kwargs(ppo_kwargs, env, factory, wrap_env_fn, entropy_cost, noise_std_schedule)
    print(f"jax backend: {jax.default_backend()}  devices: {jax.devices()}")
    print(f"{TRAINER}: seeds {seeds} regime {regime_name} schedule {schedule}", flush=True)

    git_info = mta_train._git_provenance()
    now = datetime.now()
    provenance = {**git_info, "packages": mta_train._package_versions(), "slurm": mta_train._slurm_provenance(),
                  "argv": sys.argv if argv is None else ["ppo_vmap"] + list(argv),
                  "body_metadata": models.BODY_METADATA.get(BODY),
                  "xml_sha256": __import__("hashlib").sha256(Path(env.xml_path).read_bytes()).hexdigest()}
    runs = []
    for s in seeds:
        run_id = f"{BODY}__gru{args.hidden}__{regime_name}__s{s}{args.tag}"
        config_json = {"body_model": BODY, "task": mn_codol.TASK, "seed": s, "run_id": run_id,
                       "ppo_kwargs": {**ppo_kwargs, "seed": s}, "env_overrides": {}, "schedule": schedule,
                       "jax_devices": [str(d) for d in jax.devices()], "start_time": now.isoformat(),
                       "milestones": list(mta_train.STUDY_MILESTONES), "study": meta,
                       "rl_trainer": {"name": TRAINER, "seeds_trained_together": seeds}, "provenance": provenance}
        runs.append(SeedRun(output_root / BODY / mn_codol.TASK / run_id, config_json, schedule))
        print(f"run_dir: {runs[-1].dir}")

    trainer = VmapPPO(**kw)
    t0 = time.time()
    state = trainer.init(seeds)
    print(f"init {time.time() - t0:.1f}s; {trainer.num_training_steps_per_epoch} training steps per epoch", flush=True)

    start = time.time()
    walltime, eval_walltime = 0.0, 0.0

    def log_eval(step, train_metrics):
        nonlocal state, eval_walltime
        state, evals, dt = trainer.evaluate(state)
        eval_walltime += dt
        out = []
        for i, run in enumerate(runs):
            m = {"eval/walltime": eval_walltime, **{k: v[i] for k, v in train_metrics.items()}, **evals[i]}
            run.progress(step, m, time.time() - start)
            out.append(m)
        rew = [m["eval/episode_reward"] for m in out]
        print(f"step {step:>12,} | reward median {np.median(rew):8.3f} [{min(rew):.3f}, {max(rew):.3f}] | "
              f"eval {dt:.1f}s | elapsed {time.time() - start:7.1f}s", flush=True)
        return out

    def save_params(step):
        p = jax.device_get(trainer.inference_params(state))
        for i, run in enumerate(runs):
            run.params(step, host_params(p, i), save_step=not args.no_checkpoints)
        return p

    if trainer.num_evals > 1:
        metrics = log_eval(0, {})
    save_params(0)
    for it in range(trainer.num_evals_after_init):
        state, tm, dt = trainer.epoch(state)
        walltime += dt
        step = trainer.env_steps(state)
        sps = trainer.num_training_steps_per_epoch * trainer.env_step_per_training_step / dt
        train_metrics = {"training/sps": np.full(len(seeds), sps), "training/walltime": np.full(len(seeds), walltime),
                         **{f"training/{k}": v for k, v in tm.items()}}
        mem = (jax.local_devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 2 ** 30
        print(f"epoch {it + 1}/{trainer.num_evals_after_init}: {dt:.1f}s, {sps:,.0f} env steps/s per seed, "
              f"{sps * len(seeds):,.0f} total, peak device memory {mem:.1f} GiB", flush=True)
        t = time.time()
        p = save_params(step)
        metrics = log_eval(step, train_metrics)
        print(f"  host: checkpoints + eval {time.time() - t:.1f}s", flush=True)
    assert step >= trainer.num_timesteps, (step, trainer.num_timesteps)
    training_time = time.time() - start
    for i, run in enumerate(runs):
        run.finish(host_params(p, i), training_time, metrics[i])
    print(f"Training complete in {training_time:.1f}s ({len(seeds)} seeds)")


if __name__ == "__main__":
    main()
