"""Reference numbers of the Codol task with the DEFAULT (project) initialization, written before the
`--codol-init` option was added (2026-11-24), so `tests/test_mn_codol.py` can check that the default stays
bit-for-bit the same: starting weights, two supervised updates, and the RL trainer's config.

    python scripts/codol_default_reference.py OUT.npz       (CPU: JAX_PLATFORMS=cpu)
"""
import dataclasses
import json
import sys

import jax
import jax.numpy as jp
import numpy as np

from rnn_sysid import mn_codol, train_supervised as ts


def flat(tree):
    return jp.concatenate([jp.ravel(x) for x in jax.tree_util.tree_leaves(tree)])


def supervised_numbers():
    env, test_env, networks, _, _ = ts.build(64, 1, 0.01, 0.1, 1.0, task="codol")
    normalizer, policy, value = ts.init_params(networks, env, 1)
    init, update, _, _, _ = ts.make_trainer(
        env, test_env, networks, T=100, batch=2, lr=1e-3, lr_final=1e-5, updates=10, clip=1.0,
        activity_cost=0.01, activity_derivative_cost=0.1, unroll=5, trial_clip=10.0,
        action_noise=mn_codol.NOISE_STD_PAPER)
    state = jax.jit(init)(policy, normalizer, 1)
    upd = jax.jit(update)
    losses = []
    for _ in range(2):
        state, m = upd(state)
        losses.append(m["loss"])
    out = dict(policy_init=flat(policy), value_init=flat(value), update_loss=jp.stack(losses),
               policy_after=flat(state["policy"]))
    return {k: np.asarray(v) for k, v in out.items()}


def rl_config(extra=()):
    """The TrainConfig train_variants.main hands to MTA's trainer for the Codol task (seed 0)."""
    from motor_task_alignment import train as mta_train
    from rnn_sysid import train_variants as tv
    seen = {}
    orig = mta_train.main, sys.argv, mta_train.env_module.ReachingEnv, mta_train.training_wrapper
    mta_train.main = lambda cfg: seen.setdefault("cfg", cfg)
    sys.argv = ["train_variants", "--task", "codol", "--regime", "base", "--seed", "0", "--entropy-final", "0",
                "--ppo", "entropy_final=0.001", "--tag", "_ref", *extra]
    try:
        tv.main()
    finally:
        mta_train.main, sys.argv, mta_train.env_module.ReachingEnv, mta_train.training_wrapper = orig
    cfg = dataclasses.asdict(seen["cfg"])
    cfg["output_root"] = str(cfg["output_root"])
    return cfg


if __name__ == "__main__":
    nums = supervised_numbers()
    nums["rl_config_json"] = np.array(json.dumps(rl_config(), sort_keys=True))
    np.savez(sys.argv[1], **nums)
    print("saved", sys.argv[1], {k: v.shape for k, v in nums.items()})
