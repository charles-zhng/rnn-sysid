"""Reference numbers of the EXISTING task (train_center_out) from the supervised trainer and the RL trainer's
config, written before the Codol task was added (2026-11-23), so `tests/test_mn_codol.py` can check that
both trainers behave as before when the new task option is not given.

    python scripts/codol_center_out_reference.py OUT.npz       (CPU: JAX_PLATFORMS=cpu)
"""
import json
import sys

import jax
import jax.numpy as jp
import numpy as np

from rnn_sysid import train_supervised as ts


def supervised_numbers():
    env, test_env, networks, _, _ = ts.build(64, 3, 0.01, 0.1, 1.0)
    normalizer, policy, _ = ts.init_params(networks, env, 3)
    keys = jax.random.split(jax.random.PRNGKey(5), 2)
    out = {}
    for name, noise in (("det", 0.0), ("noise", 0.2)):
        ep = ts.make_episode(env, networks, 300, remat=True, command_noise=noise)
        o = jax.jit(jax.vmap(lambda k: ep(normalizer, policy, k)))(keys)
        out[f"{name}_reward"], out[f"{name}_u"], out[f"{name}_h"] = o["reward"], o["u"], o["h"][:, -1]
        out[f"{name}_nan"] = o["nan"]
    init, update, _, _, _ = ts.make_trainer(
        env, test_env, networks, T=300, batch=2, lr=1e-3, lr_final=1e-5, updates=10, clip=1.0,
        activity_cost=0.01, activity_derivative_cost=0.1, unroll=5, trial_clip=10.0)
    state = jax.jit(init)(policy, normalizer, 3)
    upd = jax.jit(update)
    losses, gnorms = [], []
    for _ in range(2):
        state, m = upd(state)
        losses.append(m["loss"])
        gnorms.append(m["grad_norm"])
    out["update_loss"], out["update_grad_norm"] = jp.stack(losses), jp.stack(gnorms)
    out["policy_after"] = jp.concatenate([jp.ravel(x) for x in jax.tree_util.tree_leaves(state["policy"])])
    return {k: np.asarray(v) for k, v in out.items()}


def rl_config():
    """The TrainConfig that train_variants.main hands to MTA's trainer for `--regime base --seed 0`."""
    import dataclasses
    from motor_task_alignment import train as mta_train
    from rnn_sysid import train_variants as tv
    seen = {}
    orig = mta_train.main, sys.argv, mta_train.env_module.ReachingEnv, mta_train.training_wrapper
    mta_train.main = lambda cfg: seen.setdefault("cfg", cfg)
    sys.argv = ["train_variants", "--regime", "base", "--seed", "0", "--total-steps", "30000000", "--tag", "_ref"]
    try:
        tv.main()
        env = mta_train.env_module.ReachingEnv(body_model=tv.BODY, task="train_center_out", config_overrides={})
    finally:   # train_variants.main swaps MTA's env class and training wrapper; put them back
        mta_train.main, sys.argv, mta_train.env_module.ReachingEnv, mta_train.training_wrapper = orig
    cfg = dataclasses.asdict(seen["cfg"])
    cfg["output_root"] = str(cfg["output_root"])
    return cfg, type(env).__name__, dict(env.observation_size)


if __name__ == "__main__":
    nums = supervised_numbers()
    cfg, env_cls, obs_size = rl_config()
    nums["rl_config_json"] = np.array(json.dumps(cfg, sort_keys=True))
    nums["rl_env_class"] = np.array(env_cls)
    nums["rl_obs_size"] = np.array(json.dumps(obs_size, sort_keys=True))
    np.savez(sys.argv[1], **nums)
    print("saved", sys.argv[1], {k: v.shape for k, v in nums.items()})
