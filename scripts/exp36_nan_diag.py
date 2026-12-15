"""Why do supervised updates get non-finite gradients late in training? For a trained supervised network: 64
training trials; per trial, whether the loss gradient is finite and whether the hand-to-objective distance is
exactly 0 at some step (the gradient of a Euclidean norm at 0 is NaN). Usage: python scripts/exp36_nan_diag.py <run_dir>"""
import sys

import jax
import jax.numpy as jp
import numpy as np

from rnn_sysid import mn_env, train_supervised as ts

jax.config.update("jax_default_matmul_precision", "highest")
(norm, policy, _), nets, _, cfg = mn_env.load_checkpoint(sys.argv[1])
env = mn_env.MotorNetReachingEnv("train_center_out", config_overrides=dict(cfg["env_overrides"]))
ep = ts.make_episode(env, nets, 300, remat=True, unroll=5)


def per_trial(k):
    def loss(p):
        out = ep(norm, p, k)
        return -jp.mean(out["reward"]), out
    (l, out), g = jax.value_and_grad(loss, has_aux=True)(policy)
    gn = jp.sqrt(sum(jp.sum(x ** 2) for x in jax.tree_util.tree_leaves(g)))
    return gn, jp.min(out["dist"]), jp.sum(out["dist"] == 0), jp.argmin(out["dist"])


keys = jax.random.split(jax.random.PRNGKey(123), 64)
gn, dmin, nzero, at = (np.asarray(x) for x in jax.jit(jax.vmap(per_trial))(keys))
bad = ~np.isfinite(gn)
print(f"{sys.argv[1].split('/')[-1]}: non-finite grads {bad.sum()}/64; trials with dist==0 at some step {np.sum(nzero > 0)}; "
      f"non-finite & dist==0: {np.sum(bad & (nzero > 0))}; min dist of non-finite trials {dmin[bad][:8]} at steps {at[bad][:8]}; "
      f"min dist of finite trials (smallest 5) {np.sort(dmin[~bad])[:5]}")
