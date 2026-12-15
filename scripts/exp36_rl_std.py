"""Action-noise std of an RL (sigmoid_normal) policy over training: for each params_step_*.pkl, the std
softplus(std head) + min_std of the action distribution (pre-sigmoid space) along 8 deterministic test reaches
(nominal body), mean / min / max over steps, muscles and reaches. Usage: python scripts/exp36_rl_std.py <run_dir>"""
import re
import sys
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np

from rnn_sysid import mn_env

jax.config.update("jax_default_matmul_precision", "highest")
run_dir = Path(sys.argv[1])
files = sorted(run_dir.glob("params_step_*.pkl"), key=lambda p: int(re.findall(r"\d+", p.name)[0])) + [run_dir / "params_final.pkl"]
(_, _, _), nets, env, _ = mn_env.load_checkpoint(run_dir)
dist = nets.parametric_action_distribution
n = int(nets.rnn_hidden_size)


@jax.jit
def stds(norm, policy):
    def trial(k):
        def step(carry, _):
            s, h = carry
            logits, h = nets.policy_network.apply(norm, policy, {"state": s.obs["state"]}, h)
            return (env.step(s, dist.mode(logits)), h), dist.create_dist(logits).scale
        return jax.lax.scan(step, (env.reset(k), jp.zeros(n)), None, length=300)[1]
    return jax.vmap(trial)(jax.random.split(jax.random.PRNGKey(0), 8))


for f in files:
    (norm, policy, _), _, _, _ = mn_env.load_checkpoint(run_dir, params_file=f.name)
    s = np.asarray(stds(norm, policy))
    print(f"{f.name}: std mean={s.mean():.4f} min={s.min():.4f} max={s.max():.4f} per-muscle={s.mean((0, 1)).round(4).tolist()}", flush=True)
