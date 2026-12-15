"""Action-noise std of RL (sigmoid_normal) policies at the end of training, by task phase (exp_36).

8 canonical test reaches (deterministic policy, nominal body, `test_center_out`: target at step 50, go cue at
step 100). std = scale of the action distribution (pre-sigmoid space) at each step and muscle. Phases (steps):
  pre-target hold 0-49, delay hold 50-99 (target shown, before the go cue), pre-go = 0-99,
  movement 100-149 (first 0.5 s after the go cue), final hold 200-299 (1-2 s after the go cue).
Median and quartiles over reaches x steps x muscles x networks, also per network; and mean hand speed per window.
Usage: python scripts/exp36_rl_std_phase.py <run_dir> [<run_dir> ...]
"""
import sys

import jax
import jax.numpy as jp
import numpy as np

from rnn_sysid import mn_arm, mn_env

jax.config.update("jax_default_matmul_precision", "highest")
PHASES = {"pre_target": (0, 50), "delay": (50, 100), "pre_go": (0, 100), "movement": (100, 150), "final_hold": (200, 300)}


def stds(run_dir):
    (norm, policy, _), nets, env, _ = mn_env.load_checkpoint(run_dir)
    dist = nets.parametric_action_distribution
    n = int(nets.rnn_hidden_size)
    D = float(env._task.center_out_distance)

    def trial(angle):
        st = env.reset(jax.random.PRNGKey(0))
        tgt = st.info["start_xy"] + D * jp.array([jp.cos(angle), jp.sin(angle), 0.0])
        st = st.replace(info={**st.info, "final_target_xy": tgt})

        def step(carry, _):
            s, h = carry
            logits, h = nets.policy_network.apply(norm, policy, {"state": s.obs["state"]}, h)
            s = env.step(s, dist.mode(logits))
            _, v = mn_arm.hand(env.arm, s.data.qpos, s.data.qvel)
            return (s, h), (dist.create_dist(logits).scale, jp.linalg.norm(v))
        return jax.lax.scan(step, (st, jp.zeros(n)), None, length=300)[1]

    s, v = jax.jit(jax.vmap(trial))(jp.deg2rad(jp.arange(8) * 45.0))
    return np.asarray(s), np.asarray(v)          # [8, 300, 6], [8, 300]


q = lambda x: f"{np.median(x):.3f} [{np.percentile(x, 25):.3f}, {np.percentile(x, 75):.3f}]"
allstd = {p: [] for p in PHASES}
for run in sys.argv[1:]:
    s, v = stds(run)
    print(run.rstrip("/").split("/")[-1] + ": " + "; ".join(
        f"{p} {q(s[:, a:b])} (hand {100 * v[:, a:b].mean():.1f} cm/s)" for p, (a, b) in PHASES.items()), flush=True)
    for p, (a, b) in PHASES.items():
        allstd[p].append(s[:, a:b].ravel())
print("ALL networks, median [quartiles]: " + "; ".join(f"{p} {q(np.concatenate(x))}" for p, x in allstd.items()))
for p, x in allstd.items():
    x = np.concatenate(x)
    print(f"  {p}: 10th/90th pct {np.percentile(x, 10):.3f} / {np.percentile(x, 90):.3f}, mean {x.mean():.3f}")
