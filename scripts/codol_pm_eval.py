"""Task 2 on the point mass (exp_39): `scripts/codol_pilot_eval.py` and `scripts/codol_plateau_ckpt.py` in one, for
the point-mass runs (4 commands; hand = the mass). Same 256 test reaches (keys split from PRNGKey(0)), deterministic
policy, same measures and training-curve plateau; plus the checkpoint plateau (80 % checkpoint against final on the
fixed test reaches). Writes <run_dir>/codol_eval.json.

    python scripts/codol_pm_eval.py RUN_DIR [RUN_DIR ...]
"""
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from codol_pilot_eval import GH_W, GH_X, N_TEST, T, measures, training   # noqa: E402

from rnn_sysid import mn_env                                                # noqa: E402

jax.config.update("jax_default_matmul_precision", "highest")


def rollout(env, nets, norm, policy):
    dist = nets.parametric_action_distribution
    n, na = int(nets.rnn_hidden_size), int(env.action_size)

    def trial(key):
        def step(carry, _):
            s, h = carry
            logits, h = nets.policy_network.apply(norm, policy, {"state": s.obs["state"]}, h)
            u = dist.mode(logits)
            s2 = env.step(s, u)
            loc, scale = logits[:na], dist.create_dist(logits).scale
            x = loc[:, None] + scale[:, None] * jp.asarray(GH_X)[None]
            m1 = jax.nn.sigmoid(x) @ jp.asarray(GH_W)
            var_u = jax.nn.sigmoid(x) ** 2 @ jp.asarray(GH_W) - m1 ** 2
            return (s2, h), dict(reward=s2.reward, done=s2.done, dist=s2.metrics["objective_distance"],
                                 speed=jp.linalg.norm(s2.data.qvel), u=u, std=scale, var_u=var_u)
        return jax.lax.scan(step, (env.reset(key), jp.zeros(n)), None, length=T)[1]

    out = jax.jit(jax.vmap(trial))(jax.random.split(jax.random.PRNGKey(0), N_TEST))
    return {k: np.asarray(v) for k, v in out.items()}


def ckpt80(d):
    if (d / "params_milestone_80.pkl").exists():
        return "params_milestone_80.pkl"
    return "params_step_%d.pkl" % int(0.8 * json.loads((d / "config.json").read_text())["trainer"]["updates"])


if __name__ == "__main__":
    for d in map(Path, sys.argv[1:]):
        if not (d / "params_final.pkl").exists():
            print("SKIP", d.name, "no params_final.pkl", flush=True)
            continue
        (norm, pol, _), nets, env, cfg = mn_env.load_checkpoint(d)
        assert env.action_size == 4, "point-mass runs only"
        res = measures(rollout(env, nets, norm, pol))
        (n0, p0, _), _, _, _ = mn_env.load_checkpoint(d, params_file="params_init.pkl")
        res["init_episode_reward"] = measures(rollout(env, nets, n0, p0))["episode_reward"]
        res.update(training(d))
        f80 = ckpt80(d)
        if (d / f80).exists():
            (n8, p8, _), _, _, _ = mn_env.load_checkpoint(d, params_file=f80)
            r80 = measures(rollout(env, nets, n8, p8))["episode_reward"]
            res.update(ckpt80_file=f80, ckpt80_episode_reward=r80,
                       plateau_ckpt_pct=100 * (res["episode_reward"] - r80) / abs(r80))
        res["run"] = d.name
        (d / "codol_eval.json").write_text(json.dumps(res, indent=2))
        print(json.dumps(res), flush=True)
