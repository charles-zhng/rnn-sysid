"""Task 2 measurements on the point mass (exp_39): `scripts/codol_measure.py` run on the point-mass networks.

Everything (trials, rollouts, features, saved recordings, file layout) is codol_measure's own code; this script only
replaces what is arm-specific:
  body          mn_pointmass.CodolPointMassEnv (the hand is the mass; x = (position, velocity))
  centre-out    centre = the middle of the 2 x 2 m space (0, 0) (arm: the joint-limit midpoints); 8 targets at
                CO_DIST = 0.10 m x (median random reach, point mass / arm) (arm: 0.10 m, 24 % of its 41.2 cm median)
  pushes, noise force x (force radius of the point mass at the centre / the arm's at its centre posture):
                PUSH_N = 10 N x ratio, NOISE_SD = 2 N x ratio (arm: 10 N and 2 N, force radius 71.4 N), so a push is
                the same fraction of what the muscles can resist
  co-contraction antagonist pairs = opposite muscles: (upper right, lower left), (upper left, lower right)
  B probe sizes position 0.02 m, velocity 0.2 m/s (arm: 0.02 rad, 0.2 rad/s); target 1 cm as on the arm
  weights       output = the 4 command columns of the mean layer (arm: 6)
Outputs: results/motornet/codol_pm/<run>.{npz,json}.

    python scripts/codol_pm_measure.py --cells codolpm-sl,codolpm --seeds 0-15
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import codol_measure as cm          # noqa: E402
import exp36_features as f36         # noqa: E402

ARM_FORCE_RADIUS_N = 71.4            # mn_env.force_radius_N(CODOL_ARM, Q_CENTER), logs/codol_measure_63422577.out
ARM_MEDIAN_REACH_M = 0.4116          # reach_dist_cm_median of the arm's 256 test reaches (results/motornet/codol)
NA = 4

cm.CKPT = ROOT / "checkpoints/motornet/2link_muscle_mn/codol_reach_pm"
cm.OUT = ROOT / "results/motornet/codol_pm"
cm.PAIRS = ((0, 3), (1, 2))
cm.X_SCALE = np.array([0.02, 0.02, 0.2, 0.2])
CENTER = (0.0, 0.0)


def weight_groups(policy):
    """exp36_features.weight_groups with the 4 command columns of the mean layer."""
    flat = f36.flat_params(policy)
    g = {"input": [], "recurrent": [], "output": []}
    for name in sorted(flat):
        parts = name.split("/")
        if parts[-1] != "kernel":
            continue
        if "mean_layer" in parts:
            g["output"].append(flat[name][:, :NA])
        elif parts[-2].startswith("i"):
            g["input"].append(flat[name])
        elif parts[-2].startswith("h"):
            g["recurrent"].append(flat[name])
        else:
            raise ValueError(name)
    return g, flat


f36.weight_groups = weight_groups


class Runner:
    """codol_measure.Runner for the point mass."""

    def __init__(self, env, nets):
        import jax
        import jax.numpy as jp
        from rnn_sysid import mn_pointmass as pm
        self.env, self.nets = env, nets
        n = int(nets.rnn_hidden_size)
        dist = nets.parametric_action_distribution

        def trial(params, st0, force):
            norm, pol = params

            def step(carry, f):
                s, h = carry
                s = s.replace(data=s.data.replace(hand_force=f))
                logits, h2 = nets.policy_network.apply(norm, pol, {"state": s.obs["state"]}, h)
                u = dist.mode(logits)
                s2 = env.step(s, u)
                return (s2, h2), dict(h=h2, obs=s.obs["state"], u=u, hand=s2.data.qpos, hand_vel=s2.data.qvel,
                                      x=jp.concatenate([s2.data.qpos, s2.data.qvel]), reward=s2.reward,
                                      done=s2.done, dist=s2.metrics["objective_distance"])
            return jax.lax.scan(step, (st0, jp.zeros(n)), force)[1]

        self.run = jax.jit(jax.vmap(trial, in_axes=(None, 0, 0)))

        def make_co(target):
            st = env.reset(jax.random.PRNGKey(0))
            s = pm.rest_state(env.arm, jp.asarray(CENTER))
            data = st.data.replace(qpos=s.q, qvel=s.qd, act=s.act)
            info = {**st.info, "start_xy": env.hand_xy(data), "target_xy": target}
            return st.replace(data=data, info=info, obs=env._obs(data, info))

        self.make_co = jax.jit(jax.vmap(make_co))
        self.reset = jax.jit(jax.vmap(env.reset))

        def F_phys(params, h, x, tgt, start, k):
            norm, pol = params
            st = env.reset(jax.random.PRNGKey(0))
            data = st.data.replace(qpos=x[:2], qvel=x[2:])
            info = {**st.info, "start_xy": start, "target_xy": tgt, "step_count": k}
            obs = env._obs(data, info)["state"]
            return nets.policy_network.apply(norm, pol, {"state": obs}, h)[1]

        self.jac = jax.jit(jax.vmap(jax.jacfwd(F_phys, argnums=(1, 2, 3)), in_axes=(None, 0, 0, 0, 0, 0)))


cm.Runner = Runner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True)
    ap.add_argument("--seeds", default="0-15")
    ap.add_argument("--tag", default="", help="run-name suffix (e.g. _pilot)")
    ap.add_argument("--out", default=str(cm.OUT))
    a = ap.parse_args()
    cm.OUT = Path(a.out)
    if a.tag:
        cm.run_name = lambda cell, seed: f"2link_muscle_mn__gru64__{cell}__s{seed}{a.tag}"
    import jax
    from rnn_sysid import mn_pointmass as pm
    env = pm.CodolPointMassEnv()
    st = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(0), cm.N_RAND))
    reach = float(np.median(np.linalg.norm(np.asarray(st.info["target_xy"] - st.info["start_xy"]), axis=-1)))
    fr = pm.force_radius_N(env.arm, CENTER)
    cm.CO_DIST = 0.10 * reach / ARM_MEDIAN_REACH_M
    cm.PUSH_N = 10.0 * fr / ARM_FORCE_RADIUS_N
    cm.NOISE_SD = 2.0 * fr / ARM_FORCE_RADIUS_N
    out_dir = Path(cm.OUT)
    out_dir.mkdir(parents=True, exist_ok=True)
    cells, seeds = a.cells.split(","), cm.parse_seeds(a.seeds)
    print(json.dumps(dict(stage="codol_pm_measure", cells=cells, seeds=seeds, out=str(out_dir), T=cm.T,
                          T_SAVE=cm.T_SAVE, N_RAND=cm.N_RAND, center=CENTER, median_reach_m=reach,
                          force_radius_N=fr, CO_DIST_m=cm.CO_DIST, PUSH_N=cm.PUSH_N, PUSH_STEPS=cm.PUSH_STEPS,
                          PUSH_ON=cm.PUSH_ON, RESP=cm.RESP, K_NOISE=cm.K_NOISE, NOISE_SD_N=cm.NOISE_SD,
                          NOISE_SEEDS=cm.NOISE_SEEDS, W_HOLD=cm.W_HOLD, X_SCALE=cm.X_SCALE.tolist(),
                          PAIRS=cm.PAIRS, jax=jax.__version__, devices=[str(d) for d in jax.devices()],
                          python=platform.python_version(), host=platform.node(),
                          matmul_precision=str(jax.config.jax_default_matmul_precision),
                          JAX_DEFAULT_MATMUL_PRECISION=os.environ.get("JAX_DEFAULT_MATMUL_PRECISION"),
                          slurm_job=os.environ.get("SLURM_JOB_ID"))), flush=True)
    forces, base, _ = cm.build_trials()
    runners, t_all = {}, time.time()
    for cell in cells:
        for seed in seeds:
            if not (cm.CKPT / cm.run_name(cell, seed) / "params_final.pkl").exists():
                print(f"SKIP {cm.run_name(cell, seed)}: no params_final.pkl", flush=True)
                continue
            r = cm.network(cell, seed, runners, forces, base, out_dir)
            print(f"{r['run']}: {r['time_s']:.1f} s | repeat max|diff| {r['repeat_max_abs']:.1e} | reward "
                  f"{r['episode_reward']:.4f} vs eval {r['eval_episode_reward']:.4f} (diff {r['eval_reward_diff']:.1e})"
                  f" | ended {r['ended']:.3f} co {r['co_ended']:.2f} (co end step max {r['co_end_step_max']}, co "
                  f"t_enter {r['co_t_enter_ms']:.0f} ms) | t_enter {r['t_enter_ms']:.0f} ms | push start "
                  f"{r['push_start_disp_cm']:.2f} cm / du {r['push_start_du']:.3f}, hold {r['push_hold_disp_cm']:.2f}"
                  f" cm / du {r['push_hold_du']:.3f} (inside {r['push_hold_inside_at_onset']:.2f}) | noise rms "
                  f"{r['noise_hand_rms_cm']:.3f} cm, du {r['noise_du_rms']:.4f} | PR {r['pr_move']:.2f}", flush=True)
            (out_dir / f"{r['run']}.json").write_text(json.dumps(r, indent=1))
    print(f"done in {time.time() - t_all:.0f} s", flush=True)


if __name__ == "__main__":
    main()
