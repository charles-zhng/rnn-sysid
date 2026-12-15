"""exp_36 common test for RL and supervised networks, plus a push test. Deterministic policy, `test_center_out`,
nominal body, the 8 canonical directions (target at 0.5 s, go cue at 1.0 s, 3 s trials).

Per network:
  success            fraction of the 8 reaches with the hand inside the 2 cm target at the last step
  final_dist_cm      final hand-to-target distance per direction
  t_enter_ms         time from the go cue to the first step with the hand inside the target, per direction
  last05_dist_cm     distance averaged over the last 0.5 s
  episode_reward     test episode reward (sum over 300 steps), mean over the 8 reaches
  hold_u             mean muscle command over the last 0.5 s (final hold)
Coming to rest (orchestrator, 2026-11-23):
  last05_hand_speed_cm_s, last05_joint_speed   mean hand speed (cm/s) and joint speed |qd| (rad/s) over the last 0.5 s
  end8s_*                                      the same trial extended to 8 s: hand speed and joint speed averaged
                                               over the last 0.1 s, distance to the target at 8 s
  eq_*  (directions EQ_DIRS)                   closed-loop fixed point at the final hold (`armexp.solve_equilibrium`,
                                               started from the state at 8 s): residual, spectral radius of the
                                               one-step Jacobian, hand distance of the fixed point from the target
Push test (64 trials = 8 push directions x 8 reach directions, 5 N on the hand for 100 ms):
  pre-go pulse at 0.7-0.8 s (during the delay, after the target appears), window 0.7-1.0 s;
  final-hold pulse at 2.5-2.6 s, window 2.5-3.0 s. Peak hand displacement and peak |change in command| (largest
  over muscles) relative to the same trial without the pulse; mean (and max) over the 64 trials.

Usage: python scripts/exp36_common_test.py <run_dir> [<run_dir> ...]   (writes results/motornet/exp36_common_test/)
"""
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np

from rnn_sysid import mn_arm, mn_env

jax.config.update("jax_default_matmul_precision", "highest")
OUT = Path(__file__).resolve().parents[1] / "results/motornet/exp36_common_test"
T, GO = 300, 100                         # out[t] = state after step t+1; the go cue is on from step_count 100
PUSH_N, PUSH_STEPS = 5.0, 10
PUSHES = {"pre_go": (70, 100), "hold": (250, 300)}      # (pulse onset step, window end)
T_LONG, EQ_DIRS = 800, (0, 4)


def run_network(run_dir, params_file="params_final.pkl"):
    (norm, policy, _), nets, env, cfg = mn_env.load_checkpoint(run_dir, params_file=params_file)
    dist = nets.parametric_action_distribution
    n = int(nets.rnn_hidden_size)
    r = env._success_radius
    D = float(env._task.center_out_distance)

    def trial(angle, force):            # force: [T, 2] hand force applied during each step
        st = env.reset(jax.random.PRNGKey(0))
        start = st.info["start_xy"]
        tgt = start + D * jp.array([jp.cos(angle), jp.sin(angle), 0.0])
        st = st.replace(info={**st.info, "final_target_xy": tgt})

        def step(carry, f):
            s, h = carry
            logits, h = nets.policy_network.apply(norm, policy, {"state": s.obs["state"]}, h)
            u = dist.mode(logits)
            s = env.step(s.replace(data=s.data.replace(hand_force=f)), u)
            hand, hand_vel = mn_arm.hand(env.arm, s.data.qpos, s.data.qvel)
            return (s, h), dict(u=u, hand=hand, dist=s.metrics["objective_distance"], reward=s.reward,
                                hand_speed=jp.linalg.norm(hand_vel), joint_speed=jp.linalg.norm(s.data.qvel))

        (s, h), out = jax.lax.scan(step, (st, jp.zeros(n)), force)
        out["y_end"] = jp.concatenate([h, s.data.qpos, s.data.qvel, s.data.act])
        return out

    angles = jp.deg2rad(jp.arange(8) * 45.0)
    zero = jp.zeros((T, 2))
    base = jax.jit(jax.vmap(lambda a: trial(a, zero)))(angles)
    d = np.asarray(base["dist"])                                     # [8, T]
    inside = d <= r
    t_enter = []
    for i in range(8):
        idx = np.nonzero(inside[i, GO - 1:])[0]
        t_enter.append(float(idx[0] * 10) if len(idx) else float("nan"))
    res = dict(run=Path(run_dir).name, params_file=params_file,
               success=float(inside[:, -1].mean()), final_dist_cm=(100 * d[:, -1]).round(3).tolist(),
               t_enter_ms=t_enter, last05_dist_cm=(100 * d[:, -50:].mean(1)).round(3).tolist(),
               episode_reward=float(np.asarray(base["reward"]).sum(1).mean()),
               hold_u=float(np.asarray(base["u"])[:, -50:].mean()),
               last05_hand_speed_cm_s=(100 * np.asarray(base["hand_speed"])[:, -50:].mean(1)).round(3).tolist(),
               last05_joint_speed=np.asarray(base["joint_speed"])[:, -50:].mean(1).round(4).tolist())
    long = jax.jit(jax.vmap(lambda a: trial(a, jp.zeros((T_LONG, 2)))))(angles)
    res.update(end8s_hand_speed_cm_s=(100 * np.asarray(long["hand_speed"])[:, -10:].mean(1)).round(3).tolist(),
               end8s_joint_speed=np.asarray(long["joint_speed"])[:, -10:].mean(1).round(4).tolist(),
               end8s_dist_cm=(100 * np.asarray(long["dist"])[:, -1]).round(3).tolist())
    from rnn_sysid import arm, armexp
    system = armexp.ArmSystem(ctrl=arm.GRUController.load(Path(run_dir)), env=env)
    for a in EQ_DIRS:
        y, resid, J = armexp.solve_equilibrium(system, np.asarray(long["y_end"][a]), angle_index=a)
        q = y[n:n + 2]
        hand = np.asarray(mn_arm.hand(env.arm, jp.asarray(q), jp.zeros(2))[0])
        tgt = np.asarray(env.reset(jax.random.PRNGKey(0)).info["start_xy"][:2]) + D * np.array(
            [np.cos(np.deg2rad(45 * a)), np.sin(np.deg2rad(45 * a))])
        res[f"eq_dir{a}"] = dict(residual=float(resid), spectral_radius=float(np.max(np.abs(np.linalg.eigvals(J))))
                                 if np.all(np.isfinite(J)) else float("nan"),
                                 dist_cm=float(100 * np.linalg.norm(hand - tgt)))

    for name, (on, end) in PUSHES.items():
        def pushed(a_reach, a_push):
            f = PUSH_N * jp.array([jp.cos(a_push), jp.sin(a_push)])
            force = jp.where(((jp.arange(T) >= on) & (jp.arange(T) < on + PUSH_STEPS))[:, None], f, 0.0)
            return trial(a_reach, force)
        ar, ap = jp.meshgrid(angles, angles, indexing="ij")
        out = jax.jit(jax.vmap(pushed))(ar.ravel(), ap.ravel())
        ref = jax.tree_util.tree_map(lambda x: jp.repeat(x, 8, axis=0), base)      # same reach, no pulse
        w = slice(on, end)
        disp = np.linalg.norm(np.asarray(out["hand"] - ref["hand"])[:, w], axis=-1).max(1)
        du = np.abs(np.asarray(out["u"] - ref["u"])[:, w]).max(axis=(1, 2))
        res[f"push_{name}_disp_cm"] = float(100 * disp.mean())
        res[f"push_{name}_disp_cm_max"] = float(100 * disp.max())
        res[f"push_{name}_du"] = float(du.mean())
        res[f"push_{name}_du_max"] = float(du.max())
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    args = sys.argv[1:]
    params_file = "params_final.pkl"
    if args and args[0].startswith("--params="):
        params_file = args.pop(0).split("=", 1)[1]
    for run_dir in args:
        res = run_network(run_dir, params_file)
        tag = "" if params_file == "params_final.pkl" else "__" + params_file.replace(".pkl", "")
        (OUT / f"{res['run']}{tag}.json").write_text(json.dumps(res, indent=1))
        print(f"{res['run']}: success={res['success']:.3f} final_cm={res['final_dist_cm']} "
              f"t_enter_ms={res['t_enter_ms']} last0.5s_cm={np.mean(res['last05_dist_cm']):.2f} "
              f"R={res['episode_reward']:.1f} hold_u={res['hold_u']:.3f} "
              f"last0.5s hand speed {np.mean(res['last05_hand_speed_cm_s']):.2f} cm/s | 8 s: hand speed "
              f"{np.mean(res['end8s_hand_speed_cm_s']):.3f} cm/s dist {res['end8s_dist_cm']} | eq "
              f"{ {a: res[f'eq_dir{a}'] for a in EQ_DIRS} } | "
              f"push pre-go {res['push_pre_go_disp_cm']:.3f} cm du {res['push_pre_go_du']:.4f} | "
              f"hold {res['push_hold_disp_cm']:.3f} cm du {res['push_hold_du']:.4f}", flush=True)


if __name__ == "__main__":
    main()
