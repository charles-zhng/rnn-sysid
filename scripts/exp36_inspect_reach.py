"""Print hand trajectories of a port checkpoint on the 8 test_center_out directions (distance to target and home,
joint angles, mean command) at selected steps."""
import sys, jax, jax.numpy as jp, numpy as np
from rnn_sysid import mn_arm, mn_env, train_supervised as ts
d = sys.argv[1]
pf = sys.argv[2] if len(sys.argv) > 2 else "params_final.pkl"
(norm, pol, val), nets, _, cfg = mn_env.load_checkpoint(d, params_file=pf)
for a in range(8):
    env = mn_env.MotorNetReachingEnv("test_center_out", config_overrides={**cfg.get("env_overrides", {}), "fixed_angle_index": a})
    ep = ts.make_episode(env, nets, 300, remat=False)

    def run(k):
        out = ep(norm, pol, k)
        st0 = env.reset(k)
        return out, st0.info
    out, info = jax.jit(run)(jax.random.PRNGKey(0))
    q = np.asarray(out["obs"]["state"][:, :2])
    hand = np.asarray(jax.vmap(lambda x: mn_arm.hand(env.arm, x, jp.zeros(2))[0])(jp.asarray(q)))
    tgt, home = np.asarray(info["final_target_xy"][:2]), np.asarray(info["start_xy"][:2])
    line = []
    for t in (0, 50, 99, 120, 150, 200, 250, 299):
        line.append(f"t{t}: dT={100*np.linalg.norm(hand[t]-tgt):.1f} dH={100*np.linalg.norm(hand[t]-home):.1f} q=({np.rad2deg(q[t,0]):.0f},{np.rad2deg(q[t,1]):.0f}) u={float(out['u'][t].mean()):.2f}")
    print(f"dir {a*45:3d}: " + " | ".join(line) + f" | return={float(out['reward'].sum()):.1f}")
