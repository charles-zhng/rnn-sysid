"""Sanity check for train_variants.DisturbanceEnv: pulses fire at the intended rate and move the
hand; lowfb noise has the intended std on the sensory obs channels only."""
import sys
import jax
import jax.numpy as jp
import numpy as np
from motor_task_alignment import env as env_module
from rnn_sysid import train_variants as tv
sys.path.insert(0, str(tv.MTA_ROOT / "analysis" / "study"))
import perturb

impl = sys.argv[1] if len(sys.argv) > 1 else "jax"
base = env_module.ReachingEnv(body_model=tv.BODY, task="train_center_out",
                              config_overrides={"impl": impl, "inside_bonus_weight": 1.0})
fr = perturb.force_radius_N(tv.BODY)
print("obs size", base.observation_size, "force radius", fr, "dt", base.dt)
for regime in ["base", "lowfb", "highfb"]:
    env = tv.DisturbanceEnv(base, regime, fr)
    def roll(key):
        s = env.reset(key)
        def f(s, _):
            a = 0.1 * jp.ones(env.action_size)
            s2 = env.step(s, a)
            return s2, (s2.obs["state"], s2.data.xfrc_applied[env.body_id, :3], env._finger_xy(s2.data))
        return jax.lax.scan(f, s, None, length=300)[1]
    obs, frc, fxy = jax.jit(jax.vmap(roll))(jax.random.split(jax.random.PRNGKey(0), 64))
    obs, frc, fxy = map(np.asarray, (obs, frc, fxy))
    on = np.linalg.norm(frc, axis=-1) > 0
    print(regime, "frac steps with force", on.mean().round(3), "max |F|", np.linalg.norm(frc, axis=-1).max().round(2),
          "obs diff std per channel", np.diff(obs, axis=1).std(axis=(0, 1)).round(4), "finger range", np.ptp(fxy[..., :2], axis=1).mean(0).round(3))
