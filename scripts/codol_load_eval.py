"""Load runs of the Codol task through mn_env.load_checkpoint and roll out 64 random reaches each (deterministic
policy, 5 s): share of trials that ended (800 ms inside the 1 cm target), time to the end, hand-to-target distance
at the end of the 5 s, summed reward.

    python scripts/codol_load_eval.py RUN_DIR [RUN_DIR ...]
"""
import sys

import jax
import jax.numpy as jp
import numpy as np

from rnn_sysid import mn_codol, mn_env, train_supervised as ts

for d in sys.argv[1:]:
    (norm, pol, _), nets, env, cfg = mn_env.load_checkpoint(d)
    assert isinstance(env, mn_codol.CodolReachEnv), type(env)
    out = jax.jit(jax.vmap(lambda k: ts.make_episode(env, nets, mn_codol.EPISODE_STEPS, remat=False)(norm, pol, k)))(
        jax.random.split(jax.random.PRNGKey(0), 64))
    ended = np.asarray(out["success"][:, -1]) > 0.5
    t_end = np.argmax(np.asarray(out["success"]) > 0.5, axis=1) + 1
    print(f"loaded {d}: task={cfg['task']} ended={ended.mean():.3f} "
          f"time_to_end_s={np.median(t_end[ended]) / 100 if ended.any() else float('nan'):.2f} "
          f"dist_at_5s_cm={100 * float(jp.median(out['dist'][:, -1])):.2f} "
          f"episode_reward={float(jp.mean(jp.sum(out['reward'], 1))):.2f} finite={bool(jp.all(jp.isfinite(out['u'])))}",
          flush=True)
