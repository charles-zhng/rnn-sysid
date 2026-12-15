"""Load a port checkpoint through mn_env.load_checkpoint and run 64 test_center_out trials (deterministic policy)."""
import sys, jax, jax.numpy as jp, numpy as np
from rnn_sysid import mn_env, train_supervised as ts
d = sys.argv[1]
(norm, pol, val), nets, env, cfg = mn_env.load_checkpoint(d, params_file=sys.argv[2] if len(sys.argv) > 2 else "params_final.pkl")
ep = ts.make_episode(env, nets, 300, remat=False)
out = jax.jit(jax.vmap(lambda k: ep(norm, pol, k)))(jax.random.split(jax.random.PRNGKey(0), 64))
print(f"loaded {d}: test success={float(jp.mean(out['success'][:, -1])):.3f} final dist={100*float(jp.mean(out['dist'][:, -1])):.2f} cm "
      f"episode reward={float(jp.mean(jp.sum(out['reward'], 1))):.1f} finite={bool(jp.all(jp.isfinite(out['u'])))}")
