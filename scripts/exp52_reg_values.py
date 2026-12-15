"""exp_52: the regularizer values of trained networks, to see how much the regularizers changed them.

Per network (params_final.pkl): R_L2 (rnn_sysid.sussillo_reg.input_readout_l2), R_FR = mean(h^2) and the exact
R_J = mean ||dF/dh||_F^2 (sussillo_reg.jacobian_sq_exact) over the visited states (h[t], obs[t]) of 64 of the fixed
test reaches (keys of scripts/codol_pilot_eval.py, PRNGKey(0) split 256, first 64), deterministic policy, all 500 steps.
Writes results/motornet/exp52/reg_values.json {cell: {seed: {weight_l2, firing_rate, jacobian}}}.

    python scripts/exp52_reg_values.py --cells a,b --seeds 0-3 [--cells2 c,d --seeds2 0-1]
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jp

from rnn_sysid import mn_env, sussillo_reg as sr

jax.config.update("jax_default_matmul_precision", "highest")
ROOT = Path(__file__).resolve().parents[1]
CK = ROOT / "checkpoints/motornet/2link_muscle_mn/codol_reach"
OUT = ROOT / "results/motornet/exp52/reg_values.json"
T, N = 500, 64


def seeds_of(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def values(run_dir):
    (norm, pol, _), nets, env, _ = mn_env.load_checkpoint(run_dir)
    n = int(nets.rnn_hidden_size)
    dist = nets.parametric_action_distribution

    def trial(key):
        def step(carry, _):
            s, h = carry
            logits, h2 = nets.policy_network.apply(norm, pol, {"state": s.obs["state"]}, h)
            return (env.step(s, dist.mode(logits)), h2), (h, s.obs["state"], h2)
        return jax.lax.scan(step, (env.reset(key), jp.zeros(n)), None, length=T)[1]

    keys = jax.random.split(jax.random.PRNGKey(0), 256)[:N]
    h_in, obs, h_out = jax.jit(jax.vmap(trial))(keys)
    h_in, obs = h_in.reshape(-1, n), obs.reshape(-1, obs.shape[-1])
    step = lambda hh: nets.policy_network.apply(norm, pol, {"state": obs}, hh)[1]
    r_j = jax.jit(lambda h: sr.jacobian_sq_exact(step, h))(h_in)
    return dict(weight_l2=float(sr.input_readout_l2(pol)), firing_rate=float(jp.mean(jp.square(h_out))),
                jacobian=float(r_j))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True)
    ap.add_argument("--seeds", default="0-3")
    ap.add_argument("--cells2", default="")
    ap.add_argument("--seeds2", default="0-1")
    a = ap.parse_args()
    jobs = [(c, s) for c in a.cells.split(",") for s in seeds_of(a.seeds)]
    jobs += [(c, s) for c in a.cells2.split(",") if c for s in seeds_of(a.seeds2)]
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    for c, s in jobs:
        v = values(CK / f"2link_muscle_mn__gru64__{c}__s{s}")
        out.setdefault(c, {})[str(s)] = v
        print(c, s, {k: round(x, 4) for k, x in v.items()}, flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
