"""Experiment 10: does a controller identified from one body predict a different body? (all 18 arm networks)

For each network at its post-reach hold equilibrium: 2000 probed identification trials (sensory probes
0.1 x scale, private neural noise 0.005) on the original body; subspace IV and OLS fits of (A, B) in the
probe-reached directions and a readout from the recorded commands. Held-out test: 50 ms, 1 N hand
force pulses and 300 ms, 1 cm cursor displacements in 8 directions, on the original body and on four
altered bodies (joint damping 1 or 2 N m s/rad; segment inertia x 1.5 or 2). Predictions:
  fitted controller   identified linear controller + readout driving the nonlinear arm of each body;
  true controller     the network's own linearization (floor of any linear controller model);
  original loop       the network's measured responses on the original body, used unchanged
                      (what a model of the original loop predicts for any body).
Scored against the network's own responses on each body (hand and neural nRMSE, 200-600 ms window).
Writes results/exp10_transfer/gru{size}_{regime}_s{seed}.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import exp5_realistic as e5r
import jax
import jax.numpy as jnp
import numpy as np

from rnn_sysid import arm, armexp
from rnn_sysid import evaluate as ev

OUT = Path(__file__).resolve().parents[1] / "results" / "exp10_transfer"
T, T0, N_ID = 200, 70, 2000
BODIES = {"orig": {}, "damp1": {"damping": 1.0}, "damp2": {"damping": 2.0}, "inert1.5": {"inertia_scale": 1.5},
          "inert2": {"inertia_scale": 2.0}}


def setup(size, regime, seed):
    sys_ = armexp.ArmSystem.load(size, regime, seed)
    n = sys_.n
    nom = jax.jit(arm.make_rollout(sys_.ctrl, sys_.env, 400))(jax.random.PRNGKey(0), sys_.spec(400))
    y0 = np.concatenate([np.asarray(nom["h"][-1]), np.asarray(nom["x"][-1])])
    y_eq, resid, _ = armexp.solve_equilibrium(sys_, y0)
    ops = armexp.local_operators(sys_, y_eq)
    return {"sys": sys_, "n": n, "y_eq": y_eq, "ops": ops, "eq_resid": resid}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--regime", default="base")
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"gru{a.size}_{a.regime}_s{a.seed}"
    t_start = time.time()
    log = lambda m: print(f"[{time.time()-t_start:6.0f}s] {m}", flush=True)
    S = setup(a.size, a.regime, a.seed)
    sys_, n, y_eq, ops = S["sys"], S["n"], S["y_eq"], S["ops"]
    # identification data (original body)
    key = jax.random.PRNGKey(5)
    kp, ke, kg = jax.random.split(key, 3)
    p = 0.1 * jnp.asarray(arm.PROBE_SCALE) * jax.random.normal(kp, (N_ID, T, arm.M_SENS))
    eps = 0.005 * jax.random.normal(ke, (N_ID, T, n))
    kw = dict(h0=jnp.broadcast_to(jnp.asarray(y_eq[:n]), (N_ID, n)), x0=jnp.broadcast_to(jnp.asarray(y_eq[n:]), (N_ID, len(y_eq) - n)),
              use_x0=jnp.ones(N_ID, bool), t0=jnp.full(N_ID, armexp.HOLD_T0, jnp.int32), p=p, eps=eps)
    o = armexp.run_batches(sys_, T, armexp.broadcast_spec(sys_, T, N_ID, **kw), jax.random.split(kg, N_ID))
    p = np.asarray(p)
    # drop trials where the simulation produced non-finite values (rare MuJoCo instabilities)
    ok = np.isfinite(o["h"]).all((1, 2)) & np.isfinite(o["s"]).all((1, 2)) & np.isfinite(o["u"]).all((1, 2))
    n_bad = int((~ok).sum())
    o = {k: v[ok] for k, v in o.items()}
    p = p[ok]
    N_ok = int(ok.sum())
    log(f"non-finite trials dropped: {n_bad}")
    s_ref = o["s"][:, T0:].reshape(-1, arm.M_SENS).mean(0).astype(np.float64)
    u_ref = o["u"][:, T0:].reshape(-1, o["u"].shape[-1]).mean(0).astype(np.float64)
    lag = int(np.ceil((n + arm.M_SENS) / arm.M_SENS)) + 6
    r = armexp.window_fit(o["h"], o["s"], p, np.zeros(N_ok, int), T0, T - 1, lag, center_ref=(y_eq[:n].astype(np.float64), s_ref),
                          methods=("OLS", "OLS_sub", "IV_sub"))
    Vk = r["Vk"]
    R = armexp.readout_fit(o["h"], o["u"], T0, T - 1, y_eq[:n].astype(np.float64), u_ref, Vk)
    R_full = armexp.readout_fit(o["h"], o["u"], T0, T - 1, y_eq[:n].astype(np.float64), u_ref)
    log(f"identified: k={Vk.shape[1]}")
    hyb = e5r.HybridEval({"sys": sys_, "n": n, "y_eq": y_eq}, BODIES, log)
    res = {"k": int(Vk.shape[1]), "eq_resid": S["eq_resid"], "n_nonfinite_trials": n_bad, "bodies": {}}
    preds = {"truth": hyb.score(ops["A"], ops["B"], np.eye(n), ops["R"][None], ops["obs_eq"][arm.SENS], ops["u_eq"], np.arange(n))}
    for m in ("IV_sub", "OLS_sub", "OLS"):
        A, B = r[m]
        preds[m] = hyb.score(A, B, np.eye(n), (R_full if m == "OLS" else R)[None], s_ref, u_ref, np.arange(n))
    sl = slice(20, 60)
    for b in BODIES:
        entry = {m: preds[m][b] for m in preds}
        loop = {}
        for kind, rows in (("force", slice(0, hyb.nd)), ("cursor", slice(hyb.nd, 2 * hyb.nd))):
            loop[kind] = {"hand": float(ev.nrmse(hyb.true["orig"]["hand"][rows, sl], hyb.true[b]["hand"][rows, sl])),
                          "neural": float(ev.nrmse(hyb.true["orig"]["h"][rows, sl], hyb.true[b]["h"][rows, sl]))}
        entry["orig_loop"] = loop
        # how much the body changes the response at all
        entry["body_effect_hand_force"] = loop["force"]["hand"]
        res["bodies"][b] = entry
        log(f"{b}: full OLS {entry['OLS']['force']['hand']:.3f} IV {entry['IV_sub']['force']['hand']:.3f} truth {entry['truth']['force']['hand']:.3f} loop {loop['force']['hand']:.3f}")
    res["runtime_s"] = time.time() - t_start
    (OUT / f"{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    log("done")


if __name__ == "__main__":
    main()
