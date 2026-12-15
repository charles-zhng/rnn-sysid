"""Experiment 7: does natural variability identify the controller without perturbations? (arm, hold)

Reviewer question: real reaches contain intrinsic noise, which also excites the loop. A GRU controller
holds the arm at its post-reach equilibrium with private white neural noise (0.005 per unit), with or
without slow upstream input (AR(1), sigma 0.02, tau 0.2 s, random direction), and with or without
sensory probes (0.1 x probe scale). Scored against the visited-state controller kernel (30 lags).

Recordings and fits:
  all units, no recording noise: state regression h[t+1] ~ [h[t], s[t]] by OLS (any data) and, with
      probes, subspace OLS / IV in the probe-reached directions (as in Exps 1-3);
  32 units, noise ratio 1: delay-embedded regression (ARX, d in {1, 2, 4, 8}) by OLS, d chosen by
      held-out one-step error (the only data-only rule without perturbations).
Trial budgets 250 / 1000 / 4000 (2 s holds, analysis window 0.7-2.0 s).

Writes results/exp7_natural/gru{size}_{regime}_s{seed}.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from rnn_sysid import arm, armexp
from rnn_sysid import realistic as rl
from rnn_sysid.estimators import regression as reg
from rnn_sysid.linear import ar1_drive

OUT = Path(__file__).resolve().parents[1] / "results" / "exp7_natural"
T, T0, L_IRF = 200, 70, 30
EPS, SIGMA_Q, TAU_Q, PROBE = 0.005, 0.02, 0.2, 0.1
BUDGETS = (250, 1000, 4000)
N_VAL = 250


def setup(size, regime, seed):
    sys_ = armexp.ArmSystem.load(size, regime, seed)
    n = sys_.n
    nom = jax.jit(arm.make_rollout(sys_.ctrl, sys_.env, 400))(jax.random.PRNGKey(0), sys_.spec(400))
    y0 = np.concatenate([np.asarray(nom["h"][-1]), np.asarray(nom["x"][-1])])
    y_eq, resid, _ = armexp.solve_equilibrium(sys_, y0)
    rng = np.random.default_rng(seed)
    G = rng.normal(size=(n, 1)); G /= np.linalg.norm(G)
    return sys_, y_eq, G, resid


def gen(sys_, y_eq, G, N, key, drive, probe):
    n = sys_.n
    kp, kq, ke, kg = jax.random.split(key, 4)
    p = probe * PROBE * jnp.asarray(arm.PROBE_SCALE) * jax.random.normal(kp, (N, T, arm.M_SENS))
    q = jnp.asarray(ar1_drive(kq, N, T, 1, TAU_Q, SIGMA_Q * drive), jnp.float32)
    eps = EPS * jax.random.normal(ke, (N, T, n))
    kw = dict(h0=jnp.broadcast_to(jnp.asarray(y_eq[:n]), (N, n)), x0=jnp.broadcast_to(jnp.asarray(y_eq[n:]), (N, len(y_eq) - n)),
              use_x0=jnp.ones(N, bool), t0=jnp.full(N, armexp.HOLD_T0, jnp.int32), p=p, q=q, eps=eps,
              G=jnp.broadcast_to(jnp.asarray(G, jnp.float32), (N, n, 1)))
    o = armexp.run_batches(sys_, T, armexp.broadcast_spec(sys_, T, N, **kw), jax.random.split(kg, N))
    return np.asarray(p), o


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
    sys_, y_eq, G, resid = setup(a.size, a.regime, a.seed)
    n = sys_.n
    ref = (y_eq[:n].astype(np.float64), None)
    lag = int(np.ceil((n + arm.M_SENS) / arm.M_SENS)) + 6
    rows = []
    for drive, probe in itertools.product((0, 1), (0, 1)):
        # truth at the visited states of this condition
        p, o = gen(sys_, y_eq, G, 256, jax.random.PRNGKey(99 + 2 * drive + probe), drive, probe)
        obs_in = o["obs"].copy(); obs_in[..., arm.SENS] = o["s"]
        A_vis, B_vis, _ = armexp.true_window_jacobians(sys_, o["h"], obs_in, T0, T - 1, max_trials=128)
        A_vis, B_vis = np.asarray(A_vis, np.float64), np.asarray(B_vis, np.float64)
        G_full = armexp.irf(A_vis, B_vis, L_IRF)
        idx = rl.choose_units(n, 32, 1000 + a.seed)
        p_va, o_va = gen(sys_, y_eq, G, N_VAL, jax.random.PRNGKey(7 + 2 * drive + probe), drive, probe)
        for N in BUDGETS:
            p, o = gen(sys_, y_eq, G, N, jax.random.PRNGKey(1000 * N + 2 * drive + probe), drive, probe)
            row = {"drive": drive, "probe": probe, "N": N}
            dh = o["h"].astype(np.float64) - ref[0]
            s_ref = o["s"][:, T0:].reshape(-1, arm.M_SENS).mean(0)
            ds = o["s"].astype(np.float64) - s_ref
            # all units: full-state OLS
            m = reg.moments(dh[:, T0 + 1:], np.concatenate([dh[:, T0:-1], ds[:, T0:]], -1))
            th = reg.ols_m(m)
            # conditioning: how much of the sensory signal is predictable from the current neural state
            Xh, Xs = dh[:, T0:-1].reshape(-1, n), ds[:, T0:].reshape(-1, arm.M_SENS)
            res_s = Xs - Xh @ np.linalg.lstsq(Xh, Xs, rcond=None)[0]
            row["s_unexplained_by_h"] = float(np.sum(res_s ** 2) / np.sum((Xs - Xs.mean(0)) ** 2))
            row["full_OLS"] = armexp.irf_err(th[:, :n], th[:, n:], A_vis, B_vis, L_IRF)
            if probe:
                r = armexp.window_fit(o["h"], o["s"], p, np.zeros(N, int), T0, T - 1, lag,
                                      center_ref=(ref[0], s_ref), methods=("OLS_sub", "IV_sub"))
                for mth in ("OLS_sub", "IV_sub"):
                    row[f"full_{mth}"] = armexp.irf_err(*r[mth], A_vis, B_vis, L_IRF)
                row["k_excited"] = int(r["Vk"].shape[1])
            # 32 noisy units: ARX, delays chosen by held-out one-step error
            unit_std = dh[:, T0:].reshape(-1, n).std(0)
            y, mu = rl.center_time(rl.observe(o["h"], idx, 1.0, unit_std, 3))
            yv, _ = rl.center_time(rl.observe(o_va["h"], idx, 1.0, unit_std, 4), mu)
            s_c, mus = rl.center_time(o["s"]); s_v, _ = rl.center_time(o_va["s"], mus)
            G_rec = G_full[:, idx]
            best = None
            for d in (1, 2, 4, 8):
                A, B, C = rl.arx_fit(y, s_c, T0, d, "ols", ridge_rel=1e-6)
                e1 = rl.one_step_score((A, B, C, d), yv, s_v, T0, "ARX")
                err = rl.irf_rel_err(rl.ss_irf(A, B, C, L_IRF), G_rec)
                row[f"rec32_ARX_d{d}"] = err
                if best is None or e1 < best[0]:
                    best = (e1, d, err)
            row["rec32_ARX_1step"], row["rec32_ARX_d"] = best[2], best[1]
            rows.append(row)
            log(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}))
        (OUT / f"{tag}.json").write_text(json.dumps({"size": a.size, "regime": a.regime, "seed": a.seed, "n": n,
                                                     "eq_resid": resid, "rows": rows}, indent=1, default=float))
    log("done")


if __name__ == "__main__":
    main()
