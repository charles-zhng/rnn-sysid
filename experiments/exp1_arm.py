"""Experiment 1, arm extension (doc section 4.4, standard RNN route).

For one trained GRU controller (size, regime, seed):
  * nominal behavior (8 reaches): hand paths, movement time, peak speed, effort, co-contraction;
  * feedback reliance measured from perturbations: cursor displacement (1 cm, 100 ms, mid-reach,
    perpendicular) and hand force pulse responses;
  * within-network identification: repeated probed reaches, windowed OLS / IV fits of (A_t, B_t)
    against ground-truth Jacobians averaged over each window's visited states; nominal-only
    regressor rank; probe-free neural response prediction to cursor displacements (first 50 ms).
Cross-network comparison uses behavior and intervention responses only (different neural coordinates).
Writes results/exp1_arm/gru{size}_{regime}_s{seed}.json (+ traces npz).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from rnn_sysid import arm, armexp
from rnn_sysid import evaluate as ev

OUT = Path(__file__).resolve().parents[1] / "results" / "exp1_arm"
T = 260
GO = arm.GO_STEP
WINDOWS = {"hold_pre": (70, 100), "early": (100, 120), "mid": (120, 140), "late": (140, 170), "post": (200, 240)}
AMPS = (0.05, 0.1, 0.2)
CURSOR_ON, CURSOR_LEN = GO + 15, 10
PULSE_ON, PULSE_LEN = GO + 10, 5


def lag_for(n):
    return int(np.ceil((n + arm.M_SENS) / arm.M_SENS)) + 6


def behavior(o, nq_nv):
    fxy = o["finger"]                       # [N, T+1, 2]
    start = fxy[:, 0]
    speed = np.linalg.norm(np.diff(fxy, axis=1), axis=-1) / 0.01
    u = o["u"]
    tgt_dist = np.linalg.norm(fxy - fxy[:, -1:], axis=-1)
    mt = np.array([np.argmax((tgt_dist[i, GO:] < 0.01)) for i in range(len(fxy))]) * 0.01
    pairs = [(0, 1), (2, 3), (4, 5)]
    cocon_hold = np.mean([np.minimum(u[:, 200:, a], u[:, 200:, b]).mean() for a, b in pairs])
    return {"movement_time_s": mt.tolist(), "peak_speed": speed.max(1).tolist(),
            "endpoint_err_m": np.linalg.norm(fxy[:, -1] - (start + 0.1 * np.stack([np.cos(np.arange(8) * np.pi / 4),
                                                                                    np.sin(np.arange(8) * np.pi / 4)], 1)), axis=-1).tolist(),
            "effort": float((u ** 2).sum(-1).mean()), "cocontraction_hold": float(cocon_hold),
            "act_baseline_hold": float(o["x"][:, 200:, nq_nv:].mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--regime", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n-trials", type=int, default=2000)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"gru{args.size}_{args.regime}_s{args.seed}"
    t_start = time.time()
    log = lambda m: print(f"[{time.time()-t_start:6.0f}s] {m}", flush=True)
    sys_ = armexp.ArmSystem.load(args.size, args.regime, args.seed)
    n = sys_.n
    nq_nv = int(sys_.env._mj_model.nq + sys_.env._mj_model.nv)
    summ = {"size": args.size, "regime": args.regime, "seed": args.seed, "n": n, "amps": list(AMPS), "windows_def": WINDOWS}

    # nominal + perturbations (8 directions)
    dirs = jnp.arange(8, dtype=jnp.int32)
    keys = jax.random.split(jax.random.PRNGKey(0), 8)
    nom = armexp.run_batches(sys_, T, armexp.broadcast_spec(sys_, T, 8, angle_index=dirs), keys)
    summ["behavior"] = behavior(nom, nq_nv)
    ang = np.arange(8) * np.pi / 4
    perp = np.stack([-np.sin(ang), np.cos(ang)], 1)                 # perpendicular to each reach
    cur = np.zeros((8, T, 2)); cur[:, CURSOR_ON:CURSOR_ON + CURSOR_LEN] = 0.01 * perp[:, None]
    cu = armexp.run_batches(sys_, T, armexp.broadcast_spec(sys_, T, 8, angle_index=dirs, cursor=jnp.asarray(cur)), keys)
    fmag = 15.0
    frc = np.zeros((8, T, 2)); frc[:, PULSE_ON:PULSE_ON + PULSE_LEN] = fmag * perp[:, None]
    fp = armexp.run_batches(sys_, T, armexp.broadcast_spec(sys_, T, 8, angle_index=dirs, force=jnp.asarray(frc)), keys)
    lat = lambda o: np.einsum("ntk,nk->nt", o["finger"] - nom["finger"], perp)
    cu_lat, fp_lat = lat(cu), lat(fp)
    summ["feedback"] = {
        # hand moves opposite to the perceived displacement: correction gain = -min lateral / 1 cm
        "cursor_correction_gain": float(np.mean(-cu_lat[:, CURSOR_ON:CURSOR_ON + 40].min(1) / 0.01)),
        "cursor_neural_dev": float(np.linalg.norm(cu["h"] - nom["h"], axis=-1)[:, CURSOR_ON:CURSOR_ON + 20].max(1).mean()),
        "pulse_peak_dev_cm": float(100 * fp_lat[:, PULSE_ON:].max(1).mean()),
        "pulse_recovery_steps": float(np.mean([np.argmax(np.abs(fp_lat[i, PULSE_ON + 5:]) < 0.002) for i in range(8)])),
        "pulse_force_N": fmag}
    np.savez_compressed(OUT / f"{tag}_traces.npz", nom_finger=nom["finger"], cursor_lat=cu_lat, pulse_lat=fp_lat,
                        nom_u=nom["u"], cursor_finger=cu["finger"], pulse_finger=fp["finger"])
    log(f"behavior/feedback: {summ['feedback']}")

    # probed identification (repeated reaches, probes from t = 0). Fits are per reach direction
    # (each direction has its own operating trajectory) and per short window; ground truth is the
    # mean Jacobian over that direction's visited states in the window. Amplitude sweep separates
    # finite-amplitude (nonlinearity) error from finite-sample error.
    N = args.n_trials
    lag = lag_for(n)
    d = jnp.arange(N, dtype=jnp.int32) % 8
    groups = np.asarray(d)
    amp_res = {}
    for amp in AMPS:
        k = jax.random.fold_in(jax.random.PRNGKey(1), int(amp * 1000))
        p = amp * jnp.asarray(arm.PROBE_SCALE) * jax.random.normal(k, (N, T, arm.M_SENS))
        o = armexp.run_batches(sys_, T, armexp.broadcast_spec(sys_, T, N, angle_index=d, p=p), jax.random.split(k, N))
        p = np.asarray(p)
        obs_in = o["obs"].copy(); obs_in[..., arm.SENS] += p
        wins = {}
        for wname, (t0, t1) in WINDOWS.items():
            per = []
            for di in range(8):
                sel = groups == di
                r = armexp.window_fit(o["h"][sel], o["s"][sel], p[sel], np.zeros(sel.sum(), int), t0, t1, min(lag, t0))
                A_t, B_t, A_sd = armexp.true_window_jacobians(sys_, o["h"][sel], obs_in[sel], t0, t1, max_trials=32)
                w = {"cc_min": float(r["cc"][-1]), "true_B_norm": float(np.linalg.norm(B_t)),
                     "true_A_rho": float(np.abs(np.linalg.eigvals(A_t)).max()),
                     "jacobian_variability": float(np.linalg.norm(A_sd) / np.linalg.norm(A_t)), "excited_dims": int(r["Vk"].shape[1])}
                w["cc_sub_min"] = float(r["cc_sub"][-1])
                for meth in ("OLS", "IV", "OLS_sub", "IV_sub"):
                    A, B = r[meth]
                    w[f"{meth}_A_err"] = ev.rel_fro(A, A_t); w[f"{meth}_B_err"] = ev.rel_fro(B, B_t)
                    w[f"{meth}_A_sub_err"] = armexp.subspace_err(A, A_t, r["Vk"])
                    w[f"{meth}_irf_err"] = armexp.irf_err(A, B, A_t, B_t, L=min(30, t1 - t0))
                per.append(w)
            wins[wname] = {k2: float(np.median([w[k2] for w in per])) for k2 in per[0]}
            log(f"amp {amp} window {wname}: " + ", ".join(f"{k2}={v:.3g}" for k2, v in wins[wname].items()))
        amp_res[str(amp)] = wins
    summ["windows"] = amp_res
    # nominal-only identifiability: regressor spectrum of noise-free nominal reaches
    from rnn_sysid.estimators import regression as reg
    Y, X, _ = reg.stack_samples(jnp.asarray(nom["h"]), jnp.asarray(nom["s"]), None, 60, T - 1, 0)
    sv = np.asarray(reg.regressor_singular_values(X))
    summ["nominal_regressor_sv"] = sv.tolist()
    summ["nominal_rank_1e-6"] = int((sv > 1e-6).sum())
    summ["runtime_s"] = time.time() - t_start
    (OUT / f"{tag}.json").write_text(json.dumps(summ, indent=1, default=float))
    log("done")


if __name__ == "__main__":
    main()
