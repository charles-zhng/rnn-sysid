"""Experiment 2 (point mass; doc section 5): same controller, different bodies.

The linear observer-controller (internal model of the ORIGINAL body, L_high) is frozen while the
body's mass or viscous damping changes. At the hold equilibrium (z = 0, h = 0) the controller
operators (A*, B*) are identical across bodies while the loop modes change. Tests:
  * condition-wise fits (OLS / IV / InputDSA) preserve A*, B*; autonomous DMD modes change;
  * transfer: controller fit on the original body only + each altered body's known (P, Q, Qf) +
    regressed readout predicts held-out force-pulse responses; compared with the original
    complete-loop response (best possible loop-only model) and FIR (cannot recombine);
  * controls: sensory replay and command replay (passive body response).
Outputs results/exp2_pointmass/{summary.json, traces.npz}.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from rnn_sysid import evaluate as ev
from rnn_sysid import linear as lin
from rnn_sysid.estimators import dsa_adapter
from rnn_sysid.estimators import regression as reg

OUT = Path(__file__).resolve().parents[1] / "results" / "exp2_pointmass"
T = 150
PROBE_SCALE = np.array([0.01, 0.01, 0.05, 0.05])
BODIES = {"orig": (1.0, 2.0), "m0.5": (0.5, 2.0), "m2": (2.0, 2.0),
          "b0": (1.0, 0.0), "b4": (1.0, 4.0), "b8": (1.0, 8.0)}     # (mass scale, damping N s/m)
TAU_E = 0.020
EPS_STD = 1e-4
LAG = 2
T0 = 5
H_TEST = 40                       # 400 ms prediction horizon


def make_loops():
    P0, Q0, Qf0 = lin.plant_matrices()
    K = lin.default_K(P0, Q0)
    base = lin.LinearLoop(P0, Q0, Qf0, K, lin.observer_gain(P0, np.eye(4), TAU_E))
    loops = {}
    for name, (ms, b) in BODIES.items():
        P, Q, Qf = lin.plant_matrices(mass=lin.MASS * ms, damping=b)
        loops[name] = base.with_body(P, Q, Qf)
    return loops


def hold_data(loop, n_trials, key, amp=1.0):
    k1, k2 = jax.random.split(key)
    p = amp * PROBE_SCALE * jax.random.normal(k1, (n_trials, T, 4))
    eps = EPS_STD * jax.random.normal(k2, (n_trials, T, 4))
    z0 = np.zeros((n_trials, 4))
    return p, lin.simulate(loop, z0, z0, p, eps=eps)


def fit(p, out, dsa=True):
    groups = np.zeros(p.shape[0], int)
    dh, ds = reg.center(out["h"], groups), reg.center(out["s"], groups)
    Y, X, Z = reg.stack_samples(dh, ds, p, T0, T - 1, LAG)
    res = {"OLS": tuple(map(np.asarray, reg.split(reg.ols(X, Y), 4))),
           "IV": tuple(map(np.asarray, reg.split(reg.iv_2sls(X, Y, Z), 4)))}
    if dsa:
        m = dsa_adapter.fit_subspace_dmdc(np.asarray(dh), np.asarray(ds), n_delays=1, rank=4)
        res["InputDSA"] = (m["A_y"], m["B_y"])
        res["InputDSA_model"] = m
        d = dsa_adapter.fit_dmd(np.asarray(dh), n_delays=1)
        res["DMD"] = (d["A_y"], None)
    du = reg.center(out["u"], groups)
    R = np.asarray(jnp.linalg.lstsq(dh[:, :-1].reshape(-1, 4), du.reshape(-1, 2))[0].T)
    return res, R


def pulses(n_dirs=8, mag=5.0):
    ang = 2 * np.pi * np.arange(n_dirs) / n_dirs
    f = np.zeros((n_dirs, T, 2))
    f[:, 10:15] = mag * np.stack([np.cos(ang), np.sin(ang)], 1)[:, None]
    return f


def true_response(loop, f, replay_s=False, replay_u=False):
    N = f.shape[0]
    z0 = np.zeros((N, 4))
    zero = jnp.zeros((N, T, 4))
    o = lin.simulate(loop, z0, z0, zero, f=jnp.asarray(f),
                     replay_s=jnp.zeros((N, T, 4)) if replay_s else None,
                     replay_u=jnp.zeros((N, T, 2)) if replay_u else None)
    return {k: np.asarray(v) for k, v in o.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-trials", type=int, default=400)
    ap.add_argument("--reps", type=int, default=10)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    loops = make_loops()
    f = pulses()
    summary = {"config": {"T": T, "tau_e": TAU_E, "bodies": BODIES, "eps_std": EPS_STD, "lag": LAG,
                          "n_trials": args.n_trials, "reps": args.reps, "horizon_steps": H_TEST}}
    # ground truth: invariant controller, changing loop modes
    gt = {}
    for name, lp in loops.items():
        evs, tau, freq = ev.loop_modes(lp.loop_jacobian(), lin.CTRL_DT)
        gt[name] = {"A_minus_orig": float(np.abs(lp.A - loops["orig"].A).max()),
                    "loop_eigs": [[float(e.real), float(e.imag)] for e in evs],
                    "loop_tau_max_s": float(tau.max()), "loop_freq_max_hz": float(freq.max())}
    summary["ground_truth"] = gt

    # responses to identical pulses (intact, sensory replay, command replay)
    traces = {}
    for name, lp in loops.items():
        for mode, kw in (("intact", {}), ("sens_replay", {"replay_s": True}), ("cmd_replay", {"replay_u": True})):
            r = true_response(lp, f, **kw)
            traces[f"{name}_{mode}_hand"] = r["z"][:, :H_TEST + 11, :2]
            traces[f"{name}_{mode}_h"] = r["h"][:, :H_TEST + 11]

    # condition-wise fits (reps) + transfer
    rows, transfer = [], []
    key = jax.random.PRNGKey(2)
    for rep in range(args.reps):
        fits = {}
        for name, lp in loops.items():
            p, o = hold_data(lp, args.n_trials, jax.random.fold_in(jax.random.fold_in(key, rep), hash(name) % 1000))
            res, R = fit(p, o, dsa=rep < 3)
            fits[name] = (res, R)
            row = {"body": name, "rep": rep}
            for meth in ("OLS", "IV", "InputDSA"):
                if meth in res:
                    A, B = res[meth]
                    row[f"{meth}_A_err"] = ev.rel_fro(A, lp.A); row[f"{meth}_B_err"] = ev.rel_fro(B, lp.B)
            if "DMD" in res:
                Ad = res["DMD"][0]
                _, tau_d, freq_d = ev.loop_modes(Ad, lin.CTRL_DT)
                row["DMD_tau_max_s"] = float(tau_d.max()); row["DMD_eigs"] = [[float(e.real), float(e.imag)] for e in np.linalg.eigvals(Ad)]
                row["DMD_vs_orig_A"] = ev.rel_fro(Ad, loops["orig"].A)
            rows.append(row)
        # transfer: controller fitted on the original body only (estimator choices frozen)
        res0, R0 = fits["orig"]
        orig_resp = true_response(loops["orig"], f)
        for name, lp in loops.items():
            truth = true_response(lp, f)
            entry = {"body": name, "rep": rep}
            for meth in ("OLS", "IV", "InputDSA", "truth"):
                if meth == "truth":
                    A, B, R = lp.A, lp.B, -lp.K
                elif meth in res0:
                    (A, B), R = res0[meth], R0
                else:
                    continue
                pr = ev.closed_loop_predict(A, B, R, lp.P, lp.Q, lp.Qf, np.eye(4), T, f=f)
                sl = slice(10, 10 + H_TEST)
                entry[meth] = {"h": float(ev.nrmse(pr["h"][:, sl], truth["h"][:, sl])),
                               "u": float(ev.nrmse(pr["u"][:, sl], truth["u"][:, sl])),
                               "hand": float(ev.nrmse(pr["x"][:, sl, :2], truth["z"][:, sl, :2]))}
                if rep == 0 and meth in ("IV", "OLS"):
                    traces[f"transfer_{name}_{meth}_hand"] = pr["x"][:, :H_TEST + 11, :2]
                    traces[f"transfer_{name}_{meth}_h"] = pr["h"][:, :H_TEST + 11]
            sl = slice(10, 10 + H_TEST)
            entry["orig_loop"] = {"h": float(ev.nrmse(orig_resp["h"][:, sl], truth["h"][:, sl])),
                                  "u": float(ev.nrmse(orig_resp["u"][:, sl], truth["u"][:, sl])),
                                  "hand": float(ev.nrmse(orig_resp["z"][:, sl, :2], truth["z"][:, sl, :2]))}
            transfer.append(entry)
        print(f"[{time.time()-t0:.0f}s] rep {rep} done", flush=True)
    summary["condition_fits"] = rows
    summary["transfer"] = transfer
    # DSA distances between autonomous fits (rep 0): "looks different" contrast
    try:
        res = {}
        for name, lp in loops.items():
            p, o = hold_data(lp, args.n_trials, jax.random.fold_in(key, 999 + hash(name) % 1000))
            dh = reg.center(o["h"], np.zeros(args.n_trials, int))
            res[name] = dsa_adapter.fit_dmd(np.asarray(dh), n_delays=1)["A_y"]
        summary["dsa_vs_orig"] = {n_: dsa_adapter.dsa_distance(res["orig"], A_) for n_, A_ in res.items()}
    except Exception as e:  # noqa: BLE001
        summary["dsa_vs_orig_error"] = repr(e)
    np.savez_compressed(OUT / "traces.npz", **traces)
    summary["runtime_s"] = time.time() - t0
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print("done", summary["runtime_s"])


if __name__ == "__main__":
    main()
