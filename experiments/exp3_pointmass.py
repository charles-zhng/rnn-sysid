"""Experiment 3 (point mass; doc section 6): persistent upstream drive masquerading as recurrence.

Frozen linear observer-controller (one nonzero gain) with additive hidden AR(1) drive
h_{t+1} = F(h_t, s_t) + G q_t, q stationary with fixed variance sigma^2 and correlation time tau.
For each (tau, G direction) cell: trial-budget sweep x replicate datasets, fitting
OLS/DMDc, external-probe IV, residual dynamics, InputDSA (SubspaceDMDc) and PBSID-opt.
Estimator hyperparameters are chosen once per cell on separate validation data (largest budget,
independent seed) and then frozen across budgets and replicates.

Run one cell: python experiments/exp3_pointmass.py --cell <0..11>   (6 taus x 2 G)
Aggregate:    python experiments/exp3_pointmass.py --aggregate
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
from rnn_sysid.estimators import dsa_adapter, pbsid, resdyn
from rnn_sysid.estimators import regression as reg

OUT = Path(__file__).resolve().parents[1] / "results" / "exp3_pointmass"
T = 150
PROBE_SCALE = np.array([0.01, 0.01, 0.05, 0.05])
TAUS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.5]          # s; 0 = white-noise control
GS = {"vel": np.array([0.0, 0.0, 1.0, 1.0]) / np.sqrt(2), "pos": np.array([1.0, -1.0, 0.0, 0.0]) / np.sqrt(2)}
SIGMA_Q = 0.004
TAU_E = 0.150                                    # Exp 1 "low" gain
BUDGETS = [50, 100, 200, 400]
T0 = 10                                          # analysis start; >= largest IV lag considered (8)


def cells():
    return [(tau, g) for g in GS for tau in TAUS]


def make_loop():
    P, Q, Qf = lin.plant_matrices()
    K = lin.default_K(P, Q)
    return lin.LinearLoop(P, Q, Qf, K, lin.observer_gain(P, np.eye(4), TAU_E))


def gen(loop, N, tau, g, key, with_probes=True):
    kp, kq = jax.random.split(key)
    dirs = np.arange(N) % lin.N_DIRS
    z0 = lin.reach_starts()[dirs]
    p = PROBE_SCALE * jax.random.normal(kp, (N, T, 4)) if with_probes else jnp.zeros((N, T, 4))
    q = lin.ar1_drive(kq, N, T, 1, tau, SIGMA_Q)
    out = lin.simulate(loop, z0, z0, p, q_drive=q, G=GS[g][:, None])
    return dirs, p, out


def prep(dirs, p, out, train=None):
    dh = reg.center(out["h"], dirs, train)
    ds = reg.center(out["s"], dirs, train)
    return dh, ds


def fit_methods(dirs, p, out, hp, methods):
    dh, ds = prep(dirs, p, out)
    res = {}
    Y, X, Z = reg.stack_samples(dh, ds, p, T0, T - 1, hp["iv_lag"])
    if "OLS" in methods:
        res["OLS"] = tuple(map(np.asarray, reg.split(reg.ols(X, Y), 4)))
    if "IV" in methods:
        res["IV"] = tuple(map(np.asarray, reg.split(reg.iv_2sls(X, Y, Z), 4)))
        res["cc"] = np.asarray(reg.canonical_correlations(X, Z))
    if "PBSID" in methods:
        m = pbsid.pbsid_opt(np.asarray(dh[:, :-1]), np.asarray(ds), p=hp["pbsid_p"], order=hp["pbsid_order"])
        A, B = pbsid.to_recorded(m)
        res["PBSID"] = (A, B) if hp["pbsid_order"] == 4 else (None, None)
        res["PBSID_model"] = m
    if "InputDSA" in methods:
        m = dsa_adapter.fit_subspace_dmdc(np.asarray(dh), np.asarray(ds), hp["dsa_nd"], hp["dsa_rank"])
        res["InputDSA"] = (m["A_y"], m["B_y"]) if hp["dsa_rank"] == 4 else (None, None)
        res["InputDSA_model"] = m
    if "ResDyn" in methods:
        r = resdyn.fit(np.asarray(out["h"]), dirs, np.ones(len(dirs), bool), fixed=hp["resdyn"])
        res["ResDyn"] = (r["A"][T0:].mean(0), None)
    return res


def select_hparams(loop, tau, g, key):
    """Validation-only choices (independent seed, 400 trials, 75/25 split by trial)."""
    N = BUDGETS[-1]
    dirs, p, out = gen(loop, N, tau, g, key)
    tr = np.arange(N) < int(0.75 * N)
    dh, ds = prep(dirs, p, out, tr)
    hp = {}
    best = None
    for lag in (1, 2, 3, 5, 8):
        Y, X, Z = reg.stack_samples(dh[tr], ds[tr], p[tr], T0 + 2, T - 1, lag)
        A, B = reg.split(reg.iv_2sls(X, Y, Z), 4)
        Yv, Xv, _ = reg.stack_samples(dh[~tr], ds[~tr], None, T0 + 2, T - 1, 0)
        # IV is scored by validation error of the probe-driven component (instrument projection)
        _, _, Zv = reg.stack_samples(dh[~tr], ds[~tr], p[~tr], T0 + 2, T - 1, lag)
        Zf = Zv.reshape(-1, Zv.shape[-1]); Qz, _ = jnp.linalg.qr(Zf)
        resid = (Yv - Xv @ jnp.concatenate([A, B], 1).T).reshape(-1, 4)
        err = float(jnp.mean((Qz @ (Qz.T @ resid)) ** 2))
        if best is None or err < best[1]:
            best = (lag, err)
    hp["iv_lag"] = best[0]
    best = None
    for pp in (5, 10, 20):
        for order in (4, 5, 6, 8):
            m = pbsid.pbsid_opt(np.asarray(dh[tr, :-1]), np.asarray(ds[tr]), p=pp, order=order)
            e = pbsid.one_step_error(m, np.asarray(dh[~tr, :-1]), np.asarray(ds[~tr]))
            if best is None or e < best[2]:
                best = (pp, order, e)
    hp["pbsid_p"], hp["pbsid_order"] = best[0], best[1]
    best = None
    for nd in (1, 2, 4):
        for rk in (4, 5, 6, 8):
            try:
                m = dsa_adapter.fit_subspace_dmdc(np.asarray(dh[tr]), np.asarray(ds[tr]), nd, rk)
            except Exception as e:  # noqa: BLE001
                print("subspace fail", nd, rk, e); continue
            pr = dsa_adapter.predict_latent(m, np.asarray(dh[~tr, 0]), np.asarray(ds[~tr]))
            # one-step error via latent propagation from projected states (no filtering)
            Cp = np.linalg.pinv(m["C"])
            x = np.asarray(dh[~tr, :-1]) @ Cp.T
            one = (x @ m["A"].T + np.asarray(ds[~tr]) @ m["B"].T) @ m["C"].T
            e = float(np.mean((one[:, T0:] - np.asarray(dh[~tr, 1 + T0:])) ** 2))
            if best is None or e < best[2]:
                best = (nd, rk, e)
    hp["dsa_nd"], hp["dsa_rank"] = best[0], best[1]
    r = resdyn.fit(np.asarray(out["h"]), dirs, tr, lags=(1, 2, 3, 4, 5), dims=[1, 2, 3, 4])
    hp["resdyn"] = {k: (int(r[k]) if k != "alpha" else float(r[k])) for k in ("r", "d", "l", "alpha")}
    return hp


def irf_err(A, B, A0, B0, L=30):
    """Relative error of the open-loop sensory-to-neural impulse response sum_k ||A^k B - A0^k B0||."""
    num = den = 0.0
    M, M0 = B.copy(), B0.copy()
    for _ in range(L):
        num += np.sum((M - M0) ** 2); den += np.sum(M0 ** 2)
        M, M0 = A @ M, A0 @ M0
    return float(np.sqrt(num / den))


def held_out(loop, tau, g, key, fits, latent=None):
    """Paired simulations (same q realization with/without perturbation): incremental neural and hand
    responses to cursor displacements and force pulses; compare with closed-loop predictions."""
    N = 8
    ang = 2 * np.pi * np.arange(N) / N
    kq = jax.random.fold_in(key, 1)
    q = lin.ar1_drive(kq, N, T, 1, tau, SIGMA_Q)
    z0 = lin.reach_starts()[np.zeros(N, int)]
    zero = jnp.zeros((N, T, 4))
    base = lin.simulate(loop, z0, z0, zero, q_drive=q, G=GS[g][:, None])
    f = np.zeros((N, T, 2)); f[:, 10:15] = 5.0 * np.stack([np.cos(ang), np.sin(ang)], 1)[:, None]
    c = np.zeros((N, T, 4)); c[:, 25:35, :2] = 0.01 * np.stack([np.cos(ang), np.sin(ang)], 1)[:, None]
    out = {}
    for kind, kw, pk in (("force", {"f": jnp.asarray(f)}, {"f": f}), ("cursor", {"cursor": jnp.asarray(c)}, {"c": c})):
        pert = lin.simulate(loop, z0, z0, zero, q_drive=q, G=GS[g][:, None], **kw)
        true = {k: np.asarray(pert[k] - base[k]) for k in ("h", "z", "u")}
        out[kind] = {}
        for meth, (A, B) in fits.items():
            C_out = None
            if (A is None or B is None) and latent and latent.get(meth) is not None:
                m = latent[meth]                      # latent-state model: deterministic part (A, B, C)
                A, B, C_out = m["A"], m["B"], m["C"]
            elif A is None or B is None:
                continue
            pr = ev.closed_loop_predict(A, B, -loop.K, loop.P, loop.Q, loop.Qf, np.eye(4), T, C_out=C_out, **pk)
            sl = slice(0, 61)
            out[kind][meth] = {"h": float(ev.nrmse(pr["h"][:, sl], true["h"][:, sl])),
                               "hand": float(ev.nrmse(pr["x"][:, sl, :2], true["z"][:, sl, :2]))}
    return out


def run_cell(ci, reps):
    tau, g = cells()[ci]
    loop = make_loop()
    t0 = time.time()
    key = jax.random.PRNGKey(3000 + ci)
    hp = select_hparams(loop, tau, g, jax.random.fold_in(key, 99_999))
    print(f"cell {ci} tau={tau} g={g} hp={hp} ({time.time()-t0:.0f}s)", flush=True)
    # variance bookkeeping: neural variance with vs without drive (doc 6.2)
    _, _, o_nodrive = gen(loop, 200, tau, g, jax.random.fold_in(key, 5), with_probes=True)
    rows = []
    A_true, B_true = loop.A, loop.B
    tau_true = ev.dominant_timescale(A_true, lin.CTRL_DT)
    heavy = {"ResDyn", "InputDSA", "PBSID"}
    for N in BUDGETS:
        for rep in range(reps):
            dirs, p, out = gen(loop, N, tau, g, jax.random.fold_in(jax.random.fold_in(key, N), rep))
            methods = ["OLS", "IV"] + ([m for m in heavy] if rep < max(5, reps // 2) else [])
            res = fit_methods(dirs, p, out, hp, methods)
            row = {"N": N, "rep": rep, "cc_min": float(res["cc"][-1])}
            for meth in ("PBSID", "InputDSA"):
                if f"{meth}_model" in res:
                    mA = res[f"{meth}_model"]["A"]
                    row[f"{meth}_latent_tau_s"] = ev.dominant_timescale(mA, lin.CTRL_DT)
                    row[f"{meth}_order"] = int(mA.shape[0])
            for meth in ("OLS", "IV", "PBSID", "InputDSA", "ResDyn"):
                if meth not in res:
                    continue
                A, B = res[meth]
                if A is None:
                    row[f"{meth}_A_err"] = None
                    continue
                row[f"{meth}_A_err"] = ev.rel_fro(A, A_true)
                row[f"{meth}_B_err"] = ev.rel_fro(B, B_true) if B is not None else None
                row[f"{meth}_tau_s"] = ev.dominant_timescale(A, lin.CTRL_DT)
                row[f"{meth}_rho"] = float(np.abs(np.linalg.eigvals(A)).max())
                # response-level score independent of coordinates: probe-to-neural impulse response error
                row[f"{meth}_irf_err"] = irf_err(A, B, A_true, B_true) if B is not None else None
            rows.append(row)
        print(f"  N={N} done ({time.time()-t0:.0f}s)", flush=True)
    # held-out predictions with the largest-budget rep-0 fits
    dirs, p, out = gen(loop, BUDGETS[-1], tau, g, jax.random.fold_in(key, 4242))
    res = fit_methods(dirs, p, out, hp, ["OLS", "IV", "PBSID", "InputDSA"])
    fits = {m: res[m] for m in ("OLS", "IV", "PBSID", "InputDSA") if m in res}
    fits["truth"] = (A_true, B_true)
    latent = {"PBSID": res.get("PBSID_model"), "InputDSA": res.get("InputDSA_model")}
    ho = held_out(loop, tau, g, jax.random.fold_in(key, 7), fits, latent)
    summ = {"tau": tau, "g": g, "hp": hp, "tau_true_s": tau_true, "rho_true": float(np.abs(np.linalg.eigvals(A_true)).max()),
            "h_var_with_drive": float(np.var(np.asarray(out["h"]))), "rows": rows, "held_out": ho,
            "runtime_s": time.time() - t0}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"cell_{ci:02d}.json").write_text(json.dumps(summ, indent=1, default=float))
    print(f"cell {ci} done {summ['runtime_s']:.0f}s")


def aggregate():
    cs = [json.loads(p.read_text()) for p in sorted(OUT.glob("cell_*.json"))]
    (OUT / "summary.json").write_text(json.dumps({"cells": cs, "taus": TAUS, "budgets": BUDGETS, "G": list(GS),
                                                  "sigma_q": SIGMA_Q, "tau_e": TAU_E}, indent=1))
    print(f"aggregated {len(cs)} cells")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", type=int)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        aggregate()
    else:
        run_cell(a.cell, a.reps)
