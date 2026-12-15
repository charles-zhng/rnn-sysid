"""Experiment 1 (point mass, exact construction; doc section 4.2-4.3).

Two linear observer-controllers with identical internal model and movement gain K but different
sensory-correction gains generate identical nominal reaches; independent sensory probes resolve
their (A, B). Outputs results/exp1_pointmass/{summary.json, traces.npz}.

Run: python experiments/exp1_pointmass.py [--reps 20] [--n-trials 400]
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

OUT = Path(__file__).resolve().parents[1] / "results" / "exp1_pointmass"
T = 100                                   # 1 s reach + hold at 10 ms
PROBE_SCALE = np.array([0.01, 0.01, 0.05, 0.05])   # 1 cm, 5 cm/s
AMPS = [0.25, 0.5, 1.0, 2.0]
GAINS = {"low": 0.150, "high": 0.020, "weak1s": 1.0, "weak10s": 10.0}   # estimation-error tau (s)
LAGS = [1, 2, 3, 5]
T0 = 5                                    # first analyzed step (leaves probe history)
EPS_STD = 2e-4                            # white neural noise for the noisy condition (state units)
NOISE_CONDS = {"noiseless": (0.0, [1.0]), "noisy": (EPS_STD, AMPS)}


def build_loops():
    P, Q, Qf = lin.plant_matrices()
    K = lin.default_K(P, Q)
    loops = {g: lin.LinearLoop(P, Q, Qf, K, lin.observer_gain(P, np.eye(4), tau)) for g, tau in GAINS.items()}
    return P, Q, Qf, K, loops


def error_half_life(loop):
    """Measured half-life (s) of the estimation error e = h - z under the closed loop."""
    E = loop.Pc - loop.L @ loop.C
    e = np.ones(4)
    for k in range(1, 5000):
        e = E @ e
        if np.linalg.norm(e) < 0.5 * 2.0:
            return k * lin.CTRL_DT
    return np.inf


def trial_conditions(n_trials, rng):
    dirs = np.arange(n_trials) % lin.N_DIRS
    return dirs, lin.reach_starts()[dirs]


def simulate_probed(loop, n_trials, amp, key, eps_std=0.0):
    dirs, z0 = trial_conditions(n_trials, None)
    kp, ke = jax.random.split(key)
    p = amp * PROBE_SCALE * jax.random.normal(kp, (n_trials, T, 4))
    eps = eps_std * jax.random.normal(ke, (n_trials, T, 4))
    out = lin.simulate(loop, z0, z0, p, eps=eps)
    return dirs, p, out


def fit_all(dirs, p, out, lags, dsa_cfg=None, train=None):
    """Fit OLS, IV, InputDSA (SubspaceDMDc) and autonomous DMD on centered deviations."""
    train = np.ones(len(dirs), bool) if train is None else train
    dh = reg.center(out["h"], dirs, train)
    ds = reg.center(out["s"], dirs, train)
    sel = np.where(train)[0]
    Y, X, Z = reg.stack_samples(dh[sel], ds[sel], p[sel], T0, T - 1, lags)
    n = 4
    res = {}
    A, B = reg.split(reg.ols(X, Y), n); res["OLS"] = (np.asarray(A), np.asarray(B))
    A, B = reg.split(reg.iv_2sls(X, Y, Z), n); res["IV"] = (np.asarray(A), np.asarray(B))
    res["cc"] = np.asarray(reg.canonical_correlations(X, Z))
    if dsa_cfg is not None:
        m = dsa_adapter.fit_subspace_dmdc(np.asarray(dh[sel]), np.asarray(ds[sel]), **dsa_cfg)
        res["InputDSA"] = (m["A_y"], m["B_y"])
        d = dsa_adapter.fit_dmd(np.asarray(dh[sel]), n_delays=1, rank=None)
        res["DMD"] = (d["A_y"], None)
    return res


def readout_fit(out, dirs):
    """Readout R (u = R h) regressed from recorded commands (u_t on h_t)."""
    dh = reg.center(out["h"], dirs)[:, :-1].reshape(-1, 4)
    du = reg.center(out["u"], dirs).reshape(-1, 2)
    return np.asarray(jnp.linalg.lstsq(dh, du)[0].T)


def interventions(loop, P, Q, Qf):
    """Held-out tests: 8 force-pulse directions (5 N, 50 ms at t=10) and 8 cursor displacements
    (1 cm, 100 ms at t=25), all from the direction-0 reach; plus a neural stimulation with sensory
    replay (feedback replay; doc 4.3 step 6). Returns true deviation responses."""
    dirs8 = np.arange(8)
    ang = 2 * np.pi * dirs8 / 8
    z0 = np.repeat(lin.reach_starts()[:1], 8, 0)
    zero_p = jnp.zeros((8, T, 4))
    nom = lin.simulate(loop, z0, z0, zero_p)
    f = np.zeros((8, T, 2)); f[:, 10:15] = 5.0 * np.stack([np.cos(ang), np.sin(ang)], 1)[:, None]
    c = np.zeros((8, T, 4)); c[:, 25:35, :2] = 0.01 * np.stack([np.cos(ang), np.sin(ang)], 1)[:, None]
    fp = lin.simulate(loop, z0, z0, zero_p, f=jnp.asarray(f))
    cu = lin.simulate(loop, z0, z0, zero_p, cursor=jnp.asarray(c))
    # feedback replay: stimulate h along each state axis at t=20 (2 cm / 10 cm/s equiv), sensory replayed
    stim = np.zeros((8, T, 4)); stim[np.arange(8), 20, np.arange(8) % 4] = np.where(np.arange(8) < 4, 1, -1) * np.array([0.02, 0.02, 0.1, 0.1] * 2)
    eps = jnp.asarray(stim)
    nom_s = nom["s"]
    rp = lin.simulate(loop, z0, z0, zero_p, eps=eps, replay_s=nom_s)
    intact = lin.simulate(loop, z0, z0, zero_p, eps=eps)
    d = lambda o: {k: np.asarray(o[k] - nom[k]) for k in ("h", "z", "u")}
    return {"force": (f, d(fp)), "cursor": (c, d(cu)), "replay": (stim, d(rp)), "intact_stim": (stim, d(intact)),
            "nominal": {k: np.asarray(v) for k, v in nom.items()}}


def predict_interventions(A, B, R, P, Q, Qf, tests):
    C = np.eye(4)
    out = {}
    f, _ = tests["force"]
    out["force"] = ev.closed_loop_predict(A, B, R, P, Q, Qf, C, T, f=f)
    c, _ = tests["cursor"]
    out["cursor"] = ev.closed_loop_predict(A, B, R, P, Q, Qf, C, T, c=c)
    stim, _ = tests["replay"]
    out["replay"] = ev.closed_loop_predict(A, B, R, P, Q, Qf, C, T, stim=stim, replay_s=True)
    return out


def score_predictions(pred, tests, horizon=60):
    sc = {}
    for kind in ("force", "cursor", "replay"):
        true = tests[kind][1]
        p = pred[kind]
        sl = slice(0, horizon + 1)
        sc[kind] = {"h": float(ev.nrmse(p["h"][:, sl], true["h"][:, sl])),
                    "u": float(ev.nrmse(p["u"][:, :horizon], true["u"][:, :horizon])),
                    "hand": float(ev.nrmse(p["x"][:, sl, :2], true["z"][:, sl, :2]))}
    return sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--n-trials", type=int, default=400)
    ap.add_argument("--no-dsa", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    P, Q, Qf, K, loops = build_loops()
    summary = {"config": {"T": T, "probe_scale": PROBE_SCALE.tolist(), "amps": AMPS, "gains_tau_s": GAINS,
                          "n_trials": args.n_trials, "reps": args.reps, "K": K.tolist(),
                          "ctrl_dt": lin.CTRL_DT, "devices": [str(d) for d in jax.devices()]}}
    summary["gains"] = {g: {"tau_e_s": GAINS[g], "half_life_s": error_half_life(lp),
                            "L_norm": float(np.linalg.norm(lp.L)), "A": lp.A.tolist(), "B": lp.B.tolist()}
                        for g, lp in loops.items()}

    # --- 1. Nominal matching -------------------------------------------------------------
    z0 = lin.reach_starts()
    nom = {g: lin.simulate(loops[g], z0, z0, jnp.zeros((8, T, 4))) for g in ("low", "high")}
    diffs = {k: float(jnp.max(jnp.abs(nom["low"][k] - nom["high"][k]))) for k in ("h", "z", "u")}
    summary["nominal_match_maxabs"] = diffs
    summary["max_abs_ctrl"] = float(jnp.max(jnp.abs(nom["low"]["u"])))
    np.savez_compressed(OUT / "nominal.npz", **{f"{g}_{k}": np.asarray(v) for g in nom for k, v in nom[g].items()})

    # --- 2. Nominal fit: rank deficiency and the family of exact fits ---------------------
    dirs = np.arange(8)
    nfit = {}
    for g in ("low", "high"):
        o = nom[g]
        Y, X, _ = reg.stack_samples(o["h"], o["s"], None, 0, T - 1, 0)
        sv = np.asarray(reg.regressor_singular_values(X))
        A, B = map(np.asarray, reg.split(reg.ols(X, Y), 4))
        nfit[g] = {"sv": sv.tolist(), "rank": int((sv > 1e-9).sum()),
                   "A_err": ev.rel_fro(A, loops[g].A), "B_err": ev.rel_fro(B, loops[g].B), "A_hat": A.tolist(),
                   "B_hat": B.tolist(), "A_plus_BC_err": ev.rel_fro(A + B, P - Q @ K)}
    summary["nominal_fit"] = nfit
    # family: any B' gives an exact nominal fit with A' = (P - QK) - B' C. Parametrize B' by the
    # observer error time constant and record the cursor response each member predicts.
    fam = []
    tests_hi = interventions(loops["high"], P, Q, Qf)
    for tau in np.geomspace(0.01, 10.0, 25):
        Bf = lin.observer_gain(P, np.eye(4), tau)
        Af = P - Q @ K - Bf
        pr = predict_interventions(Af, Bf, -K, P, Q, Qf, tests_hi)
        fam.append({"tau_e_s": float(tau), "B_norm": float(np.linalg.norm(Bf)),
                    "nominal_resid": float(np.abs((Af + Bf) - (P - Q @ K)).max()),
                    "cursor_peak_hand_cm": float(100 * np.abs(pr["cursor"]["x"][0, :, 0]).max()),
                    "cursor_hand_x": (100 * pr["cursor"]["x"][0, :61, 0]).tolist()})
    summary["nominal_family"] = fam

    # --- 3. Probed identification: amplitude sweep x gains x reps --------------------------
    key = jax.random.PRNGKey(0)
    dsa_cfg = None if args.no_dsa else {"n_delays": 1, "rank": 4, "device": "cuda"}
    # validation choice of IV lag and InputDSA order (rep 0, amp 1, high gain, separate seed)
    kv = jax.random.PRNGKey(10_000)
    dv, pv, ov = simulate_probed(loops["high"], args.n_trials, 1.0, kv, EPS_STD)
    tr = np.arange(args.n_trials) < int(0.75 * args.n_trials)
    best = None
    for lg in LAGS:
        r = fit_all(dv, pv, ov, lg, None, tr)
        A, B = r["IV"]
        dh = reg.center(ov["h"], dv, tr); ds = reg.center(ov["s"], dv, tr)
        Yv, Xv, _ = reg.stack_samples(dh[~tr], ds[~tr], None, T0, T - 1, 0)
        err = float(jnp.mean((Yv - Xv @ jnp.concatenate([A, B], 1).T) ** 2))
        if best is None or err < best[1]:
            best = (lg, err)
    lag = best[0]
    if dsa_cfg is not None:
        bestd = None
        for nd in (1, 2, 3):
            for rk in (4, 6, 8):
                try:
                    m = dsa_adapter.fit_subspace_dmdc(np.asarray(reg.center(ov["h"], dv, tr)[tr]),
                                                      np.asarray(reg.center(ov["s"], dv, tr)[tr]), nd, rk, "cuda")
                except Exception as e:      # noqa: BLE001  (record and skip invalid configs)
                    print("subspace dmdc fail", nd, rk, e)
                    continue
                dh = np.asarray(reg.center(ov["h"], dv, tr))[~tr]; ds = np.asarray(reg.center(ov["s"], dv, tr))[~tr]
                pred = dh[:, :-1] @ m["A_y"].T + ds @ m["B_y"].T
                err = float(np.mean((pred[:, T0:] - dh[:, 1 + T0:]) ** 2))
                if bestd is None or err < bestd[2]:
                    bestd = (nd, rk, err)
        dsa_cfg = {"n_delays": bestd[0], "rank": bestd[1], "device": "cuda"}
    summary["selected"] = {"iv_lag": lag, "inputdsa": dsa_cfg}
    print("selected", summary["selected"], flush=True)

    rows = []
    fits_store = {}
    for cond, (eps_std, amps) in NOISE_CONDS.items():
      for g, loop in loops.items():
        for amp in amps:
            for rep in range(args.reps if cond == "noisy" else 1):
                k = jax.random.fold_in(jax.random.fold_in(key, rep), int(amp * 100))
                d, p, o = simulate_probed(loop, args.n_trials, amp, k, eps_std)   # same probes for all gains
                r = fit_all(d, p, o, lag, dsa_cfg if rep < 5 else None)
                row = {"cond": cond, "gain": g, "amp": amp, "rep": rep, "cc_min": float(r["cc"][-1]), "cc": r["cc"].tolist(),
                       "max_abs_ctrl": float(jnp.max(jnp.abs(o["u"])))}
                for meth in ("OLS", "IV", "InputDSA", "DMD"):
                    if meth not in r:
                        continue
                    A, B = r[meth]
                    row[f"{meth}_A_err"] = ev.rel_fro(A, loop.A)
                    row[f"{meth}_B_err"] = ev.rel_fro(B, loop.B) if B is not None else None
                    if rep == 0 and cond == "noisy":
                        fits_store[(g, amp, meth)] = (A, B)
                rows.append(row)
            print(f"[{time.time()-t_start:.0f}s] {cond} gain={g} amp={amp} done", flush=True)
    summary["probed"] = rows

    # --- 4. Held-out interventions + feedback replay ---------------------------------------
    inter = {}
    trace_dump = {}
    for g in ("low", "high"):
        loop = loops[g]
        tests = interventions(loop, P, Q, Qf)
        d, p, o = simulate_probed(loop, args.n_trials, 1.0, jax.random.PRNGKey(777), EPS_STD)
        R = readout_fit(o, d)
        models = {"truth": (loop.A, loop.B)}
        for meth in ("OLS", "IV", "InputDSA"):
            if (g, 1.0, meth) in fits_store:
                models[meth] = fits_store[(g, 1.0, meth)]
        # nominal-only (min-norm) fit is identical for both gains
        models["nominal-only"] = (np.asarray(nfit[g]["A_hat"]), np.asarray(nfit[g]["B_hat"]))
        inter[g] = {}
        for mname, (A, B) in models.items():
            pr = predict_interventions(np.asarray(A), np.asarray(B), R, P, Q, Qf, tests)
            inter[g][mname] = score_predictions(pr, tests)
            if mname in ("truth", "IV", "nominal-only"):
                for kind in ("force", "cursor", "replay"):
                    trace_dump[f"{g}_{mname}_{kind}_h"] = pr[kind]["h"][:, :61]
                    trace_dump[f"{g}_{mname}_{kind}_hand"] = pr[kind]["x"][:, :61, :2]
        for kind in ("force", "cursor", "replay", "intact_stim"):
            trace_dump[f"{g}_true_{kind}_h"] = tests[kind][1]["h"][:, :61]
            trace_dump[f"{g}_true_{kind}_hand"] = tests[kind][1]["z"][:, :61, :2]
            trace_dump[f"{g}_true_{kind}_u"] = tests[kind][1]["u"][:, :60]
    summary["interventions"] = inter
    np.savez_compressed(OUT / "intervention_traces.npz", **trace_dump)
    summary["runtime_s"] = time.time() - t_start
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print("done", summary["runtime_s"])


if __name__ == "__main__":
    main()
