"""Experiment 3, arm (doc section 6.4 step 6): persistent upstream drive into a trained GRU controller
held at its post-reach equilibrium.

h_{t+1} = F(h_t, s_t) + G q_t, q AR(1) with fixed variance sigma^2 and correlation time tau.
Two drive alignments: a random unit direction and the leading left singular vector of B* (the
sensory-input direction). Per (tau, G): trial-budget sweep x replicates with OLS and IV; the
expensive baselines (PBSID, residual dynamics, InputDSA) at representative cells only.
References: A*, B* at the equilibrium AND the mean Jacobian over the visited states (drive moves
the operating point; a shift of the fitted A that tracks the visited-state Jacobian is not
estimator bias). Held-out: paired simulations (same q realization) with/without a force pulse.
Writes results/exp3_arm/gru{size}_s{seed}_g{gi}_tau{ti}.json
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
from rnn_sysid.estimators import dsa_adapter, pbsid, resdyn

OUT = Path(__file__).resolve().parents[1] / "results" / "exp3_arm"
TAUS = [0.0, 0.05, 0.2, 0.5]
SIGMA_Q = 0.02
T_ID = 200
T0 = 70
BUDGETS = [250, 500, 1000, 2000]
REPS = 5
HEAVY_TAUS = (0.0, 0.2)


def lag_for(n):
    return int(np.ceil((n + arm.M_SENS) / arm.M_SENS)) + 6


def setup(size, seed, g, tau, amp=0.1, regime="base"):
    """Controller at its hold equilibrium, drive direction G, data generator and visited-state truth.
    Returns dict(sys, n, y_eq, ops, ref, G, gen, A_vis, B_vis, visited_vs_star, eq_resid)."""
    sys_ = armexp.ArmSystem.load(size, regime, seed)
    n = sys_.n
    T_nom = 400
    nom = jax.jit(arm.make_rollout(sys_.ctrl, sys_.env, T_nom))(jax.random.PRNGKey(0), sys_.spec(T_nom))
    y0 = np.concatenate([np.asarray(nom["h"][-1]), np.asarray(nom["x"][-1])])
    y_eq, resid, _ = armexp.solve_equilibrium(sys_, y0)
    ops = armexp.local_operators(sys_, y_eq)
    A_star, B_star = ops["A"], ops["B"]
    ref = (y_eq[:n].astype(np.float64), ops["obs_eq"][arm.SENS].astype(np.float64))
    rng = np.random.default_rng(seed)
    G = rng.normal(size=n) if g == 0 else np.linalg.svd(B_star)[0][:, 0]
    G = (G / np.linalg.norm(G))[:, None]

    def gen(N, key, force=None):
        kp, kq = jax.random.split(key)
        p = amp * jnp.asarray(arm.PROBE_SCALE) * jax.random.normal(kp, (N, T_ID, arm.M_SENS))
        from rnn_sysid.linear import ar1_drive
        q = jnp.asarray(ar1_drive(kq, N, T_ID, 1, tau, SIGMA_Q), jnp.float32)
        kw = dict(h0=jnp.broadcast_to(jnp.asarray(y_eq[:n]), (N, n)), x0=jnp.broadcast_to(jnp.asarray(y_eq[n:]), (N, len(y_eq) - n)),
                  use_x0=jnp.ones(N, bool), t0=jnp.full(N, armexp.HOLD_T0, jnp.int32), p=p, q=q,
                  G=jnp.broadcast_to(jnp.asarray(G, jnp.float32), (N, n, 1)))
        if force is not None:
            kw["force"] = force
        o = armexp.run_batches(sys_, T_ID, armexp.broadcast_spec(sys_, T_ID, N, **kw), jax.random.split(key, N))
        return np.asarray(p), o

    # reference Jacobians at the visited states (largest budget, validation seed)
    p, o = gen(512, jax.random.PRNGKey(99))
    obs_in = o["obs"].copy(); obs_in[..., arm.SENS] += p
    A_vis, B_vis, _ = armexp.true_window_jacobians(sys_, o["h"], obs_in, T0, T_ID - 1, max_trials=128)
    vvs = {"A": ev.rel_fro(A_vis, A_star), "B": ev.rel_fro(B_vis, B_star),
           "h_dev_rms": float(np.sqrt(np.mean((o["h"][:, T0:] - y_eq[:n]) ** 2)))}
    return {"sys": sys_, "n": n, "y_eq": y_eq, "ops": ops, "ref": ref, "G": G, "gen": gen, "A_vis": A_vis,
            "B_vis": B_vis, "visited_vs_star": vvs, "eq_resid": resid}


def pulse_test(S, force_mag=1.0, Np=8):
    """Held-out paired force pulses (same q realization): forces and true incremental responses."""
    ang = 2 * np.pi * np.arange(Np) / Np
    f = np.zeros((Np, T_ID, 2)); f[:, 100:105] = force_mag * np.stack([np.cos(ang), np.sin(ang)], 1)[:, None]
    key = jax.random.PRNGKey(4242)
    _, base = S["gen"](Np, key)
    _, pert = S["gen"](Np, key, force=jnp.asarray(f))
    return f, pert["h"] - base["h"], pert["finger"] - base["finger"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--g", type=int, required=True, help="0 random direction, 1 sensory-input direction")
    ap.add_argument("--tau-index", type=int, required=True)
    ap.add_argument("--amp", type=float, default=0.1)
    ap.add_argument("--reps", type=int, default=REPS)
    args = ap.parse_args()
    tau = TAUS[args.tau_index]
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"gru{args.size}_s{args.seed}_g{args.g}_tau{args.tau_index}"
    t_start = time.time()
    log = lambda m: print(f"[{time.time()-t_start:6.0f}s] {m}", flush=True)
    S = setup(args.size, args.seed, args.g, tau, args.amp)
    n, ops, ref, gen = S["n"], S["ops"], S["ref"], S["gen"]
    A_star, B_star, A_vis, B_vis = ops["A"], ops["B"], S["A_vis"], S["B_vis"]
    lag = lag_for(n)
    summ = {"size": args.size, "seed": args.seed, "g": args.g, "tau": tau, "sigma_q": SIGMA_Q, "iv_lag": lag,
            "eq_resid": S["eq_resid"], "A_star_rho": float(np.abs(np.linalg.eigvals(A_star)).max()),
            "tau_star_s": ev.dominant_timescale(A_star, 0.01), "visited_vs_star": S["visited_vs_star"]}
    log(f"visited-state Jacobian shift: {summ['visited_vs_star']}")

    rows = []
    for N in BUDGETS:
        for rep in range(args.reps):
            p, o = gen(N, jax.random.fold_in(jax.random.PRNGKey(N), rep))
            groups = np.zeros(N, int)
            r = armexp.window_fit(o["h"], o["s"], p, groups, T0, T_ID - 1, lag, center_ref=ref)
            row = {"N": N, "rep": rep, "cc_min": float(r["cc"][-1]), "cc_sub_min": float(r["cc_sub"][-1]),
                   "excited_dims": int(r["Vk"].shape[1])}
            for meth in ("OLS", "IV", "OLS_sub", "IV_sub"):
                A, B = r[meth]
                row[f"{meth}_A_err_star"] = ev.rel_fro(A, A_star); row[f"{meth}_A_err_vis"] = ev.rel_fro(A, A_vis)
                row[f"{meth}_A_sub_err_vis"] = armexp.subspace_err(A, A_vis, r["Vk"])
                row[f"{meth}_B_err_vis"] = ev.rel_fro(B, B_vis)
                row[f"{meth}_irf_err_vis"] = armexp.irf_err(A, B, A_vis, B_vis)
                row[f"{meth}_tau_s"] = ev.dominant_timescale(A, 0.01)
                if meth.endswith("_sub"):     # timescale within the identifiable subspace, vs projected truth
                    Vk = r["Vk"]
                    row[f"{meth}_tau_sub_s"] = ev.dominant_timescale(Vk.T @ A @ Vk, 0.01)
                    row["true_tau_sub_s"] = ev.dominant_timescale(Vk.T @ A_vis @ Vk, 0.01)
            if tau in HEAVY_TAUS and N == BUDGETS[-1] and rep == 0:
                dh = o["h"].astype(np.float64) - ref[0]; ds = o["s"].astype(np.float64) - ref[1]
                try:
                    m = pbsid.pbsid_opt(dh[:, T0:-1], ds[:, T0:], p=5, order=int(r["Vk"].shape[1]) + 1)
                    Ay, By = pbsid.to_recorded(m)
                    row["PBSID_A_err_vis"] = ev.rel_fro(Ay, A_vis); row["PBSID_B_err_vis"] = ev.rel_fro(By, B_vis)
                    row["PBSID_tau_s"] = ev.dominant_timescale(Ay, 0.01)
                except Exception as e:  # noqa: BLE001
                    row["PBSID_error"] = repr(e)
                try:
                    md = dsa_adapter.fit_subspace_dmdc(dh[:, T0:], ds[:, T0:], n_delays=1, rank=int(r["Vk"].shape[1]))
                    row["InputDSA_A_err_vis"] = ev.rel_fro(md["A_y"], A_vis); row["InputDSA_B_err_vis"] = ev.rel_fro(md["B_y"], B_vis)
                    row["InputDSA_tau_s"] = ev.dominant_timescale(md["A_y"], 0.01)
                except Exception as e:  # noqa: BLE001
                    row["InputDSA_error"] = repr(e)
                try:
                    dims = [d for d in (4, 8, 16, 32, 64) if d <= n]
                    rd = resdyn.fit(o["h"][:, T0:].astype(np.float64), groups, np.ones(N, bool), dims=dims, lags=(1, 2, 3))
                    Ar = rd["A"].mean(0)
                    row["ResDyn_A_err_vis"] = ev.rel_fro(Ar, A_vis); row["ResDyn_tau_s"] = ev.dominant_timescale(Ar, 0.01)
                    row["ResDyn_hp"] = {k: rd[k] for k in ("d", "l", "r", "alpha")}
                except Exception as e:  # noqa: BLE001
                    row["ResDyn_error"] = repr(e)
            rows.append(row)
        log(f"N={N}: last row {rows[-1]}")
    summ["rows"] = rows

    # held-out paired force pulses (same q realization), predicted with the largest-budget fits
    f, true_h, true_hand = pulse_test(S)
    p, o = gen(BUDGETS[-1], jax.random.PRNGKey(31337))
    r = armexp.window_fit(o["h"], o["s"], p, np.zeros(BUDGETS[-1], int), T0, T_ID - 1, lag, center_ref=ref)
    ho = {}
    R_sub = armexp.readout_fit(o["h"], o["u"], T0, T_ID - 1, ref[0], ops["u_eq"], r["Vk"])
    for meth, (A, B) in [(m_, r[m_]) for m_ in ("OLS_sub", "IV_sub")] + [("truth_star", (A_star, B_star))]:
        R = ops["R"] if meth == "truth_star" else R_sub
        pr = ev.closed_loop_predict(A, B, R, ops["Px"], ops["Pu"], ops["Pf"], ops["S"], T_ID, f=f, readout_lag=1)
        hand = -(pr["x"] @ ops["S"].T)[..., 4:6]
        sl = slice(100, 140)
        ho[meth] = {"h": float(ev.nrmse(pr["h"][:, sl], true_h[:, sl])), "hand": float(ev.nrmse(hand[:, sl], true_hand[:, sl]))}
    summ["held_out_pulse"] = ho
    summ["runtime_s"] = time.time() - t_start
    (OUT / f"{tag}.json").write_text(json.dumps(summ, indent=1, default=float))
    log(f"held-out {ho}; done")


if __name__ == "__main__":
    main()
