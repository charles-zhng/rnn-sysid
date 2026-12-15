"""Experiment 2 (arm; doc section 5): same GRU controller, different bodies, at the hold equilibrium.

For one trained controller (size, seed):
  1. Solve the post-reach hold equilibrium (target 0) and verify it is common to all bodies.
  2. Ground truth per body: A*, B* (invariant), loop Jacobian modes (change).
  3. Identification trials (sensory probes) per body: condition-wise OLS / IV / InputDSA fits and
     autonomous DMD (+ DSA distance to the original body).
  4. Transfer: controller fitted on the ORIGINAL body only + each body's known linearization
     (Px, Pu, Pf, S) + regressed readout -> predict held-out force-pulse responses (neural, muscle
     activation, hand) of the nonlinear simulation; compare with the original complete-loop response.
  5. Controls: sensory replay, muscle-command replay, operating-point and saturation checks.
Writes results/exp2_arm/gru{size}_s{seed}.json and traces npz.

Run: python experiments/exp2_arm.py --size 256 --seed 20 [--n-trials 1000]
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
from rnn_sysid.estimators import dsa_adapter

OUT = Path(__file__).resolve().parents[1] / "results" / "exp2_arm"
# Candidate bodies; any whose linearized closed loop is not stable (rho >= 1) is dropped (doc 5.2).
BODIES = {"orig": {}, "damp0.25": {"damping": 0.25}, "damp1": {"damping": 1.0}, "damp2": {"damping": 2.0},
          "inert0.75": {"inertia_scale": 0.75}, "inert1.5": {"inertia_scale": 1.5}, "inert2": {"inertia_scale": 2.0}}
AMPS = (0.05, 0.1, 0.25, 0.5)
LIN_TOL = 2e-3                # max relative held-out OLS residual accepted as "locally linear"
T_ID = 200
T0 = 70                       # analysis start (>= IV lag)
PULSE_ON, PULSE_LEN = 20, 5   # 50 ms pulse 200 ms into the hold rollout
H_TEST = 40                   # 400 ms prediction horizon after pulse onset
N_PULSE = 8


def lag_for(n):
    return int(np.ceil((n + arm.M_SENS) / arm.M_SENS)) + 6       # m(l+1) >= n+m, plus margin


def hold_specs(sys_, y_eq, N, p=None, force=None, replay_s=None, replay_u=None):
    n = sys_.n
    kw = dict(h0=jnp.broadcast_to(jnp.asarray(y_eq[:n]), (N, n)),
              x0=jnp.broadcast_to(jnp.asarray(y_eq[n:]), (N, len(y_eq) - n)),
              use_x0=jnp.ones(N, bool), t0=jnp.full(N, armexp.HOLD_T0, jnp.int32))
    if p is not None:
        kw["p"] = p
    if force is not None:
        kw["force"] = force
    if replay_s is not None:
        kw["replay_obs"] = jnp.broadcast_to(jnp.asarray(replay_s), (N, T_ID, len(replay_s)))
        kw["use_replay_s"] = jnp.ones(N, bool)
    if replay_u is not None:
        kw["replay_u"] = jnp.broadcast_to(jnp.asarray(replay_u), (N, T_ID, len(replay_u)))
        kw["use_replay_u"] = jnp.ones(N, bool)
    return armexp.broadcast_spec(sys_, T_ID, N, **kw)


def pulse_forces(mag):
    ang = 2 * np.pi * np.arange(N_PULSE) / N_PULSE
    f = np.zeros((N_PULSE, T_ID, 2))
    f[:, PULSE_ON:PULSE_ON + PULSE_LEN] = mag * np.stack([np.cos(ang), np.sin(ang)], 1)[:, None]
    return f


def response(sys_, y_eq, f, **kw):
    N = f.shape[0]
    keys = jax.random.split(jax.random.PRNGKey(0), N)
    base = armexp.run_batches(sys_, T_ID, hold_specs(sys_, y_eq, N, **kw), keys)
    pert = armexp.run_batches(sys_, T_ID, hold_specs(sys_, y_eq, N, force=jnp.asarray(f), **kw), keys)
    nq_nv = int(sys_.env._mj_model.nq + sys_.env._mj_model.nv)
    return {"h": pert["h"] - base["h"], "u": pert["u"] - base["u"], "act": pert["x"][..., nq_nv:] - base["x"][..., nq_nv:],
            "hand": pert["finger"] - base["finger"], "x": pert["x"] - base["x"], "base_u": base["u"]}


def predict(A, B, R, ops, f):
    n = A.shape[0]
    pr = ev.closed_loop_predict(A, B, R, ops["Px"], ops["Pu"], ops["Pf"], ops["S"], T_ID, f=f, readout_lag=1)
    nq_nv = ops["Px"].shape[0] - 6
    hand = -(pr["x"] @ ops["S"].T)[..., 4:6]
    return {"h": pr["h"], "u": pr["u"], "act": pr["x"][..., nq_nv:], "hand": hand}


def score(pred, true):
    sl = slice(PULSE_ON, PULSE_ON + H_TEST)
    return {k: float(ev.nrmse(pred[k][:, sl], true[k][:, sl])) for k in ("h", "u", "act", "hand")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--regime", default="base")
    ap.add_argument("--n-trials", type=int, default=1000)
    ap.add_argument("--amp", type=float, default=None, help="probe amplitude (x PROBE_SCALE); default: validation sweep")
    ap.add_argument("--pulse", type=float, default=None, help="pulse magnitude N; default: linear-range check")
    ap.add_argument("--no-dsa", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"gru{args.size}_{args.regime}_s{args.seed}"
    t_start = time.time()
    log = lambda m: print(f"[{time.time()-t_start:6.0f}s] {m}", flush=True)
    sys0 = armexp.ArmSystem.load(args.size, args.regime, args.seed)
    n = sys0.n
    lag = lag_for(n)
    summ = {"size": args.size, "seed": args.seed, "regime": args.regime, "n": n, "iv_lag": lag,
            "n_trials": args.n_trials, "bodies": BODIES}

    # 1. equilibrium
    T_nom = 400
    nom = jax.jit(arm.make_rollout(sys0.ctrl, sys0.env, T_nom))(jax.random.PRNGKey(0), sys0.spec(T_nom))
    y0 = np.concatenate([np.asarray(nom["h"][-1]), np.asarray(nom["x"][-1])])
    y_eq, resid, J = armexp.solve_equilibrium(sys0, y0)
    summ["equilibrium"] = {"newton_resid": resid, "drift_from_rollout": float(np.abs(y_eq - y0).max()),
                           "loop_spectral_radius": float(np.abs(np.linalg.eigvals(J)).max()),
                           "hand_error_m": float(np.linalg.norm(np.asarray(nom["finger"][-1]) - np.asarray(nom["finger"][-1])))}
    log(f"equilibrium resid={resid:.2e} rho={summ['equilibrium']['loop_spectral_radius']:.4f}")

    # 2. ground truth per body
    systems, ops, gt = {}, {}, {}
    for name, kw in BODIES.items():
        s = sys0 if not kw else sys0.with_body(**kw)
        y_b, r_b, J_b = armexp.solve_equilibrium(s, y_eq)
        o = armexp.local_operators(s, y_b)
        systems[name], ops[name] = s, o
        evs, tau, freq = ev.loop_modes(o["J"], 0.01)
        u_eq = o["u_eq"]
        gt[name] = {"eq_shift": float(np.abs(y_b - y_eq).max()), "newton_resid": r_b,
                    "A_diff_vs_orig": ev.rel_fro(o["A"], ops["orig"]["A"]), "B_diff_vs_orig": ev.rel_fro(o["B"], ops["orig"]["B"]),
                    "loop_rho": float(np.abs(evs).max()), "loop_tau_max_s": float(tau.max()),
                    "loop_eigs_top": sorted([[float(e.real), float(e.imag)] for e in evs], key=lambda e: -np.hypot(*e))[:12],
                    "u_eq": u_eq.tolist(), "saturated_frac": float(np.mean((u_eq < 0.01) | (u_eq > 0.99))),
                    "cocontraction": float(np.minimum(u_eq[0], u_eq[1]) + np.minimum(u_eq[2], u_eq[3]) + np.minimum(u_eq[4], u_eq[5]))}
        log(f"body {name}: eq_shift={gt[name]['eq_shift']:.2e} loop_rho={gt[name]['loop_rho']:.4f}")
        # stability of the actual (nonlinear) closed loop: a 1 N pulse response must decay. The
        # linearized radius is only a diagnostic: averaging the two slopes of the activation kink can
        # put a marginally stable loop just above 1.
        rr = response(s, y_eq, pulse_forces(1.0))
        hn = np.linalg.norm(rr["hand"], axis=-1)
        decay = float(hn[:, -20:].max() / max(hn.max(), 1e-12))
        gt[name]["nonlinear_decay_ratio"] = decay
        if decay > 0.2 and name != "orig":
            gt[name]["excluded"] = f"nonlinear hold not stable (late/peak deviation {decay:.2f})"
            systems.pop(name); ops.pop(name)
            log(f"  excluded {name}: {gt[name]['excluded']}")
    summ["ground_truth"] = gt
    A_true, B_true = ops["orig"]["A"], ops["orig"]["B"]

    # 3a. probe amplitude by a data-only local-linearity criterion on the original body (validation
    # seed): largest amplitude whose held-out relative one-step OLS residual stays below LIN_TOL
    # (the simulation is noise-free, so the residual measures nonlinearity). Ground-truth errors at
    # each amplitude are recorded for the report but not used for the choice.
    def ident(s, N, amp, key):
        p = amp * jnp.asarray(arm.PROBE_SCALE) * jax.random.normal(key, (N, T_ID, arm.M_SENS))
        o = armexp.run_batches(s, T_ID, hold_specs(s, y_eq, N, p=p), jax.random.split(key, N))
        return np.asarray(p), o

    ref = (y_eq[:n].astype(np.float64), ops["orig"]["obs_eq"][arm.SENS].astype(np.float64))
    if args.amp is None:
        sweep = {}
        for amp in AMPS:
            p, o = ident(sys0, args.n_trials // 2, amp, jax.random.PRNGKey(900))
            Nn = len(p); tr = np.arange(Nn) < int(0.75 * Nn)
            r = armexp.window_fit(o["h"], o["s"], p, np.zeros(Nn, int), T0, T_ID - 1, lag, train=tr, center_ref=ref)
            A, B = r["OLS"]
            dh = o["h"][~tr].astype(np.float64) - ref[0]; ds = o["s"][~tr].astype(np.float64) - ref[1]
            pred = dh[:, T0:-1] @ A.T + ds[:, T0:] @ B.T
            rel = float(np.mean((pred - dh[:, T0 + 1:]) ** 2) / np.mean(dh[:, T0 + 1:] ** 2))
            sweep[amp] = {"rel_resid": rel, "dh_rms": float(np.sqrt(np.mean(dh ** 2))), "cc_min": float(r["cc"][-1]),
                          "cc_sub_min": float(r["cc_sub"][-1]), "excited_dims": int(r["Vk"].shape[1])}
            for meth in ("OLS", "IV", "OLS_sub", "IV_sub"):
                sweep[amp][f"{meth}_B_err"] = ev.rel_fro(r[meth][1], B_true)
                sweep[amp][f"{meth}_irf_err"] = armexp.irf_err(*r[meth], A_true, B_true)
            log(f"amp {amp}: {sweep[amp]}")
        summ["amp_sweep"] = sweep
        ok = [a for a in AMPS if sweep[a]["rel_resid"] < LIN_TOL]
        amp = max(ok) if ok else min(AMPS)
    else:
        amp = args.amp
    summ["amp"] = amp

    # 3b. condition-wise fits (deviations from the common equilibrium)
    fits, readouts, dmd = {}, {}, {}
    rows = []
    for name, s in systems.items():
        p, o = ident(s, args.n_trials, amp, jax.random.PRNGKey(hash(name) % 10_000))
        groups = np.zeros(len(p), int)
        r = armexp.window_fit(o["h"], o["s"], p, groups, T0, T_ID - 1, lag, center_ref=ref)
        dh = o["h"].astype(np.float64) - ref[0]
        ds = o["s"].astype(np.float64) - ref[1]
        Vk = r["Vk"]
        R = armexp.readout_fit(o["h"], o["u"], T0, T_ID - 1, ref[0], ops[name]["u_eq"])
        R_sub = armexp.readout_fit(o["h"], o["u"], T0, T_ID - 1, ref[0], ops[name]["u_eq"], Vk)
        readouts[name] = {"full": R, "sub": R_sub}
        row = {"body": name, "cc_min": float(r["cc"][-1]), "cc_sub_min": float(r["cc_sub"][-1]),
               "R_err": ev.rel_fro(R, ops[name]["R"]), "R_sub_err": armexp.subspace_err(R_sub, ops[name]["R"], Vk),
               "excited_dims": int(Vk.shape[1])}
        fits[name] = {m: r[m] for m in ("OLS", "IV", "OLS_sub", "IV_sub")}
        if not args.no_dsa:
            try:
                # InputDSA order = excited dimension (rank n leaves unexcited directions unconstrained)
                m = dsa_adapter.fit_subspace_dmdc(dh[:, T0:], ds[:, T0:], n_delays=1, rank=int(Vk.shape[1]))
                fits[name]["InputDSA"] = (m["A_y"], m["B_y"])
            except Exception as e:  # noqa: BLE001
                row["InputDSA_error"] = repr(e)
            d = dsa_adapter.fit_dmd(dh[:, T0:], n_delays=1)
            dmd[name] = d["A_y"]
            row["DMD_tau_max_s"] = ev.dominant_timescale(d["A_y"], 0.01)
            row["DMD_rho"] = float(np.abs(np.linalg.eigvals(d["A_y"])).max())
        for meth, (A, B) in fits[name].items():
            row[f"{meth}_A_err"] = ev.rel_fro(A, ops[name]["A"])
            row[f"{meth}_A_sub_err"] = armexp.subspace_err(A, ops[name]["A"], Vk)
            row[f"{meth}_B_err"] = ev.rel_fro(B, ops[name]["B"])
            row[f"{meth}_irf_err"] = armexp.irf_err(A, B, ops[name]["A"], ops[name]["B"])
            row[f"{meth}_vs_orig_fit_A"] = ev.rel_fro(A, fits["orig"][meth][0]) if name != "orig" else 0.0
        rows.append(row)
        log(f"fit {name}: {row}")
    summ["condition_fits"] = rows
    if dmd:
        summ["dsa_vs_orig"] = {k: dsa_adapter.dsa_distance(dmd["orig"], v) for k, v in dmd.items()}

    # 4. transfer: pulse magnitude from linear-range check on the original body
    fr = 70.0
    if args.pulse is None:
        lin_chk = {}
        for mag in (1.0, 2.0, 5.0, 10.0):
            f = pulse_forces(mag)
            tr = response(sys0, y_eq, f)
            pr = predict(A_true, B_true, ops["orig"]["R"], ops["orig"], f)
            lin_chk[mag] = score(pr, tr)
        summ["pulse_linearity"] = lin_chk
        ok = [m for m, sc in lin_chk.items() if sc["hand"] < 0.2 and sc["h"] < 0.3]
        mag = max(ok) if ok else 1.0
    else:
        mag = args.pulse
    summ["pulse_N"] = mag
    f = pulse_forces(mag)
    transfer, traces = [], {}
    orig_resp = response(sys0, y_eq, f)
    for name, s in systems.items():
        tr = response(s, y_eq, f)
        entry = {"body": name}
        for meth, (A, B) in list(fits["orig"].items()) + [("truth", (ops[name]["A"], ops[name]["B"]))]:
            R = ops[name]["R"] if meth == "truth" else readouts["orig"]["sub" if meth.endswith("_sub") else "full"]
            pr = predict(A, B, R, ops[name], f)
            entry[meth] = score(pr, tr)
            if meth in ("IV_sub", "OLS_sub", "truth"):
                traces[f"{name}_{meth}_hand"] = pr["hand"][:, :PULSE_ON + H_TEST]
                traces[f"{name}_{meth}_h0"] = pr["h"][:, :PULSE_ON + H_TEST, :3]
        entry["orig_loop"] = score(orig_resp, tr)
        traces[f"{name}_true_hand"] = tr["hand"][:, :PULSE_ON + H_TEST]
        traces[f"{name}_true_h0"] = tr["h"][:, :PULSE_ON + H_TEST, :3]
        traces[f"{name}_true_hnorm"] = np.linalg.norm(tr["h"][:, :PULSE_ON + H_TEST], axis=-1)
        # controls
        o_eq = ops[name]["obs_eq"]
        rs = response(s, y_eq, f, replay_s=o_eq)
        ru = response(s, y_eq, f, replay_u=ops[name]["u_eq"])
        traces[f"{name}_sensreplay_hand"] = rs["hand"][:, :PULSE_ON + H_TEST]
        traces[f"{name}_cmdreplay_hand"] = ru["hand"][:, :PULSE_ON + H_TEST]
        entry["peak_hand_cm"] = {"intact": float(100 * np.abs(tr["hand"]).max()),
                                 "sens_replay": float(100 * np.abs(rs["hand"]).max()),
                                 "cmd_replay": float(100 * np.abs(ru["hand"]).max())}
        entry["saturation_frac_during_pulse"] = float(np.mean((tr["base_u"] + tr["u"] < 0.005) | (tr["base_u"] + tr["u"] > 0.995)))
        transfer.append(entry)
        log(f"transfer {name}: OLS_sub={entry.get('OLS_sub')} IV_sub={entry.get('IV_sub')} truth={entry['truth']} loop={entry['orig_loop']}")
    summ["transfer"] = transfer
    summ["runtime_s"] = time.time() - t_start
    (OUT / f"{tag}.json").write_text(json.dumps(summ, indent=1, default=float))
    np.savez_compressed(OUT / f"{tag}_traces.npz", **traces)
    log("done")


if __name__ == "__main__":
    main()
