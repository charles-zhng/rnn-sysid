"""InputDSA re-tuning on the arm (GRU controllers at the hold equilibrium).

--exp 3: one (size, seed, G, tau) cell of experiments/exp3_arm.py (same setup, truth, identification
         datasets and held-out pulses). Grid on separate validation trials, then refit each selected
         configuration on the N = 2000 replicate datasets; OLS_sub / IV_sub refit on the same data.
--exp 2: one controller of experiments/exp2_arm.py (bodies, probe amplitude and pulse magnitude taken
         from the first-pass results). Grid on original-body validation trials; condition-wise fits on
         every body; transfer of the original-body fit to each body (known body linearization +
         excited-subspace readout regressed from recorded commands, used for every method).

Selection rules (estimators/dsa_tuning.py): onestep / probe (data-only) / oracle (truth, upper bound),
plus the first-pass configuration (n_delays 1, rank = excited dimension). Scores for InputDSA use the
latent model's impulse response C A^k B, which is defined for any rank.

Writes results/inputdsa_tuning/arm{2,3}_<tag>.json
"""

from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path

import exp2_arm as e2a
import exp3_arm as e3a
import jax
import jax.numpy as jnp
import numpy as np

from rnn_sysid import arm, armexp
from rnn_sysid import evaluate as ev
from rnn_sysid.estimators import dsa_tuning as dt

OUT = Path(__file__).resolve().parents[1] / "results" / "inputdsa_tuning"
T_ID, T0 = 200, 70


def grids(n, k):
    nds = (1, 2, 4, 8, 16) if n <= 64 else (1, 2, 4, 8)
    ranks = tuple(sorted({max(2, k // 2), k, k + 8, 2 * k}))
    return nds, ranks


def tune(dh, ds, p, n, lag, truth, log, quick=False):
    """Grid search on validation trials (dh, ds centered at the equilibrium; fit window [T0:])."""
    N = len(dh)
    tr = np.arange(N) < int(0.75 * N)
    r = armexp.window_fit(dh[tr], ds[tr], p[tr], np.zeros(tr.sum(), int), T0, T_ID - 1, lag,
                          center_ref=(np.zeros(n), np.zeros(ds.shape[-1])), methods=("OLS_sub",))
    k = int(r["Vk"].shape[1])
    nds, ranks = ((1, 4), (k,)) if quick else grids(n, k)
    # n4sid only: the package's "custom" backend forms a dense (samples x samples) projection
    # (subspace_dmdc.py:399), ~50+ GB at arm data sizes
    extra = {"lambs": (1e-4,) if quick else (1e-6, 1e-4, 1e-2), "backends": ("n4sid",)}
    table, chosen = dt.search(dh[tr][:, T0:], ds[tr][:, T0:], dh[~tr], ds[~tr], p[~tr], T0, T_ID - 1, lag,
                              nds, ranks, truth=truth, log=log, **extra)
    return table, chosen, k


def configs_for(chosen, k):
    """{config tuple: [rules]} including the first-pass configuration (rank = this dataset's k)."""
    c = dict(chosen)
    c["first_pass"] = {"n_delays": 1, "rank": k, "lamb_rel": 0.0, "backend": "n4sid"}
    out = {}
    for rule, cfg in c.items():
        out.setdefault(tuple(cfg.values()), []).append(rule)
    return out


def irf_vs(Ga, Gb):
    return float(np.linalg.norm(Ga - Gb) / np.linalg.norm(Gb))


# ---------------------------------------------------------------------------
def run_exp3(a, log):
    tau = e3a.TAUS[a.tau_index]
    S = e3a.setup(a.size, a.seed, a.g, tau)
    n, ops, ref, gen = S["n"], S["ops"], S["ref"], S["gen"]
    A_vis, B_vis = S["A_vis"], S["B_vis"]
    lag = e3a.lag_for(n)
    cen = lambda o: (o["h"].astype(np.float64) - ref[0], o["s"].astype(np.float64) - ref[1])

    p, o = gen(1000, jax.random.PRNGKey(777))
    dh, ds = cen(o)
    table, chosen, k_val = tune(dh, ds, p, n, lag, (A_vis, B_vis), log, a.quick)
    log(f"chosen {chosen} (k_val={k_val})")

    rows = []
    for rep in range(1 if a.quick else a.reps):
        p, o = gen(2000, jax.random.fold_in(jax.random.PRNGKey(2000), rep))
        r = armexp.window_fit(o["h"], o["s"], p, np.zeros(2000, int), T0, T_ID - 1, lag, center_ref=ref)
        Vk = r["Vk"]
        row = {"N": 2000, "rep": rep, "excited_dims": int(Vk.shape[1]),
               "true_tau_sub_s": ev.dominant_timescale(Vk.T @ A_vis @ Vk, 0.01)}
        for meth in ("OLS_sub", "IV_sub"):
            A, B = r[meth]
            row[f"{meth}_irf_err"] = armexp.irf_err(A, B, A_vis, B_vis); row[f"{meth}_B_err"] = ev.rel_fro(B, B_vis)
            row[f"{meth}_tau_sub_s"] = ev.dominant_timescale(Vk.T @ A @ Vk, 0.01)
        dh, ds = cen(o)
        for cfg, rules in configs_for(chosen, int(Vk.shape[1])).items():
            try:
                m = dt.fit(dh[:, T0:], ds[:, T0:], *cfg)
                met = {"irf_err": dt.irf_err_latent(m, A_vis, B_vis), "B_err": ev.rel_fro(m["B_y"], B_vis),
                       "latent_tau_s": ev.dominant_timescale(m["A"], 0.01),
                       "tau_sub_s": ev.dominant_timescale(Vk.T @ m["A_y"] @ Vk, 0.01)}
            except Exception as e:  # noqa: BLE001
                met = {"error": repr(e)[:200]}
            for rule in rules:
                row.update({f"{rule}_{kk}": v for kk, v in met.items()})
        rows.append(row)
        log(f"rep {rep}: {row}")

    # held-out paired force pulses (same datasets as exp3_arm)
    f, true_h, true_hand = e3a.pulse_test(S)
    p, o = gen(2000, jax.random.PRNGKey(31337))
    r = armexp.window_fit(o["h"], o["s"], p, np.zeros(2000, int), T0, T_ID - 1, lag, center_ref=ref)
    R_sub = armexp.readout_fit(o["h"], o["u"], T0, T_ID - 1, ref[0], ops["u_eq"], r["Vk"])
    dh, ds = cen(o)
    models = {m_: (r[m_][0], r[m_][1], None) for m_ in ("OLS_sub", "IV_sub")}
    for cfg, rules in configs_for(chosen, int(r["Vk"].shape[1])).items():
        try:
            m = dt.fit(dh[:, T0:], ds[:, T0:], *cfg)
        except Exception as e:  # noqa: BLE001
            log(f"held-out fit failed {cfg}: {e!r}")
            continue
        for rule in rules:
            models[f"InputDSA_{rule}"] = (m["A"], m["B"], m["C"])
    ho = {}
    sl = slice(100, 140)
    for name, (A, B, C) in list(models.items()) + [("truth_star", (ops["A"], ops["B"], None))]:
        R = ops["R"] if name == "truth_star" else R_sub
        pr = ev.closed_loop_predict(A, B, R, ops["Px"], ops["Pu"], ops["Pf"], ops["S"], T_ID, f=f, readout_lag=1, C_out=C)
        hand = -(pr["x"] @ ops["S"].T)[..., 4:6]
        ho[name] = {"h": float(ev.nrmse(pr["h"][:, sl], true_h[:, sl])), "hand": float(ev.nrmse(hand[:, sl], true_hand[:, sl]))}
    log(f"held-out {ho}")
    return {"size": a.size, "seed": a.seed, "g": a.g, "tau": tau, "k_val": k_val, "chosen": chosen, "grid": table,
            "rows": rows, "held_out_pulse": ho}


# ---------------------------------------------------------------------------
def run_exp2(a, log):
    first = json.loads((e2a.OUT / f"gru{a.size}_base_s{a.seed}.json").read_text())
    amp, mag = first["amp"], first["pulse_N"]
    excluded = {b for b, g in first["ground_truth"].items() if g.get("excluded")}
    sys0 = armexp.ArmSystem.load(a.size, "base", a.seed)
    n = sys0.n
    lag = e2a.lag_for(n)
    nom = jax.jit(arm.make_rollout(sys0.ctrl, sys0.env, 400))(jax.random.PRNGKey(0), sys0.spec(400))
    y0 = np.concatenate([np.asarray(nom["h"][-1]), np.asarray(nom["x"][-1])])
    y_eq, _, _ = armexp.solve_equilibrium(sys0, y0)
    systems, ops = {}, {}
    for name, kw in e2a.BODIES.items():
        if name in excluded:
            continue
        s = sys0 if not kw else sys0.with_body(**kw)
        y_b, _, _ = armexp.solve_equilibrium(s, y_eq)
        systems[name], ops[name] = s, armexp.local_operators(s, y_b)
    ref = (y_eq[:n].astype(np.float64), ops["orig"]["obs_eq"][arm.SENS].astype(np.float64))
    A0, B0 = ops["orig"]["A"], ops["orig"]["B"]
    log(f"bodies {list(systems)} (excluded {sorted(excluded)}), amp {amp}, pulse {mag} N")

    def ident(s, N, key):
        p = amp * jnp.asarray(arm.PROBE_SCALE) * jax.random.normal(key, (N, T_ID, arm.M_SENS))
        o = armexp.run_batches(s, T_ID, e2a.hold_specs(s, y_eq, N, p=p), jax.random.split(key, N))
        return np.asarray(p), o

    cen = lambda o: (o["h"].astype(np.float64) - ref[0], o["s"].astype(np.float64) - ref[1])
    p, o = ident(sys0, 1000, jax.random.PRNGKey(901))
    dh, ds = cen(o)
    table, chosen, k_val = tune(dh, ds, p, n, lag, (A0, B0), log, a.quick)
    log(f"chosen {chosen} (k_val={k_val})")

    rows, irfs, fits_orig, R_orig = [], {}, None, None
    for name, s in systems.items():
        p, o = ident(s, a.n_trials, jax.random.PRNGKey(zlib.crc32(name.encode()) % 10_000))
        r = armexp.window_fit(o["h"], o["s"], p, np.zeros(len(p), int), T0, T_ID - 1, lag, center_ref=ref,
                              methods=("OLS_sub", "IV_sub"))
        Vk = r["Vk"]
        At, Bt = ops[name]["A"], ops[name]["B"]
        row = {"body": name, "excited_dims": int(Vk.shape[1])}
        fits = {m_: ("rec", r[m_]) for m_ in ("OLS_sub", "IV_sub")}
        dh, ds = cen(o)
        for cfg, rules in configs_for(chosen, int(Vk.shape[1])).items():
            try:
                m = dt.fit(dh[:, T0:], ds[:, T0:], *cfg)
            except Exception as e:  # noqa: BLE001
                for rule in rules:
                    row[f"InputDSA_{rule}_error"] = repr(e)[:200]
                continue
            for rule in rules:
                fits[f"InputDSA_{rule}"] = ("lat", m)
        for meth, (kind, mod) in fits.items():
            if kind == "rec":
                A, B = mod
                G = armexp.irf(A, B)
                row[f"{meth}_B_err"] = ev.rel_fro(B, Bt)
            else:
                G = dt.latent_irf(mod)
                row[f"{meth}_B_err"] = ev.rel_fro(mod["B_y"], Bt)
            row[f"{meth}_irf_err"] = irf_vs(G, armexp.irf(At, Bt))
            irfs.setdefault(meth, {})[name] = G
            if name != "orig":
                row[f"{meth}_irf_vs_orig_fit"] = irf_vs(G, irfs[meth]["orig"])
        if name == "orig":
            fits_orig = fits
            R_orig = armexp.readout_fit(o["h"], o["u"], T0, T_ID - 1, ref[0], ops[name]["u_eq"], Vk)
        rows.append(row)
        log(f"fit {name}: {row}")

    f = e2a.pulse_forces(mag)
    orig_resp = e2a.response(sys0, y_eq, f)
    transfer = []
    for name, s in systems.items():
        tr = e2a.response(s, y_eq, f)
        entry = {"body": name}
        for meth, (kind, mod) in fits_orig.items():
            if kind == "rec":
                pr = e2a.predict(mod[0], mod[1], R_orig, ops[name], f)
            else:
                pr = ev.closed_loop_predict(mod["A"], mod["B"], R_orig, ops[name]["Px"], ops[name]["Pu"], ops[name]["Pf"],
                                            ops[name]["S"], T_ID, f=f, readout_lag=1, C_out=mod["C"])
                nq_nv = ops[name]["Px"].shape[0] - 6
                pr = {"h": pr["h"], "u": pr["u"], "act": pr["x"][..., nq_nv:], "hand": -(pr["x"] @ ops[name]["S"].T)[..., 4:6]}
            entry[meth] = e2a.score(pr, tr)
        entry["truth"] = e2a.score(e2a.predict(ops[name]["A"], ops[name]["B"], ops[name]["R"], ops[name], f), tr)
        entry["orig_loop"] = e2a.score(orig_resp, tr)
        transfer.append(entry)
        log(f"transfer {name}: " + ", ".join(f"{k_}={v['hand']:.3f}" for k_, v in entry.items() if isinstance(v, dict)))
    return {"size": a.size, "seed": a.seed, "amp": amp, "pulse_N": mag, "excluded": sorted(excluded), "k_val": k_val,
            "chosen": chosen, "grid": table, "condition_fits": rows, "transfer": transfer}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=int, choices=(2, 3), required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--g", type=int, default=0)
    ap.add_argument("--tau-index", type=int, default=0)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--n-trials", type=int, default=1000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    log = lambda s: print(f"[{time.time()-t_start:6.0f}s] {s}", flush=True)
    if a.exp == 3:
        summ = run_exp3(a, log)
        tag = f"arm3_gru{a.size}_s{a.seed}_g{a.g}_tau{a.tau_index}"
    else:
        summ = run_exp2(a, log)
        tag = f"arm2_gru{a.size}_s{a.seed}"
    summ["runtime_s"] = time.time() - t_start
    summ["quick"] = a.quick
    (OUT / f"{tag}{'_quick' if a.quick else ''}.json").write_text(json.dumps(summ, indent=1, default=float))
    log("done")


if __name__ == "__main__":
    main()
