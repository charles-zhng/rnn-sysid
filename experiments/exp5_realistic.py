"""Experiments 5-6: identification under realistic recordings and realistic perturbations (arm, hold).

A trained GRU controller holds the arm at its post-reach equilibrium while receiving persistent
upstream drive (AR(1), tau = 0.2 s, random direction; --drive 0 turns it off) and perturbations.
The experimenter records a random subset of units with additive noise, the sensory signal, the
muscle commands and the perturbation history.

--mode recording     (Exp 5) full sensory probes; sweep recorded units x noise ratio (N = 1000),
                     plus a trial-budget sweep at 32 units / noise 1.
--mode perturbation  (Exp 6) perturbation type x amplitude (full probes, cursor jitter, hand-force
                     noise, cursor + force, sparse force pulses) at an ideal and a realistic recording.

Methods (all tuned on separate validation trials by the same data-only rule,
realistic.probe_response_score; the ground-truth "oracle" choice is recorded as a ceiling):
  ARX_OLS   recorded units with delays, OLS (DMDc with delays). Also selected by its own one-step
            error ("ARX_OLS_1step"), the standard practice.
  FIR_IV    controller impulse response by 2SLS on the perturbation history.
  FIR_OLS   same regression without instruments.
  InputDSA  SubspaceDMDc (n_delays, rank, ridge).
  PBSID     PBSID-opt (past horizon, order).
Truth: G_k = C_rec A_vis^k B_vis (visited-state mean Jacobians). Held-out: hybrid closed loop
(identified linear controller + regressed readout driving the nonlinear arm) for force pulses and
cursor displacements on the original and on altered bodies, vs the GRU's own responses.

Writes results/exp5_realistic/{mode}_gru{size}_s{seed}_d{drive}.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import exp3_arm as e3a
import jax
import jax.numpy as jnp
import numpy as np

from rnn_sysid import arm, armexp, hybrid
from rnn_sysid import evaluate as ev
from rnn_sysid import realistic as rl
from rnn_sysid.estimators import dsa_tuning as dt
from rnn_sysid.estimators import pbsid
from rnn_sysid.linear import ar1_drive

OUT = Path(__file__).resolve().parents[1] / "results" / "exp5_realistic"
T_ID, T0 = 200, 70
TAU_DRIVE, SIGMA_Q = 0.2, 0.02
L_IRF = 30                    # scored impulse-response horizon (300 ms)
L_SCORE = T_ID                # horizon used by the selection rule (full trial)
N_VAL = 250
BODIES = {"orig": {}, "damp1": {"damping": 1.0}, "damp2": {"damping": 2.0}, "inert1.5": {"inertia_scale": 1.5},
          "inert2": {"inertia_scale": 2.0}}
ZMAX, RMAX, R_LAGS = 640, 4, 4
PROPRIO, VISUAL = [0, 1, 2, 3], [4, 5]

# perturbation families: name -> dict(probe amp x PROBE_SCALE, cursor std m, force std N, pulses)
PERTS = {
    "probe6": [{"probe": a} for a in (0.05, 0.1, 0.2)],
    "cursor": [{"cursor": a} for a in (0.001, 0.002, 0.004)],
    "force": [{"force": a} for a in (1.0, 3.0, 10.0)],
    "cursor+force": [{"cursor": 0.002, "force": 3.0}],
    "pulses": [{"pulses": a} for a in (2.0, 5.0)],
    "vib+cursor": [{"probe_prop": a, "cursor": 0.002} for a in (0.1, 0.3)],
}


def make_gen(S, sigma_q):
    sys_, n, y_eq, G = S["sys"], S["n"], S["y_eq"], S["G"]

    def gen(N, key, pert):
        """Returns z (perturbation history [N, T, dz]: probe (6) | cursor (2) | force (2) columns
        actually used), logs, and the full force/cursor arrays."""
        kp, kc, kf, kq, kr = jax.random.split(key, 5)
        p = pert.get("probe", 0.0) * jnp.asarray(arm.PROBE_SCALE) * jax.random.normal(kp, (N, T_ID, arm.M_SENS))
        if pert.get("probe_prop"):
            # proprioceptive channels only (joint angles and velocities), a stand-in for tendon vibration (Exp 29)
            p = p + pert["probe_prop"] * jnp.asarray(arm.PROBE_SCALE) * jax.random.normal(kp, (N, T_ID, arm.M_SENS)) * jnp.array([1, 1, 1, 1, 0, 0])
        c = pert.get("cursor", 0.0) * jax.random.normal(kc, (N, T_ID, 2))
        f = pert.get("force", 0.0) * jax.random.normal(kf, (N, T_ID, 2))
        if pert.get("pulses"):
            # 3 pulses of 50 ms per trial, random onsets (>= 100 ms apart) and directions
            rng = np.random.default_rng(int(jax.random.randint(kr, (), 0, 2**31 - 1)))
            fp = np.zeros((N, T_ID, 2), np.float32)
            for i in range(N):
                ons = np.sort(rng.choice(np.arange(10, T_ID - 10, 10), 3, replace=False))
                for o in ons:
                    a = rng.uniform(0, 2 * np.pi)
                    fp[i, o:o + 5] = pert["pulses"] * np.array([np.cos(a), np.sin(a)])
            f = f + jnp.asarray(fp)
        q = jnp.asarray(ar1_drive(kq, N, T_ID, 1, TAU_DRIVE, sigma_q), jnp.float32)
        kw = dict(h0=jnp.broadcast_to(jnp.asarray(y_eq[:n]), (N, n)), x0=jnp.broadcast_to(jnp.asarray(y_eq[n:]), (N, len(y_eq) - n)),
                  use_x0=jnp.ones(N, bool), t0=jnp.full(N, armexp.HOLD_T0, jnp.int32), p=p, cursor=c, force=f, q=q,
                  G=jnp.broadcast_to(jnp.asarray(G, jnp.float32), (N, n, 1)))
        o = armexp.run_batches(sys_, T_ID, armexp.broadcast_spec(sys_, T_ID, N, **kw), jax.random.split(kq, N))
        cols = []
        if pert.get("probe"):
            cols.append(np.asarray(p))
        elif pert.get("probe_prop"):
            cols.append(np.asarray(p)[..., :4])
        if pert.get("cursor"):
            cols.append(np.asarray(c))
        if pert.get("force") or pert.get("pulses"):
            cols.append(np.asarray(f))
        return np.concatenate(cols, -1), o

    return gen


def visited_truth(S, o, z_pert, pert):
    """Mean controller Jacobians over the visited states of a dataset (first 128 trials)."""
    obs_in = o["obs"].copy()
    obs_in[..., arm.SENS] = o["s"]
    A, B, _ = armexp.true_window_jacobians(S["sys"], o["h"], obs_in, T0, T_ID - 1, max_trials=128)
    return np.asarray(A, np.float64), np.asarray(B, np.float64)


# ---------------------------------------------------------------------------
def fit_all(y_tr, s_tr, z_tr, y_va, s_va, z_va, u_tr, G_true, log, quick=False):
    """Candidates of every method -> {method: [ {cfg, model (A,B,C), scores} ]}."""
    ny, m, dz = y_tr.shape[-1], s_tr.shape[-1], z_tr.shape[-1]
    Lsel = rl.instrument_lags(dz, m, 20)
    Q = rl.probe_basis(z_va, T0, T_ID - 1, Lsel)
    # probe-excited recorded dimension (sets the latent-order grids)
    Vk = armexp.probe_subspace(y_tr[:, T0 + 1:], rl.lagged(z_tr, T0, T_ID, Lsel), 0.999)
    k = int(Vk.shape[1])
    cands = {}

    def add(meth, cfg, fn):
        t = time.time()
        try:
            A, B, C = fn()
            G = rl.ss_irf(A, B, C, L_SCORE)
            row = {"cfg": cfg, "model": (A, B, C), "probe": rl.probe_response_score(G, y_va, s_va, Q, T0, T_ID - 1),
                   "oracle": rl.irf_rel_err(G[:L_IRF], G_true), "fit_s": time.time() - t}
            if meth.startswith("ARX"):
                row["onestep"] = rl.one_step_score((A, B, C, cfg["d"]), y_va, s_va, T0, meth)
        except Exception as e:  # noqa: BLE001  (invalid configurations are recorded and skipped)
            row = {"cfg": cfg, "error": repr(e)[:200]}
        cands.setdefault(meth, []).append(row)

    ridges = (1e-6, 1e-3) if not quick else (1e-6,)
    for d, rr in itertools.product((1, 2, 4, 8, 16) if not quick else (1, 4), ridges):
        if d * ny + (d - 1) * m <= ZMAX:
            add("ARX_OLS", {"d": d, "ridge": rr}, lambda: rl.arx_fit(y_tr, s_tr, T0, d, "ols", ridge_rel=rr))
    for K, rr in itertools.product((20, 40, 80) if not quick else (20,), (1e-6, 1e-3, 1e-1) if not quick else (1e-3,)):
        if K * m <= ZMAX:
            L = rl.instrument_lags(dz, m, K)
            add("FIR_IV", {"K": K, "ridge": rr, "L": len(L)}, lambda: rl.fir_fit(y_tr, s_tr, T0, K, "iv", z_tr, L, rr))
            add("FIR_OLS", {"K": K, "ridge": rr}, lambda: rl.fir_fit(y_tr, s_tr, T0, K, "ols", ridge_rel=rr))
    ranks = sorted({max(2, k // 2), k, 2 * k, 4 * k})
    for nd, rk in itertools.product((1, 2, 4, 8) if not quick else (1, 2), ranks if not quick else (2 * k,)):
        if rk <= nd * ny and rk <= ZMAX:
            for lam in ((0.0, 1e-4) if not quick else (0.0,)):
                def f_dsa(nd=nd, rk=rk, lam=lam):
                    md = dt.fit(y_tr[:, T0:], s_tr[:, T0:], nd, rk, lam, "n4sid")
                    return md["A"], md["B"], md["C"]
                add("InputDSA", {"n_delays": nd, "rank": rk, "lamb_rel": lam}, f_dsa)
    for p_, od in itertools.product((5, 10, 20) if not quick else (10,), ranks if not quick else (2 * k,)):
        if p_ * (ny + m) <= 3000 and od <= p_ * ny:
            def f_pb(p_=p_, od=od):
                mb = pbsid.pbsid_opt(y_tr[:, T0:-1], s_tr[:, T0:], p=p_, order=od)
                return mb["A"], mb["B"], mb["C"]
            add("PBSID", {"p": p_, "order": od}, f_pb)
    return cands, k, Lsel


def choose(cands):
    """{label: candidate} for the evaluated selections."""
    out = {}
    for meth, rows in cands.items():
        ok = [r for r in rows if "error" not in r]
        if not ok:
            continue
        out[meth] = min(ok, key=lambda r: r["probe"])
        out[meth + "@oracle"] = min(ok, key=lambda r: r["oracle"])
        if meth == "ARX_OLS":
            out["ARX_OLS_1step"] = min(ok, key=lambda r: r["onestep"])
    return out


def evaluate(chosen, G_true_long, A_full, idx):
    res = {}
    G0 = G_true_long[:L_IRF]
    for lab, c in chosen.items():
        A, B, C = c["model"]
        G = rl.ss_irf(A, B, C, 100)
        res[lab] = {"cfg": c["cfg"], "probe_score": c["probe"], "irf_err": rl.irf_rel_err(G[:L_IRF], G0),
                    "irf_err_proprio": rl.irf_rel_err(G[:L_IRF], G0, PROPRIO), "irf_err_visual": rl.irf_rel_err(G[:L_IRF], G0, VISUAL),
                    "irf_err_100": rl.irf_rel_err(G, G_true_long[:100]), "tau_eig_s": rl.dominant_timescale(A),
                    "tau_irf_s": rl.irf_timescale(G), "state_dim": int(A.shape[0])}
    res["_truth"] = {"tau_eig_full_s": rl.dominant_timescale(A_full), "tau_irf_s": rl.irf_timescale(G_true_long[:100]),
                     "n_rec": len(idx)}
    return res


class HybridEval:
    """Compiled hybrid rollouts per body + the GRU's own held-out responses."""

    def __init__(self, S, bodies, log):
        self.S, self.n = S, S["n"]
        self.T = 80
        self.F, self.Cc, self.nd = hybrid.test_perturbations(self.T)
        y_eq = S["y_eq"]
        self.roll, self.true = {}, {}
        for name, kw in bodies.items():
            sysb = S["sys"] if not kw else S["sys"].with_body(**kw)
            self.true[name] = hybrid.gru_response(sysb, y_eq, self.T, self.F, self.Cc)
            self.roll[name] = hybrid.make_hybrid_rollout(sysb.env, self.T, ZMAX, self.n, RMAX, y_eq[self.n:])
            log(f"hybrid body {name} ready")
        self.base = {}

    def score(self, A, B, C, R, s_ref, u_ref, idx):
        P = hybrid.pad_params(A, B, C, R, s_ref, u_ref, ZMAX, self.n, RMAX)
        out = {}
        sl = slice(20, 60)
        for name, roll in self.roll.items():
            base = roll(P, np.zeros_like(self.F), np.zeros_like(self.Cc))
            o = roll(P, self.F, self.Cc)
            hand = np.asarray(o["finger"] - base["finger"])
            yy = np.asarray(o["y"] - base["y"])[..., :len(idx)]
            tr = self.true[name]
            e = {}
            for kind, rows in (("force", slice(0, self.nd)), ("cursor", slice(self.nd, 2 * self.nd))):
                e[kind] = {"hand": float(ev.nrmse(hand[rows, sl], tr["hand"][rows, sl])),
                           "neural": float(ev.nrmse(yy[rows, sl], tr["h"][rows, sl][..., idx]))}
            out[name] = e
        return out


# ---------------------------------------------------------------------------
def run_condition(tag, data, idx, noise, S, hyb, log, quick):
    """One recorded subset / noise level on one dataset. data = dict(tr, va: (z, logs), truth)."""
    (z_tr, o_tr), (z_va, o_va) = data["tr"], data["va"]
    A_vis, B_vis = data["truth"]
    h_tr, h_va = o_tr["h"].astype(np.float64), o_va["h"].astype(np.float64)
    unit_std = h_tr[:, T0:].reshape(-1, h_tr.shape[-1]).std(0)
    y_tr, mu_y = rl.center_time(rl.observe(h_tr, idx, noise, unit_std, 1))
    y_va, _ = rl.center_time(rl.observe(h_va, idx, noise, unit_std, 2), mu_y)
    s_tr, mu_s = rl.center_time(o_tr["s"])
    s_va, _ = rl.center_time(o_va["s"], mu_s)
    u_tr, mu_u = rl.center_time(o_tr["u"])
    C_rec = np.eye(len(unit_std))[idx]
    G_true_long = C_rec @ armexp.irf(A_vis, B_vis, 100)
    t = time.time()
    cands, k, Lsel = fit_all(y_tr, s_tr, z_tr, y_va, s_va, z_va, u_tr, G_true_long[:L_IRF], log, quick)
    chosen = choose(cands)
    res = {"tag": tag, "n_rec": len(idx), "noise": noise, "k_excited": k, "fit_s": time.time() - t}
    res["methods"] = evaluate(chosen, G_true_long, A_vis, idx)
    res["grid"] = {m: [{kk: v for kk, v in r.items() if kk != "model"} for r in rows] for m, rows in cands.items()}
    if hyb is not None:
        R = rl.readout_fit(y_tr, u_tr, z_tr, T0, R_LAGS, Lsel)
        s_ref = mu_s[T0:].mean(0); u_ref = mu_u[T0:].mean(0)
        for lab in [l for l in chosen if "@oracle" not in l]:
            A, B, C = chosen[lab]["model"]
            if A.shape[0] <= ZMAX:
                res["methods"][lab]["hybrid"] = hyb.score(A, B, C, R, s_ref, u_ref, idx)
    log(f"{tag}: k={k} " + " ".join(f"{l}={v['irf_err']:.3f}" for l, v in res["methods"].items() if "irf_err" in v))
    return res


def truth_floor(S, hyb):
    ops = S["ops"]
    n = S["n"]
    return hyb.score(ops["A"], ops["B"], np.eye(n), ops["R"][None], ops["obs_eq"][arm.SENS], ops["u_eq"], np.arange(n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("recording", "perturbation"), required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--drive", type=int, default=1)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-hybrid", action="store_true")
    ap.add_argument("--regime", default="base")
    ap.add_argument("--units", default="", help="comma-separated recorded-unit counts (noise 1.0) replacing the ideal/realistic settings (Exp 27)")
    ap.add_argument("--perts", default="", help="comma-separated family:index list for perturbation mode (default: all)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"{a.mode}_gru{a.size}" + ("" if a.regime == "base" else f"_{a.regime}") + f"_s{a.seed}_d{a.drive}" + ("_quick" if a.quick else "") + (f"_units{a.units.replace(',', '-')}" if a.units else "")
    t_start = time.time()
    log = lambda msg: print(f"[{time.time()-t_start:6.0f}s] {msg}", flush=True)
    S = e3a.setup(a.size, a.seed, 0, TAU_DRIVE, regime=a.regime)
    n = S["n"]
    sigma_q = SIGMA_Q if a.drive else 0.0
    gen = make_gen(S, sigma_q)
    bodies = {"orig": {}} if a.quick else BODIES
    hyb = None if a.no_hybrid else HybridEval(S, bodies, log)
    summ = {"mode": a.mode, "size": a.size, "regime": a.regime, "seed": a.seed, "drive_sigma": sigma_q, "drive_tau": TAU_DRIVE, "n": n,
            "conditions": []}
    if hyb is not None:
        summ["truth_floor_hybrid"] = truth_floor(S, hyb)
        log(f"truth floor {summ['truth_floor_hybrid']['orig']}")

    def dataset(N, pert, key):
        z_tr, o_tr = gen(N, jax.random.PRNGKey(key), pert)
        z_va, o_va = gen(N_VAL, jax.random.PRNGKey(key + 1), pert)
        A_vis, B_vis = visited_truth(S, o_tr, z_tr, pert)
        # behavioral cost: perturbation-induced hand displacement (paired with an unperturbed run)
        z0, o0 = gen(64, jax.random.PRNGKey(key), {"probe": 1e-12})
        z1, o1 = gen(64, jax.random.PRNGKey(key), pert)
        disp = 1000 * float(np.sqrt(np.mean(np.sum((o1["finger"][:, T0:] - o0["finger"][:, T0:]) ** 2, -1))))
        drive_disp = 1000 * float(np.sqrt(np.mean(np.sum((o0["finger"][:, T0:] - o0["finger"][:, T0:].mean((0, 1))) ** 2, -1))))
        return {"tr": (z_tr, o_tr), "va": (z_va, o_va), "truth": (A_vis, B_vis), "hand_disp_mm": disp,
                "drive_hand_mm": drive_disp}

    rng_units = lambda nr: rl.choose_units(n, nr, a.seed * 100 + nr)
    if a.mode == "recording":
        n_recs = [n, 32, 16, 8] if n == 64 else [256, 64, 32, 16, 8]
        noises = [0.0, 0.5, 1.0, 2.0]
        if a.quick:
            n_recs, noises = [n, 16], [0.0, 1.0]
        D = dataset(1000 if not a.quick else 300, {"probe": 0.1}, 7)
        summ["hand_disp_mm"], summ["drive_hand_mm"] = D["hand_disp_mm"], D["drive_hand_mm"]
        for nr, nz in itertools.product(n_recs, noises):
            r = run_condition(f"N1000_rec{nr}_noise{nz}", D, rng_units(nr), nz, S, hyb, log, a.quick)
            r["N"] = 1000
            summ["conditions"].append(r)
            (OUT / f"{tag}.json").write_text(json.dumps(summ, indent=1, default=float))
        if not a.quick:
            for N in (250, 4000):
                DN = dataset(N, {"probe": 0.1}, 11 + N)
                r = run_condition(f"N{N}_rec32_noise1.0", DN, rng_units(32), 1.0, S, hyb, log, a.quick)
                r["N"] = N
                summ["conditions"].append(r)
                (OUT / f"{tag}.json").write_text(json.dumps(summ, indent=1, default=float))
    else:
        settings = [("ideal", n, 0.0), ("realistic", 32, 1.0)] if not a.units else [(f"rec{int(u)}", int(u), 1.0) for u in a.units.split(",")]
        perts = PERTS if not a.quick else {"probe6": [{"probe": 0.1}], "cursor": [{"cursor": 0.002}], "force": [{"force": 3.0}]}
        keep = {tuple(x.split(":")) for x in a.perts.split(",") if x}
        for fam, plist in perts.items():
            for j, pert in enumerate(plist):
                if keep and (fam, str(j)) not in keep:
                    continue
                D = dataset(1000 if not a.quick else 300, pert, 101 + 10 * list(PERTS).index(fam) + j)
                for sname, nr, nz in settings:
                    r = run_condition(f"{fam}{j}_{sname}", D, rng_units(nr), nz, S, hyb, log, a.quick)
                    r.update(family=fam, pert=pert, setting=sname, hand_disp_mm=D["hand_disp_mm"],
                             drive_hand_mm=D["drive_hand_mm"], N=1000)
                    summ["conditions"].append(r)
                    (OUT / f"{tag}.json").write_text(json.dumps(summ, indent=1, default=float))
    summ["runtime_s"] = time.time() - t_start
    (OUT / f"{tag}.json").write_text(json.dumps(summ, indent=1, default=float))
    log("done")


if __name__ == "__main__":
    main()
