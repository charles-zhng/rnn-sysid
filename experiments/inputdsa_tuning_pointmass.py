"""InputDSA re-tuning, point mass Experiment 3 (one (tau, G) cell per run).

Same data as experiments/exp3_pointmass.py (identical keys). On the cell's validation data, grid
search n_delays x rank x ridge x backend (estimators/dsa_tuning.py) and select under three rules
(onestep / probe / oracle). Each selected configuration and the first-pass one are then refit on
the budget x replicate datasets and on the held-out-prediction dataset. OLS / IV are refit on the
same data for side-by-side reference.

Run:  python experiments/inputdsa_tuning_pointmass.py --cell <0..11> [--reps 10]
Writes results/inputdsa_tuning/pm_cell_XX.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import exp3_pointmass as e3  # enables jax x64
import jax
import numpy as np

from rnn_sysid import evaluate as ev
from rnn_sysid import linear as lin
from rnn_sysid.estimators import dsa_tuning as dt

OUT = Path(__file__).resolve().parents[1] / "results" / "inputdsa_tuning"
NDS = (1, 2, 4, 8, 16, 32)
RANKS = (4, 5, 6, 8, 12)
LAGS = 8


def model_metrics(m, A0, B0):
    out = {"irf_err": dt.irf_err_latent(m, A0, B0), "B_err": ev.rel_fro(m["B_y"], B0),
           "latent_tau_s": ev.dominant_timescale(m["A"], lin.CTRL_DT), "tau_s": ev.dominant_timescale(m["A_y"], lin.CTRL_DT)}
    if m["rank"] == A0.shape[0]:
        out["A_err"] = ev.rel_fro(m["A_y"], A0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", type=int, required=True)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--quick", action="store_true", help="tiny grid / budgets for a smoke test")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    log = lambda s: print(f"[{time.time()-t_start:6.0f}s] {s}", flush=True)
    tau, g = e3.cells()[a.cell]
    loop = e3.make_loop()
    key = jax.random.PRNGKey(3000 + a.cell)
    A0, B0 = np.asarray(loop.A), np.asarray(loop.B)
    first = json.loads((e3.OUT / f"cell_{a.cell:02d}.json").read_text())["hp"]

    # validation data (same as the first pass's hyperparameter selection)
    N = e3.BUDGETS[-1]
    dirs, p, out = e3.gen(loop, N, tau, g, jax.random.fold_in(key, 99_999))
    tr = np.arange(N) < int(0.75 * N)
    dh, ds = (np.asarray(x) for x in e3.prep(dirs, p, out, tr))
    p = np.asarray(p)
    nds, ranks = ((1, 8), (4, 8)) if a.quick else (NDS, RANKS)
    table, chosen = dt.search(dh[tr], ds[tr], dh[~tr], ds[~tr], p[~tr], e3.T0, e3.T - 1, LAGS, nds, ranks,
                              truth=(A0, B0), log=log, **({"lambs": (1e-4,), "backends": ("n4sid",)} if a.quick else {}))
    chosen["first_pass"] = {"n_delays": first["dsa_nd"], "rank": first["dsa_rank"], "lamb_rel": 0.0, "backend": "n4sid"}
    log(f"chosen {chosen}")
    configs = {}
    for rule, c in chosen.items():
        configs.setdefault(tuple(c.values()), []).append(rule)

    # budgets x replicates (same keys as exp3_pointmass rows)
    budgets = e3.BUDGETS[-1:] if a.quick else e3.BUDGETS
    reps = 1 if a.quick else a.reps
    rows = []
    for Nb in budgets:
        for rep in range(reps):
            d_, p_, o_ = e3.gen(loop, Nb, tau, g, jax.random.fold_in(jax.random.fold_in(key, Nb), rep))
            res = e3.fit_methods(d_, p_, o_, first, ["OLS", "IV"])
            row = {"N": Nb, "rep": rep}
            for meth in ("OLS", "IV"):
                A, B = res[meth]
                row[f"{meth}_A_err"] = ev.rel_fro(A, A0); row[f"{meth}_tau_s"] = ev.dominant_timescale(A, lin.CTRL_DT)
                row[f"{meth}_irf_err"] = e3.irf_err(A, B, A0, B0)
            dh_, ds_ = (np.asarray(x) for x in e3.prep(d_, p_, o_))
            for cfg, rules in configs.items():
                try:
                    m = dt.fit(dh_, ds_, *cfg)
                    for k, v in model_metrics(m, A0, B0).items():
                        for rule in rules:
                            row[f"{rule}_{k}"] = v
                except Exception as e:  # noqa: BLE001
                    for rule in rules:
                        row[f"{rule}_error"] = repr(e)[:200]
            rows.append(row)
        log(f"N={Nb} done: {rows[-1]}")

    # held-out paired perturbations (same dataset / keys as the first pass)
    d_, p_, o_ = e3.gen(loop, e3.BUDGETS[-1], tau, g, jax.random.fold_in(key, 4242))
    res = e3.fit_methods(d_, p_, o_, first, ["OLS", "IV"])
    fits = {"OLS": res["OLS"], "IV": res["IV"], "truth": (A0, B0)}
    latent = {}
    dh_, ds_ = (np.asarray(x) for x in e3.prep(d_, p_, o_))
    for cfg, rules in configs.items():
        try:
            m = dt.fit(dh_, ds_, *cfg)
        except Exception as e:  # noqa: BLE001
            log(f"held-out fit failed {cfg}: {e!r}")
            continue
        for rule in rules:
            fits[f"InputDSA_{rule}"] = (None, None)
            latent[f"InputDSA_{rule}"] = m
    ho = e3.held_out(loop, tau, g, jax.random.fold_in(key, 7), fits, latent)
    log(f"held-out {ho}")
    summ = {"cell": a.cell, "tau": tau, "g": g, "tau_true_s": ev.dominant_timescale(A0, lin.CTRL_DT), "chosen": chosen,
            "grid": table, "rows": rows, "held_out": ho, "runtime_s": time.time() - t_start, "quick": a.quick}
    (OUT / f"pm_cell_{a.cell:02d}{'_quick' if a.quick else ''}.json").write_text(json.dumps(summ, indent=1, default=float))
    log("done")


if __name__ == "__main__":
    main()
