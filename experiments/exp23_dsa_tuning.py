"""Exp 23: does tuning DSA change the model comparisons?
The comparisons so far used DSA with fixed settings (10 delays, rank 16, whole trial) and the eigenvalue-Wasserstein
score. Here the settings are chosen by held-out prediction and the comparisons are rerun with both the eigenvalue
score and DSA's original Procrustes (angular) score. No new simulation: DSA was fitted on the condition-averaged
activity of the 32 recorded units, which the saved neural-geometry signature holds ([8 targets x 189 steps, 32]).

--part tune     sweep (delays, rank); score = median over networks of held-out 10-step prediction R^2 (fit on 6
                targets, predict the other 2, 4 folds), on library recordings; writes results/exp23_dsa/tune_<lib>.json
--part compare  nearest-network rule with the chosen and the default settings, eigenvalue and (--angular)
                Procrustes scores; writes results/exp23_dsa/compare_<lib>[_angular].json
Libraries: feedback (exp14 + exp16, 64 networks, feedback regime, neighbours within each 32-network library) and
twins (exp22 open-loop vs closed-loop twins, 32 networks, own pair excluded).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
OUT = ROOT / "results" / "exp23_dsa"
DELAYS = (1, 2, 4, 7, 10, 15, 20)
RANKS = (4, 8, 12, 16, 24, 32, 48)
HORIZON = 10


def libraries():
    s5, s22 = ROOT / "results" / "exp5_discrimination" / "sig", ROOT / "results" / "exp22_openloop" / "sig"
    fb = {"exp14": [(f"{f}{t}", s) for f in ("base", "highfb") for t in ("", "-fixed") for s in range(8)],
          "exp16": [(f"{f}-ac{a}", s) for f in ("base", "highfb") for a in ("0.001", "0.1") for s in range(8)]}
    feedback = {"groups": list(fb.values()), "dir": lambda r: s5, "label": lambda r: r.split("-")[0],
                "pair": lambda c: c}
    tw = [(f"{p}-{r}", s) for p in ("ol", "cl") for r in ("base", "highfb") for s in range(8)]
    twins = {"groups": [tw], "dir": lambda r: s22, "label": lambda r: r[:2], "pair": lambda c: (c[0][3:], c[1])}
    return {"feedback": feedback, "twins": twins}


def load_traj(lib, c, key):
    d = dict(np.load(lib["dir"](c[0]) / f"gru64_{c[0]}_s{c[1]}.npz"))
    Y = d[key].reshape(8, -1, d[key].shape[-1])
    return Y - Y.mean((0, 1))


def hankel(Y, D):
    """Y [C, T, n] -> [C, T-D+1, D*n] with rows [y_t, y_{t-1}, ...]."""
    T = Y.shape[1]
    return np.concatenate([Y[:, D - 1 - k:T - k] for k in range(D)], -1)


def fit(Ytr, D, r):
    H = hankel(Ytr, D)
    X = H.reshape(-1, H.shape[-1])
    _, _, Vt = np.linalg.svd(X - 0, full_matrices=False)
    P = Vt[:r].T                                                  # [D*n, r]
    Z = H @ P
    Z0, Z1 = Z[:, :-1].reshape(-1, r), Z[:, 1:].reshape(-1, r)
    A = np.linalg.lstsq(Z0, Z1, rcond=None)[0].T
    return A, P


def heldout_r2(Y, D, r):
    folds = [(0, 1), (2, 3), (4, 5), (6, 7)]
    num = den = 0.0
    n = Y.shape[-1]
    for f in folds:
        tr = [i for i in range(8) if i not in f]
        if r > D * n:
            return np.nan
        A, P = fit(Y[tr], D, r)
        H = hankel(Y[list(f)], D)                                 # [2, T', D*n]
        Z = H @ P
        Zp = Z[:, :-HORIZON]
        for _ in range(HORIZON):
            Zp = Zp @ A.T
        pred = (Zp @ P.T)[..., :n]
        true = H[:, HORIZON:, :n]
        num += np.sum((true - pred) ** 2); den += np.sum(true ** 2)
    return 1 - num / den


def tune(name, lib):
    nets = [c for g in lib["groups"] for c in g]
    grid = {}
    for D in DELAYS:
        for r in RANKS:
            vals = [heldout_r2(load_traj(lib, c, "nominal|natural|1|geometry/all"), D, r) for c in nets]
            grid[f"{D},{r}"] = float(np.nanmedian(vals)) if not np.all(np.isnan(vals)) else None
            print(name, D, r, grid[f"{D},{r}"], flush=True)
    best = max((k for k in grid if grid[k] is not None), key=lambda k: grid[k])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"tune_{name}.json").write_text(json.dumps({"grid": grid, "best": best, "horizon": HORIZON}, indent=1))
    print("best", best, grid[best])


def dsa_operator(Y, D, r):
    from rnn_sysid.estimators import dsa_adapter
    return dsa_adapter.fit_dmd(Y, n_delays=D, rank=r, device="cpu")["A_v"]


def compare(name, lib, angular, only=None, device="cuda"):
    from exp5_discrimination import d_eig_wasserstein
    best = json.loads((OUT / f"tune_{name}.json").read_text())["best"]
    settings = {"default (10, 16)": (10, 16), f"tuned ({best})": tuple(int(x) for x in best.split(","))}
    out = {}
    for sname, (D, r) in settings.items():
        if only and not sname.startswith(only.split('|')[0]):
            continue
        ops = {}
        for g in lib["groups"]:
            for c in g:
                for key in ("nominal|natural|0", "altered|natural|0", "nominal|natural|1"):
                    ops[(c, key)] = dsa_operator(load_traj(lib, c, f"{key}|geometry/all"), D, r)
        if angular:
            from rnn_sysid.estimators import dsa_adapter
            dist = lambda A, B: dsa_adapter.dsa_distance(A, B, device=device, iters=500)
        else:
            dist = d_eig_wasserstein
        for body in ("nominal", "altered"):
            if only and body != only.split("|")[1]:
                continue
            hits = []
            for g in lib["groups"]:
                for a in g:
                    cand = [b for b in g if lib["pair"](b) != lib["pair"](a)]
                    best_b = min(cand, key=lambda b: dist(ops[(a, f"{body}|natural|0")], ops[(b, "nominal|natural|1")]))
                    hits.append(int(lib["label"](best_b[0]) == lib["label"](a[0])))
            out[f"{sname}|{body}"] = {"all": sum(hits), "n": len(hits), "hits": hits}
            print(name, sname, body, sum(hits), "of", len(hits), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "_" + only.replace("|", "_").replace(" ", "") if only else ""
    (OUT / f"compare_{name}{'_angular' if angular else ''}{tag}.json").write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["tune", "compare"], required=True)
    ap.add_argument("--lib", choices=["feedback", "twins"], required=True)
    ap.add_argument("--angular", action="store_true")
    ap.add_argument("--only", default=None, help="'default|nominal', 'tuned|altered', ...")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    lib = libraries()[a.lib]
    if a.part == "tune":
        tune(a.lib, lib)
    else:
        compare(a.lib, lib, a.angular, a.only, a.device)


if __name__ == "__main__":
    main()
