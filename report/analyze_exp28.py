"""Exp 28 (rule and prediction in exp_28_dimensionality_penalty_2026-11-03.md). New baseline GRU-64 networks, activity cost
0.001 / 0.1, seeds 8-13. Rule: participation ratio (PR) of the condition-averaged recorded activity above the midpoint of the
two library class medians (exp16 baseline networks, seeds 0-7, nominal body) -> penalty 0.1. Also nearest-network geometry and
natural behavior against the same library. Writes results/exp28_dimensionality.json."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments")); sys.path.insert(0, str(ROOT / "report"))
sys.argv = [sys.argv[0], "8"]
import exp5_discrimination as e5  # noqa: E402
import exp14_factorial as f14  # noqa: E402

T = 259 - 70
LIB = [(64, f"base-ac{ac}", s) for ac in ("0.001", "0.1") for s in range(8)]
NEW = [(64, f"base-ac{ac}", s) for ac in ("0.001", "0.1") for s in range(8, 14)]
pen = lambda c: c[1].split("-ac")[1]
sigs = {c: dict(np.load(e5.OUT / "sig" / f"{e5.tag_of(*c)}.npz")) for c in LIB + NEW}


def pr(X):
    Y = X.reshape(X.shape[0] // T, T, -1); Y = Y - Y.mean((0, 1))
    ev = np.linalg.eigvalsh(np.cov(Y.reshape(-1, Y.shape[-1]).T))
    return float(ev.sum() ** 2 / (ev ** 2).sum())


lib_pr = {c: pr(sigs[c]["nominal|natural|0|geometry/all"]) for c in LIB}
med = {p: float(np.median([v for c, v in lib_pr.items() if pen(c) == p])) for p in ("0.001", "0.1")}
thr = (med["0.001"] + med["0.1"]) / 2
out = {"library medians": med, "threshold": thr}
print("library medians", med, "threshold", round(thr, 3))
for body in ("nominal", "altered"):
    v = {c: pr(sigs[c][f"{body}|natural|0|geometry/all"]) for c in NEW}
    hits = [int(("0.1" if v[c] > thr else "0.001") == pen(c)) for c in NEW]
    out[f"{body}|participation ratio rule"] = {"hits": sum(hits), "n": 12, "p_one_sided": binomtest(sum(hits), 12, 0.5, alternative="greater").pvalue,
                                               "values": {e5.tag_of(*c): v[c] for c in NEW}}
    print(body, "PR rule", sum(hits), "of 12", flush=True)
    for m, (cond, name) in {"neural geometry": ("natural", "geometry/all"), "natural behavior": ("natural", "behavior/all")}.items():
        h = [int(pen(min(LIB, key=lambda b: f14.dist(sigs, a, b, body, cond, name))) == pen(a)) for a in NEW]
        out[f"{body}|{m}"] = {"hits": sum(h), "n": 12}
        print(body, m, sum(h), "of 12", flush=True)
out["P1"] = all(out[f"{b}|participation ratio rule"]["hits"] >= 10 for b in ("nominal", "altered"))
print("P1", out["P1"])
(ROOT / "results" / "exp28_dimensionality.json").write_text(json.dumps(out, indent=1))
