"""Review 29: what does the activity penalty change in the population activity that neural geometry (CKA) sees?
Force-trained (exp16 seeds 0-7 + exp26 seeds 8-13) and baseline (exp16 seeds 0-7) GRU-64 networks, penalty 0.001 vs 0.1.
Properties of the condition-averaged activity of the 32 recorded units (natural recording, nominal body, whole trial):
participation ratio, share of variance in the first PC, and share of variance that is the same for every target
(condition-independent). Also: exact McNemar test of geometry vs natural behavior on the Exp 26 animals.
Writes results/penalty_geometry.json."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import binomtest, mannwhitneyu
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.argv = [sys.argv[0], "8"]
import exp5_discrimination as e5  # noqa: E402
import exp14_factorial as f14  # noqa: E402

T = 259 - 70
FT = [(64, f"highfb-ac{ac}", s) for ac in ("0.001", "0.1") for s in range(14)]
BASE = [(64, f"base-ac{ac}", s) for ac in ("0.001", "0.1") for s in range(8)]
pen = lambda c: c[1].split("-ac")[1]
sigs = {c: dict(np.load(e5.OUT / "sig" / f"{e5.tag_of(*c)}.npz")) for c in FT + BASE}


def props(X):
    C = X.shape[0] // T
    Y = X.reshape(C, T, -1); Y = Y - Y.mean((0, 1))
    ev = np.linalg.eigvalsh(np.cov(Y.reshape(-1, Y.shape[-1]).T))[::-1]
    tot = (Y ** 2).sum()
    return {"participation ratio": float(ev.sum() ** 2 / (ev ** 2).sum()), "first-PC share": float(ev[0] / ev.sum()),
            "condition-independent share": float((Y.mean(0, keepdims=True).repeat(C, 0) ** 2).sum() / tot)}


out = {}
for grp, nets in (("force-trained", FT), ("baseline", BASE)):
    P = {c: props(sigs[c]["nominal|natural|0|geometry/all"]) for c in nets}
    out[f"{grp}|per network"] = [{"penalty": pen(c), "seed": c[2], **P[c]} for c in nets]
    for k in next(iter(P.values())):
        lo = [P[c][k] for c in nets if pen(c) == "0.001"]; hi = [P[c][k] for c in nets if pen(c) == "0.1"]
        u = mannwhitneyu(hi, lo)
        out[f"{grp}|{k}"] = {"median 0.001": float(np.median(lo)), "median 0.1": float(np.median(hi)),
                             "AUC (0.1 > 0.001)": float(u.statistic / (len(lo) * len(hi))), "p": float(u.pvalue), "n": [len(lo), len(hi)]}
        print(grp, k, out[f"{grp}|{k}"], flush=True)

# Exp 26 paired test, geometry vs natural behavior
LIB = [c for c in FT if c[2] < 8]; NEW = [c for c in FT if c[2] >= 8]
for body in ("nominal", "altered"):
    hit = {}
    for m, (cond, name) in {"geometry": ("natural", "geometry/all"), "behavior": ("natural", "behavior/all")}.items():
        hit[m] = np.array([pen(min(LIB, key=lambda b: f14.dist(sigs, a, b, body, cond, name))) == pen(a) for a in NEW])
    b = int((hit["geometry"] & ~hit["behavior"]).sum()); c = int((~hit["geometry"] & hit["behavior"]).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    out[f"mcnemar exp26|{body}"] = {"geometry only": b, "behavior only": c, "p_exact_two_sided": float(p)}
    print(body, out[f"mcnemar exp26|{body}"])
(ROOT / "results" / "penalty_geometry.json").write_text(json.dumps(out, indent=1))
