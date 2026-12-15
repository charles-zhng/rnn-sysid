"""Review 43: a one-number behavioral baseline for the Exp 28 dimensionality test, with the same cutoff rule (midpoint of
the two class medians in the 16 earlier baseline networks, applied to the 12 new ones). Scalars from the condition-averaged
unperturbed recording (behavior/all = 100 x hand path [8, 189, 2] then muscle commands [8, 189, 6]): effort (mean squared
command), mean command, peak hand speed, and the participation ratio of the muscle commands. Post hoc.
Writes results/exp28_behavior_scalar.json."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.argv = [sys.argv[0], "8"]
import exp5_discrimination as e5  # noqa: E402
T = 189
LIB = [(64, f"base-ac{ac}", s) for ac in ("0.001", "0.1") for s in range(8)]
NEW = [(64, f"base-ac{ac}", s) for ac in ("0.001", "0.1") for s in range(8, 14)]
pen = lambda c: c[1].split("-ac")[1]
sigs = {c: dict(np.load(e5.OUT / "sig" / f"{e5.tag_of(*c)}.npz")) for c in LIB + NEW}
def parts(v):
    nh = 8 * (T + 2) * 2; hand = v[:nh].reshape(8, T + 2, 2) / 100; u = v[nh:].reshape(8, T + 1, 6); return hand, u
def pr(X):
    X = X.reshape(-1, X.shape[-1]); X = X - X.mean(0); ev = np.linalg.eigvalsh(np.cov(X.T)); return float(ev.sum() ** 2 / (ev ** 2).sum())
SC = {"effort (mean squared command)": lambda h, u: float((u ** 2).mean()), "mean command": lambda h, u: float(u.mean()),
      "peak hand speed": lambda h, u: float(np.linalg.norm(np.diff(h, axis=1), axis=-1).max(1).mean() / 0.01),
      "muscle-command participation ratio": lambda h, u: pr(u)}
out = {}
for name, f in SC.items():
    for body in ("nominal", "altered"):
        val = lambda c, b: f(*parts(sigs[c][f"{b}|natural|0|behavior/all"]))
        lib = {c: val(c, "nominal") for c in LIB}
        med = {p: float(np.median([v for c, v in lib.items() if pen(c) == p])) for p in ("0.001", "0.1")}
        thr = (med["0.001"] + med["0.1"]) / 2; hi = "0.1" if med["0.1"] > med["0.001"] else "0.001"; lo = "0.001" if hi == "0.1" else "0.1"
        hits = sum(int((hi if val(c, body) > thr else lo) == pen(c)) for c in NEW)
        out[f"{body}|{name}"] = {"hits": hits, "n": 12, "medians": med, "p_one_sided": binomtest(hits, 12, 0.5, alternative="greater").pvalue}
        print(body, name, hits, "of 12", med, flush=True)
(ROOT / "results" / "exp28_behavior_scalar.json").write_text(json.dumps(out, indent=1))
