"""Post hoc companion to Exp 28: the participation-ratio rule applied to the 12 new force-trained networks of Exp 26
(highfb, activity cost 0.001 / 0.1, seeds 8-13). These networks were already analysed by geometry before this rule
existed, so the cutoff here is chosen after the fact. Two cutoffs: the midpoint of the force-trained s0-7 medians, and
the baseline cutoff of Exp 28. Writes results/exp28_forcetrained_posthoc.json."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.argv = [sys.argv[0], "8"]
import exp5_discrimination as e5  # noqa: E402

T = 259 - 70
LIB = [(64, f"highfb-ac{ac}", s) for ac in ("0.001", "0.1") for s in range(8)]
NEW = [(64, f"highfb-ac{ac}", s) for ac in ("0.001", "0.1") for s in range(8, 14)]
pen = lambda c: c[1].split("-ac")[1]
sigs = {c: dict(np.load(e5.OUT / "sig" / f"{e5.tag_of(*c)}.npz")) for c in LIB + NEW}


def pr(X):
    Y = X.reshape(X.shape[0] // T, T, -1); Y = Y - Y.mean((0, 1))
    ev = np.linalg.eigvalsh(np.cov(Y.reshape(-1, Y.shape[-1]).T))
    return float(ev.sum() ** 2 / (ev ** 2).sum())


lib_pr = {c: pr(sigs[c]["nominal|natural|0|geometry/all"]) for c in LIB}
med = {p: float(np.median([v for c, v in lib_pr.items() if pen(c) == p])) for p in ("0.001", "0.1")}
base_thr = json.loads((ROOT / "results" / "exp28_dimensionality.json").read_text())["threshold"]
out = {"force-trained medians": med}
for name, thr in (("force-trained cutoff", (med["0.001"] + med["0.1"]) / 2), ("baseline cutoff", base_thr)):
    for body in ("nominal", "altered"):
        v = {c: pr(sigs[c][f"{body}|natural|0|geometry/all"]) for c in NEW}
        hits = sum(int(("0.1" if v[c] > thr else "0.001") == pen(c)) for c in NEW)
        out[f"{name}|{body}"] = {"threshold": thr, "hits": hits, "n": 12}
        print(name, body, round(thr, 3), hits, "of 12", flush=True)
(ROOT / "results" / "exp28_forcetrained_posthoc.json").write_text(json.dumps(out, indent=1))
