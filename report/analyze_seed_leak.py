"""Review 24: does seed matching inflate the held-out feedback results? In exp14 / exp16 each seed appears in two
cells with the same feedback label (timing or penalty differs). Rerun the nearest-network rule excluding every network
with the animal's seed (not only its own network). Writes results/seed_leak_check.json.
"""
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
from analyze_review12 import LIBS, MEASURES  # noqa: E402
MEASURES = dict(MEASURES, **{"DSA": ("natural", "DSA/all"), "neural geometry": ("natural", "geometry/all")})

fb = lambda c: c[1].split("-")[0]
out = {}
for body in ("nominal", "altered"):
    for m, (cond, name) in MEASURES.items():
        res = {}
        for rule in ("own excluded", "same seed excluded"):
            hits = []
            for lib, nets in LIBS.items():
                sigs = {c: dict(np.load(e5.OUT / "sig" / f"{e5.tag_of(*c)}.npz")) for c in nets}
                for a in nets:
                    cand = [b for b in nets if b != a and (rule == "own excluded" or b[2] != a[2])]
                    b = min(cand, key=lambda b: f14.dist(sigs, a, b, body, cond, name))
                    hits.append(int(fb(b) == fb(a)))
            res[rule] = hits
        out[f"{body}|{m}"] = {r: sum(h) for r, h in res.items()}
        print(body, m, out[f"{body}|{m}"], flush=True)
        out[f"{body}|{m}|hits"] = res
# paired tests under the stricter rule
K = "EMG kernel, IV (protocol)"
for body in ("nominal", "altered"):
    k = out[f"{body}|{K}|hits"]["same seed excluded"]
    for other in ("natural behavior", "hand response to force noise, hold"):
        o = out[f"{body}|{other}|hits"]["same seed excluded"]
        b, c = sum(x and not y for x, y in zip(k, o)), sum(y and not x for x, y in zip(k, o))
        out[f"mcnemar|{body}|{other}"] = {"kernel": sum(k), "other": sum(o), "p": binomtest(b, b + c, 0.5).pvalue if b + c else 1.0}
        print("mcnemar", body, other, out[f"mcnemar|{body}|{other}"])
(ROOT / "results" / "seed_leak_check.json").write_text(json.dumps(out, indent=1))
