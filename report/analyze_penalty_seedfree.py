"""Review 27/28: is the failure to detect the activity penalty an artifact of seeds shared across objectives?
exp16 library (feedback x activity penalty 0.001 / 0.1, seeds 0-7, 32 GRU-64 networks). Nearest-network rule for the
penalty label, with (a) own network excluded and (b) every network with the animal's seed excluded, so no candidate
shares a seed. Writes results/penalty_seedfree.json.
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
from analyze_review12 import LIBS  # noqa: E402

NETS = LIBS["exp16"]
pen = lambda c: c[1].split("-ac")[1]
MEAS = {"natural behavior": ("natural", "behavior/all"), "neural geometry": ("natural", "geometry/all"), "DSA": ("natural", "DSA/all"),
        "EMG kernel (IV)": ("force", "ctrl_emg_iv/post"), "hand response": ("force", "pert_behavior/post"),
        "neural geometry, hold": ("natural", "geometry/post"), "DSA, hold": ("natural", "DSA/post")}
sigs = {c: dict(np.load(e5.OUT / "sig" / f"{e5.tag_of(*c)}.npz")) for c in NETS}
out = {}
for body in ("nominal", "altered"):
    for m, (cond, name) in MEAS.items():
        if f"{body}|{cond}|0|{name}" not in sigs[NETS[0]]:
            continue
        r = {}
        for rule in ("own excluded", "same seed excluded"):
            hits = []
            for a in NETS:
                cand = [b for b in NETS if b != a and (rule == "own excluded" or b[2] != a[2])]
                b = min(cand, key=lambda b: f14.dist(sigs, a, b, body, cond, name))
                hits.append(int(pen(b) == pen(a)))
            r[rule] = sum(hits)
        r["p_seedfree"] = binomtest(r["same seed excluded"], 32, 0.5, alternative="greater").pvalue
        out[f"{body}|{m}"] = r
        print(body, m, r, flush=True)
(ROOT / "results" / "penalty_seedfree.json").write_text(json.dumps(out, indent=1))
