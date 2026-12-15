"""Review 20: does hand variability during the hold (natural recordings, RMS deviation from the mean path) identify
graded feedback classes, not only open- vs closed-loop controllers? Same nearest-network rule as review12 / exp24.
Libraries: exp14 + exp16 (base vs force-trained, 64 networks, neighbours within each 32-network library) and
exp24 (base vs sensory-noise-trained, 24 networks). Writes results/handvar_check.json.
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
from analyze_review12 import LIBS  # noqa: E402

GROUPS = {"force-trained": list(LIBS.values()), "sensory-noise": [[(64, r, s) for r in ("base", "lowfb") for s in range(12)]]}
fb = lambda c: c[1].split("-")[0]
out = {}
for name, groups in GROUPS.items():
    for body in ("nominal", "altered"):
        hits = []; hits_ss = []; med = {}
        for nets in groups:
            meta = {c: json.loads((e5.OUT / "sig" / f"{e5.tag_of(*c)}_meta.json").read_text()) for c in nets}
            hd = {c: meta[c][f"{body}|natural|0"]["hand_dev_rms_mm"] for c in nets}
            hl = {c: meta[c]["nominal|natural|1"]["hand_dev_rms_mm"] for c in nets}
            for c in nets: med.setdefault(fb(c), []).append(hd[c])
            for a in nets:
                b = min((x for x in nets if x != a), key=lambda x: abs(hd[a] - hl[x]))
                hits.append(int(fb(b) == fb(a)))
                b2 = min((x for x in nets if x[2] != a[2]), key=lambda x: abs(hd[a] - hl[x]))
                hits_ss.append(int(fb(b2) == fb(a)))
        out[f"{name}|{body}"] = {"hits": sum(hits), "n": len(hits), "p_one_sided": binomtest(sum(hits), len(hits), 0.5, alternative="greater").pvalue, "hits same seed excluded": sum(hits_ss),
                                 "median_mm": {k: float(np.median(v)) for k, v in med.items()}}
        print(name, body, out[f"{name}|{body}"], flush=True)
(ROOT / "results" / "handvar_check.json").write_text(json.dumps(out, indent=1))
