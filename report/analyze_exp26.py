"""Exp 26 confirmation (rule and predictions in exp_26_geometry_penalty_confirm_2026-11-03.md).
Animals: new force-trained networks, activity cost 0.001 / 0.1, seeds 8-13. Library: exp16 force-trained networks,
seeds 0-7. Writes results/exp26_geometry.json."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.argv = [sys.argv[0], "8"]
import exp5_discrimination as e5  # noqa: E402
import exp14_factorial as f14  # noqa: E402

LIB = [(64, f"highfb-ac{ac}", s) for ac in ("0.001", "0.1") for s in range(8)]
NEW = [(64, f"highfb-ac{ac}", s) for ac in ("0.001", "0.1") for s in range(8, 14)]
pen = lambda c: c[1].split("-ac")[1]
MEAS = {"neural geometry": ("natural", "geometry/all"), "natural behavior": ("natural", "behavior/all"), "DSA": ("natural", "DSA/all"),
        "EMG kernel (IV)": ("force", "ctrl_emg_iv/post"), "hand response": ("force", "pert_behavior/post")}
sigs = {c: dict(np.load(e5.OUT / "sig" / f"{e5.tag_of(*c)}.npz")) for c in LIB + NEW}
out = {}
for body in ("nominal", "altered"):
    for m, (cond, name) in MEAS.items():
        hits = [int(pen(min(LIB, key=lambda b: f14.dist(sigs, a, b, body, cond, name))) == pen(a)) for a in NEW]
        out[f"{body}|{m}"] = {"hits": sum(hits), "n": len(hits), "p_one_sided": binomtest(sum(hits), len(hits), 0.5, alternative="greater").pvalue}
        print(body, m, sum(hits), "of", len(hits), flush=True)
out["P1"] = all(out[f"{b}|neural geometry"]["hits"] >= 10 for b in ("nominal", "altered"))
out["P2"] = out["nominal|natural behavior"]["hits"] <= 8
print("P1", out["P1"], "P2", out["P2"])
(ROOT / "results" / "exp26_geometry.json").write_text(json.dumps(out, indent=1))
