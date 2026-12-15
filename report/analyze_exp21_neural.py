"""Review 23: under freely-moving recording (exp 21 settings), do neural measures of the response to natural motor
variability identify the feedback regime? Neural least-squares regression on sensory history (per phase, as in
Fig 6), neural geometry, and the EMG kernel for reference. Same rule as exp 21. Writes results/exp21_neural.json.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments")); sys.path.insert(0, str(ROOT / "report"))
sys.argv = [sys.argv[0], "8"]
import exp5_discrimination as e5  # noqa: E402
from analyze_exp21 import LIBS  # noqa: E402

MEAS = {"neurons on sensory history (least squares)": "ctrl_neural_ols/post", "neural geometry": "geometry/all",
        "EMG kernel (least squares)": "ctrl_emg_ols/post"}
fb = lambda c: c[1].split("-")[0]


def dist(fam, A, B):
    if fam.startswith("ctrl_neural"):
        return e5.d_kernel_neural(A, B)
    if fam == "geometry":
        return e5.d_cka(A, B)
    return e5.d_euclid(A, B)


out = {}
for name in ("none_meas", "add0.1_meas", "mult0.3_meas", "slow0.1_meas"):
    d = ROOT / "results" / "exp21_freely" / name / "sig"
    for body in ("nominal", "altered"):
        for m, key in MEAS.items():
            hits = []
            for nets in LIBS.values():
                sigs = {c: dict(np.load(d / f"{e5.tag_of(*c)}.npz")) for c in nets}
                ka, kb = f"{body}|natural|0|{key}", f"nominal|natural|1|{key}"
                if ka not in sigs[nets[0]]:
                    break
                for a in nets:
                    b = min((x for x in nets if x != a), key=lambda x: dist(key.split("/")[0], sigs[a][ka], sigs[x][kb]))
                    hits.append(int(fb(b) == fb(a)))
            out[f"{name}|{body}|{m}"] = {"hits": sum(hits), "n": len(hits)}
            print(name, body, m, sum(hits), "of", len(hits), flush=True)
(ROOT / "results" / "exp21_neural.json").write_text(json.dumps(out, indent=1))
