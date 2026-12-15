"""Exp 18: feedback-regime identification when the animal has a spinal stretch reflex.
Rule (fixed in exp_18_spinal_reflex_2026-11-02.md): feedback regime of the nearest library network, own excluded, on the
feedback x cue-timing library (32 GRU-64 networks). Animals have reflex gain G0; libraries have no reflex, G0, G0/2 or 2 G0.
Writes results/exp18_spinal.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.argv = [sys.argv[0], "8"]
import exp5_discrimination as e5  # noqa: E402
import exp14_factorial as f14  # noqa: E402

NETS = f14.NETS
DIRS = {"none": e5.OUT / "sig", **{k: ROOT / "results" / "exp18_spinal" / k / "sig" for k in ("reflex_half", "reflex", "reflex_double")}}
MEASURES = {"EMG kernel (IV)": "ctrl_emg_iv/post", "EMG kernel (least squares)": "ctrl_emg_ols/post", "hand response": "pert_behavior/post"}


def main():
    sigs = {k: {c: dict(np.load(d / f"{e5.tag_of(*c)}.npz")) for c in NETS} for k, d in DIRS.items()}
    fb = lambda c: c[1].split("-")[0]
    out = {}
    for lib in DIRS:
        for body in ("nominal", "altered"):
            for m, key in MEASURES.items():
                hits = []
                for a in NETS:
                    A = sigs["reflex"][a][f"{body}|force|0|{key}"]
                    d = [(e5.d_euclid(A, sigs[lib][b][f"nominal|force|1|{key}"]), b) for b in NETS if b != a]
                    hits.append(fb(min(d, key=lambda x: x[0])[1]) == fb(a))
                out[f"library {lib}|{body}|{m}"] = int(sum(hits))
                print(lib, body, m, int(sum(hits)))
    (ROOT / "results" / "exp18_spinal.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
