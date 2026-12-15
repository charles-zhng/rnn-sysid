"""Exp 17: feedback-regime identification vs force-noise amplitude and private neural noise.
Rule (fixed in exp_17_amplitude_noise_2026-11-02.md): feedback regime of the nearest library network, own excluded, on the
feedback x cue-timing library (exp14, 32 GRU-64 networks). The 3 N baseline comes from results/exp5_discrimination/sig.
Writes results/exp17_amplitude.json.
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
SETTINGS = {"force0.3": ["force"], "force1": ["force"], "base3N": ["force", "natural"], "force9": ["force"], "eps4x": ["force", "natural"]}
MEASURES = {"force": {"EMG kernel (IV)": "ctrl_emg_iv/post", "EMG kernel (least squares)": "ctrl_emg_ols/post",
                      "hand response": "pert_behavior/post"},
            "natural": {"natural behavior": "behavior/all", "DSA": "DSA/all", "neural geometry": "geometry/all"}}


def main():
    fb = lambda c: c[1].split("-")[0]
    out = {}
    for name, conds in SETTINGS.items():
        d = e5.OUT / "sig" if name == "base3N" else ROOT / "results" / "exp17_amplitude" / name / "sig"
        sigs = {c: dict(np.load(d / f"{e5.tag_of(*c)}.npz")) for c in NETS}
        meta = [json.loads((d / f"{e5.tag_of(*c)}_meta.json").read_text()) for c in NETS]
        out[f"{name}|hand_dev_mm"] = float(np.median([m["nominal|force|0"]["hand_dev_rms_mm"] for m in meta]))
        for body in ("nominal", "altered"):
            for cond in conds:
                for m, key in MEASURES[cond].items():
                    hits = [fb(min((f14.dist(sigs, a, b, body, cond, key), b) for b in NETS if b != a)[1]) == fb(a) for a in NETS]
                    out[f"{name}|{body}|{m}"] = int(sum(hits))
    (ROOT / "results" / "exp17_amplitude.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, v)


if __name__ == "__main__":
    main()
