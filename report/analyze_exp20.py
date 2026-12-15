"""Exp 20: feedback-regime identification without controlled kinematic perturbations.
Rule (fixed in exp_20_motor_noise_2026-11-02.md): feedback regime of the nearest library network (own excluded, within
its own 32-network library; exp14 and exp16 libraries, 64 networks). Motor-noise settings from results/exp20_motor;
baselines from the exp5 sigs: no perturbation ("none"), neural stimulation ("stim"), hand-force noise ("force").
Writes results/exp20_motor.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.argv = [sys.argv[0], "8"]
import exp5_discrimination as e5  # noqa: E402
import exp14_factorial as f14  # noqa: E402

LIBS = {"exp14": [(64, f"{fb}{t}", s) for fb in ("base", "highfb") for t in ("", "-fixed") for s in range(8)],
        "exp16": [(64, f"{fb}-ac{ac}", s) for fb in ("base", "highfb") for ac in ("0.001", "0.1") for s in range(8)]}
NAT = {"EMG kernel (least squares)": "ctrl_emg_ols/post", "natural behavior": "behavior/all", "DSA": "DSA/all",
       "neural geometry": "geometry/all"}
PERT = {"EMG kernel (IV)": "ctrl_emg_iv/post", "EMG kernel (least squares)": "ctrl_emg_ols/post", "hand response": "pert_behavior/post"}
SETTINGS = {"none": ("natural", NAT), "stim": ("stim", PERT), "force": ("force", PERT),
            **{s: ("natural", NAT) for s in ("add0.01", "add0.03", "add0.1", "mult0.3", "mult1")}}


def main():
    fb = lambda c: c[1].split("-")[0]
    out = {}
    for name, (cond, measures) in SETTINGS.items():
        d = e5.OUT / "sig" if name in ("none", "stim", "force") else ROOT / "results" / "exp20_motor" / name / "sig"
        if name not in ("none", "stim", "force"):
            meta = [json.loads((d / f"{e5.tag_of(*c)}_meta.json").read_text()) for nets in LIBS.values() for c in nets]
            out[f"{name}|hand_dev_mm"] = float(np.median([m["nominal|natural|0"]["hand_dev_rms_mm"] for m in meta]))
        for body in ("nominal", "altered"):
            for m, key in measures.items():
                hits = []
                for nets in LIBS.values():
                    sigs = {c: dict(np.load(d / f"{e5.tag_of(*c)}.npz")) for c in nets}
                    hits += [int(fb(min((f14.dist(sigs, a, b, body, cond, key), b) for b in nets if b != a)[1]) == fb(a)) for a in nets]
                out[f"{name}|{body}|{m}"] = {"all": sum(hits), "exp14": sum(hits[:32]), "exp16": sum(hits[32:]), "hits": hits}
                print(name, body, m, sum(hits), flush=True)
    # paired tests: each motor setting's kernel against no perturbation and against the force-noise IV kernel
    for name in ("add0.01", "add0.03", "add0.1", "mult0.3", "mult1", "stim"):
        k = "EMG kernel (least squares)"
        for body in ("nominal", "altered"):
            x = out[f"{name}|{body}|{k}"]["hits"]
            for ref, rk in (("none", k), ("force", "EMG kernel (IV)")):
                y = out[f"{ref}|{body}|{rk}"]["hits"]
                b = sum(i and not j for i, j in zip(x, y)); c = sum(j and not i for i, j in zip(x, y))
                out[f"mcnemar|{name}|{body}|vs {ref}"] = {"this_only": b, "ref_only": c, "p": binomtest(b, b + c, 0.5).pvalue if b + c else 1.0}
    (ROOT / "results" / "exp20_motor.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        if k.startswith("mcnemar") or k.endswith("hand_dev_mm"):
            print(k, v)


if __name__ == "__main__":
    main()
