"""Exp 21: motor noise as the perturbation under freely-moving recording conditions.
Rule (fixed in exp_21_freely_moving_2026-11-02.md): as exp 20 (least-squares sensory-to-EMG kernel, post-reach hold,
nearest network within its own library, 64 networks), compared by paired exact McNemar tests with the matching exp20
setting and with force noise (IV kernel). Writes results/exp21_freely.json.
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
MEAS = {"EMG kernel (least squares)": "ctrl_emg_ols/post", "natural behavior": "behavior/all", "DSA": "DSA/all"}
REF = {"add0.1_meas": "add0.1", "mult0.3_meas": "mult0.3", "slow0.1": "add0.1", "slow0.1_meas": "slow0.1", "none_meas": "none"}
K = "EMG kernel (least squares)"


def main():
    fb = lambda c: c[1].split("-")[0]
    e20 = json.loads((ROOT / "results" / "exp20_motor.json").read_text())
    out = {}
    for name in REF:
        d = ROOT / "results" / "exp21_freely" / name / "sig"
        meta = [json.loads((d / f"{e5.tag_of(*c)}_meta.json").read_text()) for nets in LIBS.values() for c in nets]
        out[f"{name}|hand_dev_mm"] = float(np.median([m["nominal|natural|0"]["hand_dev_rms_mm"] for m in meta]))
        for body in ("nominal", "altered"):
            for m, key in MEAS.items():
                hits = []
                for nets in LIBS.values():
                    sigs = {c: dict(np.load(d / f"{e5.tag_of(*c)}.npz")) for c in nets}
                    hits += [int(fb(min((f14.dist(sigs, a, b, body, "natural", key), b) for b in nets if b != a)[1]) == fb(a)) for a in nets]
                out[f"{name}|{body}|{m}"] = {"all": sum(hits), "hits": hits}
                print(name, body, m, sum(hits), flush=True)
    for name, ref in REF.items():
        for body in ("nominal", "altered"):
            x = out[f"{name}|{body}|{K}"]["hits"]
            for rname, y in ((ref, (out if ref in REF else e20)[f"{ref}|{body}|{K}"]["hits"]),
                             ("force", e20[f"force|{body}|EMG kernel (IV)"]["hits"])):
                b = sum(i and not j for i, j in zip(x, y)); c = sum(j and not i for i, j in zip(x, y))
                out[f"mcnemar|{name}|{body}|vs {rname}"] = {"this_only": b, "ref_only": c, "ref": sum(y), "p": binomtest(b, b + c, 0.5).pvalue if b + c else 1.0}
                print(f"mcnemar|{name}|{body}|vs {rname}", out[f"mcnemar|{name}|{body}|vs {rname}"], flush=True)
    (ROOT / "results" / "exp21_freely.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
