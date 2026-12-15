"""Exp 19: feedback-regime identification when the animal's body differs from the model's in several ways.
Rule (fixed in exp_19_body_changes_2026-11-02.md): feedback regime of the nearest library network (own excluded, within
its own 32-network library), animal on a changed body (results/exp19_bodies/<body>/sig, "altered|...|0"), library on
the nominal body (exp5 sig, "nominal|...|1"). Paired exact McNemar tests of the IV kernel against the other measures,
pooled over both libraries (64 networks). Writes results/exp19_bodies.json.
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
BODIES = ("inertia0.75", "inertia2", "damp0.1", "damp0.3")
MEASURES = {"EMG kernel (IV)": ("force", "ctrl_emg_iv/post"), "EMG kernel (least squares)": ("force", "ctrl_emg_ols/post"),
            "hand response": ("force", "pert_behavior/post"), "natural behavior": ("natural", "behavior/all")}
K = "EMG kernel (IV)"


def main():
    fb = lambda c: c[1].split("-")[0]
    lib_sig = {c: dict(np.load(e5.OUT / "sig" / f"{e5.tag_of(*c)}.npz")) for nets in LIBS.values() for c in nets}
    out = {}
    for body in BODIES:
        d = ROOT / "results" / "exp19_bodies" / body / "sig"
        ani = {c: dict(np.load(d / f"{e5.tag_of(*c)}.npz")) for c in lib_sig}
        meta = [json.loads((d / f"{e5.tag_of(*c)}_meta.json").read_text()) for c in lib_sig]
        out[f"{body}|hand_dev_mm"] = float(np.median([m["altered|force|0"]["hand_dev_rms_mm"] for m in meta]))
        hits = {}
        for m, (cond, name) in MEASURES.items():
            hits[m] = []
            for lib, nets in LIBS.items():
                for a in nets:
                    sigs = {**{b: lib_sig[b] for b in nets}, a: {**lib_sig[a], **ani[a]}}
                    best = min((f14.dist(sigs, a, b, "altered", cond, name), b) for b in nets if b != a)[1]
                    hits[m].append(int(fb(best) == fb(a)))
            out[f"{body}|{m}"] = {"all": sum(hits[m]), "exp14": sum(hits[m][:32]), "exp16": sum(hits[m][32:]), "hits": hits[m]}
        for m in MEASURES:
            if m == K:
                continue
            b = sum(x and not y for x, y in zip(hits[K], hits[m])); c = sum(y and not x for x, y in zip(hits[K], hits[m]))
            out[f"{body}|mcnemar|{m}"] = {"kernel_only": b, "other_only": c, "p": binomtest(b, b + c, 0.5).pvalue if b + c else 1.0}
        print(body, {m: out[f"{body}|{m}"]["all"] for m in MEASURES}, {m: round(out[f"{body}|mcnemar|{m}"]["p"], 4) for m in MEASURES if m != K})
    (ROOT / "results" / "exp19_bodies.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
