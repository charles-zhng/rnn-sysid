"""Check requested by blind review 12: does the hand's response to the force noise identify the feedback regime as well
as the IV sensory-to-EMG kernel on the two held-out factorial libraries?
Libraries: exp14 (feedback x cue timing) and exp16 (feedback x activity penalty), GRU-64, seeds 0-7, 32 networks each.
Rule: feedback regime of the nearest library network (own excluded), as in sections 2.12 and 2.14 of the paper.
Reported for all 32 animals and for the 16 networks trained after each rule was fixed (exp14: seeds 4-7; exp16: the
highfb networks). Writes results/review12_checks.json.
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

LIBS = {"exp14": [(64, f"{fb}{t}", s) for fb in ("base", "highfb") for t in ("", "-fixed") for s in range(8)],
        "exp16": [(64, f"{fb}-ac{ac}", s) for fb in ("base", "highfb") for ac in ("0.001", "0.1") for s in range(8)]}
NEW = {"exp14": lambda c: c[2] >= 4, "exp16": lambda c: c[1].startswith("highfb")}
MEASURES = {"EMG kernel, IV (protocol)": ("force", "ctrl_emg_iv/post"), "EMG kernel, least squares": ("force", "ctrl_emg_ols/post"),
            "hand response to force noise, hold": ("force", "pert_behavior/post"),
            "hand response to force noise, whole trial": ("force", "pert_behavior/all"), "natural behavior": ("natural", "behavior/all")}


def main():
    out = {}
    for lib, nets in LIBS.items():
        sigs = {c: dict(np.load(e5.OUT / "sig" / f"{e5.tag_of(*c)}.npz")) for c in nets}
        fb = lambda c: c[1].split("-")[0]
        for body in ("nominal", "altered"):
            for m, (cond, name) in MEASURES.items():
                hits = []
                for a in nets:
                    d = [(f14.dist(sigs, a, b, body, cond, name), b) for b in nets if b != a]
                    hits.append(fb(min(d, key=lambda x: x[0])[1]) == fb(a))
                new = [h for h, a in zip(hits, nets) if NEW[lib](a)]
                out[f"{lib}|{body}|{m}"] = {"all": int(sum(hits)), "new": int(sum(new)), "n": len(hits), "n_new": len(new),
                                             "hits": [int(h) for h in hits]}
                print(lib, body, m, out[f"{lib}|{body}|{m}"])
    # Review 13: paired exact McNemar test of the IV kernel against each other measure (two-sided, discordant pairs).
    from scipy.stats import binomtest
    K = "EMG kernel, IV (protocol)"
    for other in ("natural behavior", "hand response to force noise, hold", "EMG kernel, least squares"):
        for body in ("nominal", "altered"):
            for libs in (("exp14",), ("exp16",), ("exp14", "exp16")):
                k = sum((out[f"{lb}|{body}|{K}"]["hits"] for lb in libs), [])
                o = sum((out[f"{lb}|{body}|{other}"]["hits"] for lb in libs), [])
                b, c = sum(x and not y for x, y in zip(k, o)), sum(y and not x for x, y in zip(k, o))
                pv = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
                key = f"mcnemar|{'+'.join(libs)}|{body}|{other}"
                out[key] = {"kernel_only": b, "other_only": c, "p": pv, "kernel": sum(k), "other": sum(o), "n": len(k)}
                print(key, out[key])
    (ROOT / "results" / "review12_checks.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
