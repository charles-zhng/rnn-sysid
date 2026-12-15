"""Exp 30: can the nearest-model rule say "no match"? Library = GRU-64 baseline (s0-11) + force-trained (s0-7).
Out-of-library animals = sensory-noise-trained (s0-11) and 50 ms sensory delay (base-d5, highfb-d5, s0-2).
No-match threshold = 95th percentile of in-library nearest distances (other seeds only), leaving out the animal.
Writes results/out_of_library.json."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.argv = [sys.argv[0], "8"]
import exp5_discrimination as e5  # noqa: E402
import exp14_factorial as f14  # noqa: E402


def _dist(sigs, a, b, body, cond, name):
    # the paper scores the neural response to force noise with CKA (as in analyze_neural_pert.py), not Euclidean
    if name.startswith("pert_neural"):
        return e5.d_cka(sigs[a][f"{body}|{cond}|0|{name}"], sigs[b][f"nominal|{cond}|1|{name}"])
    return f14.dist(sigs, a, b, body, cond, name)

LIB = [(64, "base", s) for s in range(12)] + [(64, "highfb", s) for s in range(8)]
OUT = [(64, "lowfb", s) for s in range(12)] + [(64, r, s) for r in ("base-d5", "highfb-d5") for s in range(3)]
MEASURES = {"EMG kernel (IV)": ("force", "ctrl_emg_iv/post"), "hand response": ("force", "pert_behavior/post"),
            "natural behavior": ("natural", "behavior/all"), "neural geometry": ("natural", "geometry/all"),
            "DSA": ("natural", "DSA/all"), "neural response to force noise": ("force", "pert_neural/post")}
CLS = lambda c: "force-trained" if c[1].startswith("highfb") else "baseline"


def main():
    sigs = {c: dict(np.load(e5.OUT / "sig" / f"{e5.tag_of(*c)}.npz")) for c in LIB + OUT}
    res = {}
    for body in ("nominal", "altered"):
        for m, (cond, name) in MEASURES.items():
            try:
                def near(a):
                    d = [(_dist(sigs, a, b, body, cond, name), b) for b in LIB if b != a and b[2] != a[2]]
                    return min(d, key=lambda x: x[0])
                lin = {a: near(a)[0] for a in LIB}
            except KeyError as e:
                print("skip", body, m, e); continue
            fa = []
            for a in LIB:
                ref = [v for b, v in lin.items() if b != a]
                fa.append(int(lin[a] > np.percentile(ref, 95)))
            thr = float(np.percentile(list(lin.values()), 95))
            rows = {}
            for a in OUT:
                d, b = near(a)
                rows[e5.tag_of(*a)] = {"flag": int(d > thr), "nearest_class": CLS(b), "ratio": d / thr}
            grp = lambda pre: [r for k, r in rows.items() if pre(k)]
            g = {"sensory-noise (12)": grp(lambda k: "lowfb" in k), "50 ms delay (6)": grp(lambda k: "-d5" in k)}
            res[f"{body}|{m}"] = {"false alarms (of 20)": sum(fa),
                                  **{f"{n} flagged": sum(r["flag"] for r in v) for n, v in g.items()},
                                  **{f"{n} assigned baseline": sum(r["nearest_class"] == "baseline" for r in v) for n, v in g.items()},
                                  **{f"{n} median distance / threshold": float(np.median([r["ratio"] for r in v])) for n, v in g.items()},
                                  "rows": rows}
            print(body, m, {k: v for k, v in res[f"{body}|{m}"].items() if k != "rows"}, flush=True)
    (ROOT / "results" / "out_of_library.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
