"""Exp 24: feedback classes not made by perturbation training. Baseline (seeds 0-11) vs sensory-noise-trained (lowfb,
seeds 0-11) GRU-64 networks. Rule fixed before training: class of the nearest library network (own excluded, the
other 23 networks, nominal body recording 1). Writes results/exp24_lowfb.json.
"""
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

NETS = [(64, r, s) for r in ("base", "lowfb") for s in range(12)]
NEW = lambda c: (c[1] == "base" and c[2] >= 8) or (c[1] == "lowfb" and c[2] >= 3)
MEASURES = {"EMG kernel (IV)": ("force", "ctrl_emg_iv/post"), "EMG kernel (least squares)": ("force", "ctrl_emg_ols/post"),
            "hand response": ("force", "pert_behavior/post"), "natural behavior": ("natural", "behavior/all"),
            "neural geometry": ("natural", "geometry/all"), "DSA": ("natural", "DSA/all")}


def main():
    sigs = {c: dict(np.load(e5.OUT / "sig" / f"{e5.tag_of(*c)}.npz")) for c in NETS}
    out = {}
    for body in ("nominal", "altered"):
        for m, (cond, name) in MEASURES.items():
            hits = []; ss = []
            for a in NETS:
                d = [(f14.dist(sigs, a, b, body, cond, name), b) for b in NETS if b != a]
                hits.append(int(min(d, key=lambda x: x[0])[1][1] == a[1]))
                ss.append(int(min((x for x in d if x[1][2] != a[2]), key=lambda x: x[0])[1][1] == a[1]))
            new = [h for h, a in zip(hits, NETS) if NEW(a)]
            out[f"{body}|{m}"] = {"all": sum(hits), "n": len(hits), "new": sum(new), "n_new": len(new), "hits": hits, "same seed excluded": sum(ss),
                                  "p_one_sided": binomtest(sum(hits), len(hits), 0.5, alternative="greater").pvalue}
            print(body, m, sum(hits), "of", len(hits), "| new", sum(new), "of", len(new), flush=True)
        k = out[f"{body}|EMG kernel (IV)"]["hits"]
        for other in ("natural behavior", "hand response", "neural geometry", "DSA"):
            o = out[f"{body}|{other}"]["hits"]
            b, c = sum(x and not y for x, y in zip(k, o)), sum(y and not x for x, y in zip(k, o))
            out[f"mcnemar|{body}|{other}"] = {"kernel_only": b, "other_only": c, "p": binomtest(b, b + c, 0.5).pvalue if b + c else 1.0}
            print("mcnemar", body, other, out[f"mcnemar|{body}|{other}"])
    out["pass_kernel"] = all(out[f"{b}|EMG kernel (IV)"]["all"] >= 18 for b in ("nominal", "altered"))
    out["pass_neural"] = all(out[f"{b}|{m}"]["all"] <= 15 for b in ("nominal", "altered") for m in ("neural geometry", "DSA"))
    print("pass kernel", out["pass_kernel"], "pass neural", out["pass_neural"])
    (ROOT / "results" / "exp24_lowfb.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
