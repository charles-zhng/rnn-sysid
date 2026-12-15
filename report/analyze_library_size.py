"""Review 34: how many model instances per class does the nearest-network rule need? For the 64-network force-trained
libraries (exp14 + exp16, 8 seeds per cell) and the 16 force-trained exp16 networks (activity penalty), subsample k
seeds per library, use only those seeds' networks as candidates (other seeds than the animal's), and score every
network as the animal. 200 random subsamples per k. Writes results/library_size.json."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.argv = [sys.argv[0], "8"]
import exp5_discrimination as e5  # noqa: E402
import exp14_factorial as f14  # noqa: E402

rng = np.random.default_rng(0)
LIB64 = [(64, f"{fb}{t}", s) for fb in ("base", "highfb") for t in ("", "-fixed") for s in range(8)] + \
        [(64, f"{fb}-ac{ac}", s) for fb in ("base", "highfb") for ac in ("0.001", "0.1") for s in range(8)]
gid = np.array([0] * 32 + [1] * 32); seed = np.array([c[2] for c in LIB64])
fbl = np.array([int(c[1].startswith("highfb")) for c in LIB64])
MEAS = {"EMG kernel (IV)": ("force", "ctrl_emg_iv/post"), "hand response": ("force", "pert_behavior/post"),
        "natural behavior": ("natural", "behavior/all"), "neural geometry": ("natural", "geometry/all"), "DSA": ("natural", "DSA/all")}
sig = {c: dict(np.load(e5.OUT / "sig" / f"{e5.tag_of(*c)}.npz")) for c in LIB64}
out = {}


def curve(D, lab, seeds, groups, ks):
    res = {}
    for k in ks:
        acc = []
        for _ in range(200):
            keep = {g: set(rng.choice(8, k, replace=False)) for g in np.unique(groups)}
            hits = n = 0
            for a in range(len(lab)):
                cand = [b for b in range(len(lab)) if groups[b] == groups[a] and seeds[b] != seeds[a] and seeds[b] in keep[groups[b]]]
                if not cand:
                    continue
                b = min(cand, key=lambda b: D[a, b]); hits += lab[b] == lab[a]; n += 1
            acc.append(hits / n)
        res[k] = {"mean": float(np.mean(acc)), "p5": float(np.percentile(acc, 5)), "p95": float(np.percentile(acc, 95))}
    return res


for m, (cond, name) in MEAS.items():
    D = np.array([[f14.dist(sig, a, b, "nominal", cond, name) if a != b else np.inf for b in LIB64] for a in LIB64])
    out[f"feedback|{m}"] = curve(D, fbl, seed, gid, range(1, 8))
    print("feedback", m, {k: round(v["mean"], 3) for k, v in out[f"feedback|{m}"].items()}, flush=True)
    # activity penalty within the 16 force-trained exp16 networks
    idx = [i for i, c in enumerate(LIB64) if c[1].startswith("highfb-ac")]
    Dp = D[np.ix_(idx, idx)]; lab = np.array([int(LIB64[i][1].endswith("0.1")) for i in idx])
    out[f"penalty|{m}"] = curve(Dp, lab, seed[idx], np.zeros(len(idx), int), range(1, 8))
    print("penalty", m, {k: round(v["mean"], 3) for k, v in out[f"penalty|{m}"].items()}, flush=True)
(ROOT / "results" / "library_size.json").write_text(json.dumps(out, indent=1))
