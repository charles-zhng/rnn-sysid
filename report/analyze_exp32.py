"""Exp 32: networks relying on vision (lowprop) vs proprioception (lowvis), seeds 0-7. Rule fixed in
exp_32_vision_vs_proprioception_2026-11-03.md: class of the nearest other network, excluding the animal's seed.
Also a label-permutation p per count. Writes results/exp32_vision_proprio.json."""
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

NETS = [(64, r, s) for r in ("lowprop-g1", "lowvis") for s in range(8)]
lab = np.array([int(c[1] == "lowvis") for c in NETS]); seed = np.array([c[2] for c in NETS])
mask = seed[:, None] != seed[None, :]
MEAS = {"hand response": ("force", "pert_behavior/post"), "hand response to cursor jitter": ("cursor", "pert_behavior/post"), "EMG kernel (least squares)": ("force", "ctrl_emg_ols/post"),
        "EMG kernel (IV)": ("force", "ctrl_emg_iv/post"), "natural behavior": ("natural", "behavior/all"),
        "neural geometry": ("natural", "geometry/all"), "DSA": ("natural", "DSA/all"), "neural response": ("force", "pert_neural/post")}
rng = np.random.default_rng(0)


def dist(sigs, a, b, body, cond, name):
    if name.startswith("pert_neural"):
        return e5.d_cka(sigs[a][f"{body}|{cond}|0|{name}"], sigs[b][f"nominal|{cond}|1|{name}"])
    return f14.dist(sigs, a, b, body, cond, name)


def count(D, la):
    return int(np.sum(la[np.argmin(np.where(mask, D, np.inf), 1)] == la))


def pr(Y):
    T = Y.shape[1]; X = Y.reshape(-1, Y.shape[-1]); X = X - X.mean(0)
    ev = np.linalg.eigvalsh(X.T @ X); return float(ev.sum() ** 2 / (ev ** 2).sum())


sigs = {c: dict(np.load(e5.OUT / "sig" / f"{e5.tag_of(*c)}.npz")) for c in NETS}
meta = {c: json.loads((e5.OUT / "sig" / f"{e5.tag_of(*c)}_meta.json").read_text()) for c in NETS}
out = {}
for body in ("nominal", "altered"):
    Ds = {m: np.array([[dist(sigs, a, b, body, cond, name) for b in NETS] for a in NETS]) for m, (cond, name) in MEAS.items()}
    hd = np.array([meta[c][f"{body}|natural|0"]["hand_dev_rms_mm"] for c in NETS]); hl = np.array([meta[c]["nominal|natural|1"]["hand_dev_rms_mm"] for c in NETS])
    Ds["hold variability"] = np.abs(hd[:, None] - hl[None, :])
    for m, D in Ds.items():
        k = count(D, lab)
        perm = sum(count(D, rng.permutation(lab)) >= k for _ in range(5000))
        out[f"{body}|{m}"] = {"hits": k, "n": 16, "p_binom": binomtest(k, 16, 0.5, alternative="greater").pvalue, "p_perm": (perm + 1) / 5001}
        print(body, m, k, round(out[f"{body}|{m}"]["p_perm"], 4), flush=True)
    out[f"{body}|hold variability median mm"] = {r: float(np.median(hd[lab == i])) for i, r in enumerate(("lowprop", "lowvis"))}
    out[f"{body}|hand_dev_force_mm"] = {r: float(np.median([meta[c][f"{body}|force|0"]["hand_dev_rms_mm"] for c in NETS if c[1] == r])) for r in ("lowprop", "lowvis")}
out["participation ratio"] = {c[1] + f"_s{c[2]}": pr(sigs[c]["nominal|natural|0|geometry/all"].reshape(8, -1, sigs[c]["nominal|natural|0|geometry/all"].shape[-1])) for c in NETS}
best_beh = lambda b: max(out[f"{b}|natural behavior"]["hits"], out[f"{b}|hold variability"]["hits"])
out["P1"] = all(out[f"{b}|hand response"]["hits"] >= 12 for b in ("nominal", "altered"))
out["P2"] = all(out[f"{b}|EMG kernel (least squares)"]["hits"] >= 12 for b in ("nominal", "altered"))
out["P4"] = all(out[f"{b}|hand response to cursor jitter"]["hits"] >= 12 for b in ("nominal", "altered"))
out["P3"] = all(out[f"{b}|{m}"]["hits"] <= best_beh(b) for b in ("nominal", "altered") for m in ("neural geometry", "DSA"))
print({k: out[k] for k in ("P1", "P2", "P3", "P4")})
(ROOT / "results" / "exp32_vision_proprio.json").write_text(json.dumps(out, indent=1))
