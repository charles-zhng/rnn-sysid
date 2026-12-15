"""Checks requested by blind review 9.

1. Search-wide chance level for the Exp 5 discrimination test (18 networks, 6 classes of 3): shuffle class
   labels, recompute same-class AUC for every measure (signature x phase x condition, matched body) and keep
   the best. Compared with the reported measure (force noise, IV sensory->EMG kernel, whole trial).
2. Exp 14 factorial scored only on animals trained after the decision rule was fixed (seeds 4-7), with the
   full 32-network library (own network excluded).
Writes results/review9_checks.json.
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
from analyze_helpers import wilson  # noqa: E402

REPORTED = "nominal|force|ctrl_emg_iv/all"


def auc(D, labels):
    out = []
    for i in range(len(labels)):
        same = [D[i, k] for k in range(len(labels)) if k != i and labels[k] == labels[i]]
        diff = [D[i, k] for k in range(len(labels)) if labels[k] != labels[i]]
        s, d = np.array(same)[:, None], np.array(diff)[None, :]
        out.append(np.mean((s < d) + 0.5 * (s == d)))
    return float(np.mean(out))


def search_null(rng):
    c = json.loads((e5.OUT / "compare.json").read_text())
    tags = c["controllers"]
    labels = np.array([t.rsplit("_s", 1)[0] for t in tags])
    mats = {k: np.array(v, float) for k, v in c["D"].items() if k.startswith("nominal|")}
    obs = {k: auc(D, labels) for k, D in mats.items()}
    best = []
    for _ in range(300):
        sh = rng.permutation(labels)
        best.append(max(auc(D, sh) for D in mats.values()))
    return {"n_measures": len(mats), "reported": obs[REPORTED], "best_observed": max(obs.values()),
            "null_best_q": [float(np.percentile(best, p)) for p in (50, 95, 99)],
            "frac_null_ge_reported": float(np.mean(np.array(best) >= obs[REPORTED] - 1e-9)),
            "n_measures_above_null95": int(sum(v > np.percentile(best, 95) for v in obs.values())),
            "top": sorted(obs.items(), key=lambda kv: -kv[1])[:8]}


def factorial_new():
    nets = f14.NETS
    sigs = {cc: dict(np.load(e5.OUT / "sig" / f"{e5.tag_of(*cc)}.npz")) for cc in nets}
    fb = lambda cc: cc[1].split("-")[0]
    tm = lambda cc: "fixed" if cc[1].endswith("-fixed") else "random"
    animals = [i for i, cc in enumerate(nets) if cc[2] >= 4]
    out = {}
    for body in ("nominal", "altered"):
        M = {}
        for key, (cond, name) in {"emg_post": ("force", "ctrl_emg_iv/post"), "dsa_all": ("natural", "DSA/all"),
                                  "behavior": ("natural", "behavior/all")}.items():
            D = np.full((len(nets), len(nets)), np.inf)
            for i in animals:
                for j, b in enumerate(nets):
                    if i != j:
                        D[i, j] = f14.dist(sigs, nets[i], b, body, cond, name)
            M[key] = D
        for rule, (kf, kt) in {"two-axis protocol": ("emg_post", "dsa_all"), "behavior only": ("behavior", "behavior"),
                               "EMG kernel only": ("emg_post", "emg_post")}.items():
            hf = [fb(nets[int(np.argmin(M[kf][i]))]) == fb(nets[i]) for i in animals]
            ht = [tm(nets[int(np.argmin(M[kt][i]))]) == tm(nets[i]) for i in animals]
            out[f"{body}|{rule}"] = {"feedback": float(np.mean(hf)), "feedback_ci": wilson(int(np.sum(hf)), len(hf)),
                                     "timing": float(np.mean(ht)), "n": len(animals)}
    return out


def main():
    rng = np.random.default_rng(0)
    res = {"exp5_search_null": search_null(rng), "factorial_new_animals": factorial_new()}
    (ROOT / "results" / "review9_checks.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
