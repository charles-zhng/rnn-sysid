"""How reliable is a class comparison with 4 networks per class? (cue-timing classes, base vs base-fixed, seeds 0-7)

Distances as in exp11 run_compare (matched body; animal recording 0 vs library recording 1).
  draws    500 random draws of 4 networks per class from the 8 available; same-class AUC with the true labels
  null     500 draws of 4 + 4 networks with shuffled labels; maximum AUC over all measures (the best result a
           search over measures would report when nothing differs), for 4 and for 8 networks per class
Writes results/timing_null.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import exp5_discrimination as e5  # noqa: E402

NETS = [(64, r, s) for r in ("base", "base-fixed") for s in range(8)]
KEY = "natural|DSA/all"


def auc(D, labels):
    out = []
    for i in range(len(labels)):
        same = [D[i, k] for k in range(len(labels)) if k != i and labels[k] == labels[i]]
        diff = [D[i, k] for k in range(len(labels)) if labels[k] != labels[i]]
        s, d = np.array(same)[:, None], np.array(diff)[None, :]
        out.append(np.mean((s < d) + 0.5 * (s == d)))
    return float(np.mean(out))


def main():
    sigs = {c: dict(np.load(e5.OUT / "sig" / f"{e5.tag_of(*c)}.npz")) for c in NETS}
    names = sorted({k.split("|", 3)[3] for k in sigs[NETS[0]]} - {f"InputDSA_B/{p}" for p in list(e5.PHASES) + ["all"]})
    names = [n for n in names if not n.startswith("InputDSA_A")]
    mats = {}
    for cname in e5.CONDS:
        for name in names:
            ka = f"nominal|{cname}|0|{name}"
            if ka not in sigs[NETS[0]]:
                continue
            fam = name.split("/")[0]
            D = np.full((16, 16), np.nan)
            for i, a in enumerate(NETS):
                for j, b in enumerate(NETS):
                    if i == j:
                        continue
                    A, B = sigs[a][ka], sigs[b][f"nominal|{cname}|1|{name}"]
                    if fam in ("behavior", "pert_behavior") or fam.startswith("ctrl_emg"):
                        D[i, j] = e5.d_euclid(A, B)
                    elif fam in ("geometry", "pert_neural"):
                        D[i, j] = e5.d_cka(A, B)
                    elif fam.startswith("ctrl_neural") or fam == "InputDSA_irf":
                        D[i, j] = e5.d_kernel_neural(A, B)
                    elif fam == "DSA":
                        D[i, j] = e5.d_eig_wasserstein(A, B)
            mats[f"{cname}|{name}"] = D
    labels = np.array([0] * 8 + [1] * 8)
    rng = np.random.default_rng(0)
    first4 = np.r_[0:4, 8:12]
    res = {"n_measures": len(mats), "key": KEY,
           "first4_auc": auc(mats[KEY][np.ix_(first4, first4)], labels[first4]),
           "all8_auc": auc(mats[KEY], labels)}
    draws, null4, null8 = [], [], []
    for _ in range(500):
        idx = np.r_[rng.choice(8, 4, replace=False), 8 + rng.choice(8, 4, replace=False)]
        draws.append(auc(mats[KEY][np.ix_(idx, idx)], labels[idx]))
        sh = rng.permutation(labels[idx])
        null4.append(max(auc(D[np.ix_(idx, idx)], sh) for D in mats.values()))
    for _ in range(200):
        sh = rng.permutation(labels)
        null8.append(max(auc(D, sh) for D in mats.values()))
    q = lambda v: [float(np.percentile(v, p)) for p in (5, 50, 95)]
    res.update({"draws_auc": draws, "draws_q": q(draws), "draws_frac_ge_first4": float(np.mean(np.array(draws) >= res["first4_auc"] - 1e-9)),
                "null4_max": null4, "null4_q": q(null4), "null4_frac_ge_first4": float(np.mean(np.array(null4) >= res["first4_auc"] - 1e-9)),
                "null8_max": null8, "null8_q": q(null8)})
    (ROOT / "results" / "timing_null.json").write_text(json.dumps(res))
    print({k: v for k, v in res.items() if not isinstance(v, list) or len(v) <= 3})


if __name__ == "__main__":
    main()
