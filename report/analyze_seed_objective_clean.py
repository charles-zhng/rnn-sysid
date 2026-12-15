"""Review 29: seed vs objective AUCs without the crossed-design bias. 9 GRU-64 networks (activity penalty 0.001 / 0.01 / 0.1,
seeds 0-2). Objective AUC uses only pairs with different seeds (same objective vs different objective); seed AUC uses only
pairs with different objectives (same seed vs different seed). Both have chance 0.5. Bootstrap 95 % interval over animals.
Writes results/seed_objective_clean.json."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.argv = [sys.argv[0], "8"]
import exp5_discrimination as e5  # noqa: E402

NETS = [(64, r, s) for r in ("base-ac0.001", "base", "base-ac0.1") for s in range(3)]
ROWS = {"natural|behavior/all": "natural behavior", "natural|geometry/reach": "neural geometry (reach)", "natural|geometry/all": "neural geometry (whole trial)", "natural|DSA/all": "DSA",
        "force|pert_behavior/all": "hand response to force noise", "force|ctrl_emg_iv/all": "EMG kernel (IV)",
        "force|ctrl_neural_iv/reach": "neural kernel (IV, reach)"}
sigs = {c: dict(np.load(e5.OUT / "sig" / f"{e5.tag_of(*c)}.npz")) for c in NETS}
assert all(e5.tag_of(*c) in json.loads((ROOT / "results" / "exp11_objective" / "summary.json").read_text())["nets"] for c in NETS)


def dist(fam, A, B):
    if fam in ("behavior", "pert_behavior") or fam.startswith("ctrl_emg"):
        return e5.d_euclid(A, B)
    if fam == "geometry":
        return e5.d_cka(A, B)
    if fam.startswith("ctrl_neural"):
        return e5.d_kernel_neural(A, B)
    return e5.d_eig_wasserstein(A, B)


def auc(D, same, keep):
    per = []
    for i in range(len(NETS)):
        s = [D[i, k] for k in range(len(NETS)) if k != i and keep(i, k) and same(i, k)]
        d = [D[i, k] for k in range(len(NETS)) if k != i and keep(i, k) and not same(i, k)]
        if s and d:
            s, d = np.array(s), np.array(d)
            per.append(float(np.mean((s[:, None] < d[None, :]) + 0.5 * (s[:, None] == d[None, :]))))
    per = np.array(per); rng = np.random.default_rng(0)
    boots = [rng.choice(per, len(per)).mean() for _ in range(2000)]
    return {"auc": float(per.mean()), "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}


obj = lambda i: NETS[i][1]; seed = lambda i: NETS[i][2]
out = {}
for body in ("nominal",):
    for key, label in ROWS.items():
        cond, name = key.split("|"); fam = name.split("/")[0]
        D = np.full((9, 9), np.nan)
        for i, a in enumerate(NETS):
            for j, b in enumerate(NETS):
                if i != j:
                    D[i, j] = dist(fam, sigs[a][f"{body}|{cond}|0|{name}"], sigs[b][f"nominal|{cond}|1|{name}"])
        out[label] = {"objective (different seeds only)": auc(D, lambda i, k: obj(i) == obj(k), lambda i, k: seed(i) != seed(k)),
                      "seed (different objectives only)": auc(D, lambda i, k: seed(i) == seed(k), lambda i, k: obj(i) != obj(k))}
        print(label, out[label], flush=True)
(ROOT / "results" / "seed_objective_clean.json").write_text(json.dumps(out, indent=1))
