"""Review 30: neural measures computed on the perturbed (force-noise) recordings, scored with the same held-out feedback rule
as Figure 2 (nearest network, networks of the animal's seed excluded). Measures: neural response to the force noise
(pert_neural/post, CKA) and neural kernel on sensory history (ctrl_neural_iv/post, IV). Also seed-vs-penalty AUCs within the
force-trained and baseline halves of the exp16 library (pairs differing in the other factor). Writes results/neural_pert_check.json."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments")); sys.path.insert(0, str(ROOT / "report"))
sys.argv = [sys.argv[0], "8"]
import exp5_discrimination as e5  # noqa: E402
from analyze_review12 import LIBS  # noqa: E402


def dist(sigs, a, b, body, name):
    A, B = sigs[a][f"{body}|force|0|{name}"], sigs[b][f"nominal|force|1|{name}"]
    return e5.d_cka(A, B) if name.startswith("pert_neural") else e5.d_kernel_neural(A, B)


MEAS = {"neural response to force noise": "pert_neural/post", "neural kernel (IV)": "ctrl_neural_iv/post"}
fb = lambda c: c[1].split("-")[0]
out = {}
SETS = {"force-trained (64)": list(LIBS.values()), "noisy senses (24)": [[(64, r, s) for r in ("base", "lowfb") for s in range(12)]]}
for setname, groups in SETS.items():
    for body in ("nominal", "altered"):
        for m, name in MEAS.items():
            hits = 0; n = 0
            for nets in groups:
                sigs = {c: dict(np.load(e5.OUT / "sig" / f"{e5.tag_of(*c)}.npz")) for c in nets}
                for a in nets:
                    b = min((x for x in nets if x[2] != a[2]), key=lambda x: dist(sigs, a, x, body, name))
                    hits += int(fb(b) == fb(a)); n += 1
            out[f"{setname}|{body}|{m}"] = {"hits": hits, "n": n}
            print(setname, body, m, hits, "of", n, flush=True)

# seed vs penalty within each half of exp16
def auc(D, same, keep, N):
    per = []
    for i in range(N):
        s = [D[i, k] for k in range(N) if k != i and keep(i, k) and same(i, k)]
        d = [D[i, k] for k in range(N) if k != i and keep(i, k) and not same(i, k)]
        if s and d:
            s, d = np.array(s), np.array(d); per.append(float(np.mean((s[:, None] < d[None, :]) + 0.5 * (s[:, None] == d[None, :]))))
    per = np.array(per); rng = np.random.default_rng(0)
    b = [rng.choice(per, len(per)).mean() for _ in range(2000)]
    return {"auc": float(per.mean()), "ci": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}


ROWS = {"natural behavior": ("natural", "behavior/all"), "neural geometry": ("natural", "geometry/all"), "DSA": ("natural", "DSA/all"),
        "hand response to force noise": ("force", "pert_behavior/post"), "EMG kernel (IV)": ("force", "ctrl_emg_iv/post")}
for grp in ("highfb", "base"):
    nets = [(64, f"{grp}-ac{ac}", s) for ac in ("0.001", "0.1") for s in range(8)]
    sigs = {c: dict(np.load(e5.OUT / "sig" / f"{e5.tag_of(*c)}.npz")) for c in nets}
    N = len(nets)
    for lab, (cond, name) in ROWS.items():
        fam = name.split("/")[0]
        D = np.full((N, N), np.nan)
        for i, a in enumerate(nets):
            for j, b in enumerate(nets):
                if i != j:
                    A, B = sigs[a][f"nominal|{cond}|0|{name}"], sigs[b][f"nominal|{cond}|1|{name}"]
                    D[i, j] = e5.d_cka(A, B) if fam == "geometry" else e5.d_eig_wasserstein(A, B) if fam == "DSA" else e5.d_euclid(A, B)
        pen = lambda i: nets[i][1]; sd = lambda i: nets[i][2]
        out[f"seed-vs-penalty|{grp}|{lab}"] = {"penalty": auc(D, lambda i, k: pen(i) == pen(k), lambda i, k: sd(i) != sd(k), N),
                                                "seed": auc(D, lambda i, k: sd(i) == sd(k), lambda i, k: pen(i) != pen(k), N)}
        print(grp, lab, out[f"seed-vs-penalty|{grp}|{lab}"], flush=True)
(ROOT / "results" / "neural_pert_check.json").write_text(json.dumps(out, indent=1))
