"""Exp 33: clean feedback library (GRU-64 default recipe, base s0-15 vs highfb s0-15). Rule fixed in
exp_33_clean_feedback_library_2026-11-03.md: nearest network among the other 30 with a different seed.
Also: body mismatch (inertia x0.75, x1.5, x2) and the Exp 30 out-of-library test on this library.
Writes results/exp33_clean_library.json."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import binomtest, beta
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.argv = [sys.argv[0], "8"]
import exp5_discrimination as e5  # noqa: E402
import exp14_factorial as f14  # noqa: E402
from DSA.simdist_controllability import ControllabilitySimilarityTransformDist  # noqa: E402

# InputDSA's standard score, as in exp5_discrimination.compare
cd = ControllabilitySimilarityTransformDist(score_method="euclidean", compare="joint")

rng = np.random.default_rng(0)
LIB = [(64, r, s) for r in ("base", "highfb") for s in range(16)]
lab = np.array([int(c[1] == "highfb") for c in LIB]); seed = np.array([c[2] for c in LIB])
mask = seed[:, None] != seed[None, :]
MEAS = {"kinematic + EMG perturbation response": ("force", "pert_behavior/post"), "feedback kernel (IV)": ("force", "ctrl_emg_iv/post"),
        "feedback kernel (least squares)": ("force", "ctrl_emg_ols/post"), "neural perturbation response": ("force", "pert_neural/post"),
        "trial-averaged kinematics and EMG": ("natural", "behavior/all"), "representational geometry": ("natural", "geometry/all"), "DSA": ("natural", "DSA/all"),
        # InputDSA (sensory signals as the input), added at the user's request after the predictions were fixed:
        "InputDSA, natural": ("natural", "InputDSA_A/all"), "InputDSA, with pushes": ("force", "InputDSA_A/all"),
        "InputDSA input response, natural": ("natural", "InputDSA_irf/all"), "InputDSA input response, with pushes": ("force", "InputDSA_irf/all")}
SIG = e5.OUT / "sig"
load = lambda d, c: dict(np.load(d / f"{e5.tag_of(*c)}.npz"))


def dist(sigs, a, b, body, cond, name):
    ka, kb = f"{body}|{cond}|0|{name}", f"nominal|{cond}|1|{name}"
    if name.startswith("InputDSA_A"):
        return float(cd.fit_score(sigs[a][ka], sigs[b][kb], sigs[a][ka.replace("InputDSA_A", "InputDSA_B")], sigs[b][kb.replace("InputDSA_A", "InputDSA_B")]))
    if name.startswith("InputDSA_irf"):
        return e5.d_kernel_neural(sigs[a][ka], sigs[b][kb])
    if name.startswith("pert_neural"):
        return e5.d_cka(sigs[a][f"{body}|{cond}|0|{name}"], sigs[b][f"nominal|{cond}|1|{name}"])
    return f14.dist(sigs, a, b, body, cond, name)


def ci(k, n):
    return [float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0, float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0]


def score(D, la=lab):
    return int(np.sum(la[np.argmin(np.where(mask, D, np.inf), 1)] == la))


def summarize(D):
    k = score(D); perm = sum(score(D, rng.permutation(lab)) >= k for _ in range(5000))
    return {"hits": k, "n": 32, "pct": 100 * k / 32, "ci": [100 * x for x in ci(k, 32)],
            "p_binom": binomtest(k, 32, 0.5, alternative="greater").pvalue, "p_perm": (perm + 1) / 5001}

# Review 39: score the EMG kernels with the same CKA distance used for neural kernels (like-for-like), with paired tests.
from scipy.stats import binomtest as _bt
lib = {c: load(SIG, c) for c in LIB}
bodies = {"same": (lib, "nominal"), "inertia x1.5": (lib, "altered")}
d2 = ROOT / "results" / "exp19_bodies" / "inertia2" / "sig"
bodies["inertia x2"] = ({c: {**lib[c], **load(d2, c)} for c in LIB}, "altered")
def dk(sigs, a, b, bkey, name):
    return e5.d_kernel_neural(sigs[a][f"{bkey}|force|0|{name}"], sigs[b][f"nominal|force|1|{name}"])
out = {}
for bname, (sg, bkey) in bodies.items():
    corr = {}
    for lab_, name in (("EMG kernel (IV), CKA", "ctrl_emg_iv/post"), ("neural kernel (IV), CKA", "ctrl_neural_iv/post"),
                       ("EMG kernel (LS), CKA", "ctrl_emg_ols/post"), ("neural kernel (LS), CKA", "ctrl_neural_ols/post")):
        S = {**lib, **{a: sg[a] for a in LIB}}
        D = np.array([[dk({**lib, a: sg[a]}, a, b, bkey, name) if a != b else np.inf for b in LIB] for a in LIB])
        c = lab[np.argmin(np.where(mask, D, np.inf), 1)] == lab
        corr[lab_] = c; out[f"{bname}|{lab_}"] = int(c.sum()); print(bname, lab_, int(c.sum()), flush=True)
    for x, y in (("EMG kernel (IV), CKA", "neural kernel (IV), CKA"), ("EMG kernel (LS), CKA", "neural kernel (LS), CKA")):
        n10, n01 = int((corr[x] & ~corr[y]).sum()), int((~corr[x] & corr[y]).sum())
        p = _bt(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
        out[f"{bname}|paired|{x} vs {y}"] = {"x_only": n10, "y_only": n01, "p": float(p)}; print(bname, x, "vs", y, n10, n01, round(p, 4), flush=True)
(ROOT / "results" / "exp33_cka_kernels.json").write_text(json.dumps(out, indent=1))
