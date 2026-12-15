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

# Review 49: hand-only (kinematics) perturbation response vs neural response, i.e. without EMG.
# pert_behavior/post for the force condition = FIR [K_FIR, 8, 2] (8 = 100 x hand xy, then 6 muscle commands; 2 = force xy).
from scipy.stats import binomtest as _bt
def nd(a, b): return float(((a - b) ** 2).sum() / ((a ** 2).sum() + (b ** 2).sum()))
out = {}
for tag, sd in (("exact EMG (first recording)", e5.OUT / "sig"), ("realistic noise (second recording)", ROOT / "results" / "exp34_measured" / "sig")):
    lib = {c: load(sd, c) for c in LIB}
    for bname, bkey in (("same", "nominal"), ("inertia x1.5", "altered")):
        corr = {}
        for m, f in (("hand-only response", lambda v: v.reshape(e5.K_FIR, 8, 2)[:, :2]), ("muscle-only response", lambda v: v.reshape(e5.K_FIR, 8, 2)[:, 2:]),
                     ("kinematic + EMG response", lambda v: v)):
            D = np.array([[nd(f(lib[a][f"{bkey}|force|0|pert_behavior/post"]), f(lib[b]["nominal|force|1|pert_behavior/post"])) if a != b else np.inf for b in LIB] for a in LIB])
            corr[m] = lab[np.argmin(np.where(mask, D, np.inf), 1)] == lab
        D = np.array([[e5.d_cka(lib[a][f"{bkey}|force|0|pert_neural/post"], lib[b]["nominal|force|1|pert_neural/post"]) if a != b else np.inf for b in LIB] for a in LIB])
        corr["neural response"] = lab[np.argmin(np.where(mask, D, np.inf), 1)] == lab
        for m, c in corr.items():
            out[f"{tag}|{bname}|{m}"] = int(c.sum()); print(tag, bname, m, int(c.sum()), flush=True)
        x, y = corr["hand-only response"], corr["neural response"]; n10, n01 = int((x & ~y).sum()), int((~x & y).sum())
        out[f"{tag}|{bname}|paired hand-only vs neural"] = {"hand_only": n10, "neural_only": n01, "p": float(_bt(n10, n10 + n01, 0.5).pvalue) if n10 + n01 else 1.0}
        print(tag, bname, "paired", out[f"{tag}|{bname}|paired hand-only vs neural"], flush=True)
(ROOT / "results" / "kinematics_only.json").write_text(json.dumps(out, indent=1))
