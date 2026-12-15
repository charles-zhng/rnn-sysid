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
SIG = ROOT / "results" / "exp34_measured" / "sig"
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

# Exp 34: clean set with realistic EMG/kinematic measurement noise. Same rule as Exp 33; neural kernels added;
# EMG kernels also scored with the neural kernels' CKA distance; paired exact tests.
from scipy.stats import binomtest as _bt
MEAS["neural kernel (IV)"] = ("force", "ctrl_neural_iv/post"); MEAS["neural kernel (least squares)"] = ("force", "ctrl_neural_ols/post")
MEAS["feedback kernel (IV), CKA"] = ("force", "ctrl_emg_iv/post|cka"); MEAS["feedback kernel (least squares), CKA"] = ("force", "ctrl_emg_ols/post|cka")
_d0 = dist
def dist(sigs, a, b, body, cond, name):  # noqa: F811
    if name.endswith("|cka") or name.startswith("ctrl_neural"):
        nm = name.split("|")[0]
        return e5.d_kernel_neural(sigs[a][f"{body}|{cond}|0|{nm}"], sigs[b][f"nominal|{cond}|1|{nm}"])
    return _d0(sigs, a, b, body, cond, name)
lib = {c: load(SIG, c) for c in LIB}
out = {}; corr = {}
for bname, bkey in (("same", "nominal"), ("inertia x1.5", "altered")):
    for m, (cond, name) in MEAS.items():
        try:
            D = np.array([[dist(lib, a, b, bkey, cond, name) if a != b else np.inf for b in LIB] for a in LIB])
        except KeyError as e:
            print("missing", bname, m, e); continue
        r = summarize(D); c = lab[np.argmin(np.where(mask, D, np.inf), 1)] == lab
        corr[(bname, m)] = c; out[f"{bname}|{m}"] = r
        print(bname, m, r["hits"], round(r["p_perm"], 4), flush=True)
PAIRS = [("kinematic + EMG perturbation response", "neural perturbation response"), ("feedback kernel (IV)", "neural kernel (IV)"),
         ("feedback kernel (IV), CKA", "neural kernel (IV)"), ("feedback kernel (least squares), CKA", "neural kernel (least squares)"),
         ("trial-averaged kinematics and EMG", "representational geometry"), ("trial-averaged kinematics and EMG", "DSA"),
         ("trial-averaged kinematics and EMG", "InputDSA, natural"), ("kinematic + EMG perturbation response", "trial-averaged kinematics and EMG"),
         ("feedback kernel (IV)", "trial-averaged kinematics and EMG"), ("feedback kernel (IV)", "kinematic + EMG perturbation response")]
for b in ("same", "inertia x1.5"):
    for x, y in PAIRS:
        if (b, x) in corr and (b, y) in corr:
            cx, cy = corr[(b, x)], corr[(b, y)]; n10, n01 = int((cx & ~cy).sum()), int((~cx & cy).sum())
            p = _bt(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
            out[f"paired|{b}|{x} vs {y}"] = {"x_only": n10, "y_only": n01, "p": float(p)}; print("paired", b, x, "vs", y, n10, n01, round(p, 4), flush=True)
# best EMG/kinematic vs best neural on the matched arm (prediction in exp_34 doc)
emg = ["kinematic + EMG perturbation response", "feedback kernel (IV)", "feedback kernel (least squares)", "trial-averaged kinematics and EMG"]
neu = ["neural perturbation response", "neural kernel (IV)", "neural kernel (least squares)", "representational geometry", "DSA", "InputDSA, natural", "InputDSA, with pushes"]
be = max(emg, key=lambda m: out[f"same|{m}"]["hits"]); bn = max(neu, key=lambda m: out[f"same|{m}"]["hits"])
cx, cy = corr[("same", bn)], corr[("same", be)]; n10, n01 = int((cx & ~cy).sum()), int((~cx & cy).sum())
p = _bt(n10, n10 + n01, 0.5, alternative="greater").pvalue if n10 + n01 else 1.0
out["prediction"] = {"best_emg": be, "best_neural": bn, "neural_only": n10, "emg_only": n01, "p_neural_better_one_sided": float(p), "holds": bool(p >= 0.05)}
print(out["prediction"])
(ROOT / "results" / "exp34_measured.json").write_text(json.dumps(out, indent=1, default=float))
