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


lib = {c: load(SIG, c) for c in LIB}
meta = {c: json.loads((SIG / f"{e5.tag_of(*c)}_meta.json").read_text()) for c in LIB}
out = {}
bodies = {"same": (lib, "nominal"), "inertia x1.5": (lib, "altered")}
for bname in ("inertia0.75", "inertia2"):
    d = ROOT / "results" / "exp19_bodies" / bname / "sig"
    bodies["inertia x" + bname[7:]] = ({c: {**lib[c], **load(d, c)} for c in LIB}, "altered")
for bname, (sg, bkey) in bodies.items():
    for m, (cond, name) in MEAS.items():
        if bname.startswith("inertia x0") or bname == "inertia x2":
            D = np.array([[dist({**lib, a: sg[a]}, a, b, bkey, cond, name) if a != b else np.inf for b in LIB] for a in LIB])
        else:
            D = np.array([[dist(sg, a, b, bkey, cond, name) if a != b else np.inf for b in LIB] for a in LIB])
        out[f"{bname}|{m}"] = summarize(D)
        print(bname, m, out[f"{bname}|{m}"]["hits"], round(out[f"{bname}|{m}"]["p_perm"], 4), flush=True)
    if bname in ("same", "inertia x1.5"):
        hd = np.array([meta[c][f"{bkey}|natural|0"]["hand_dev_rms_mm"] for c in LIB]); hl = np.array([meta[c]["nominal|natural|1"]["hand_dev_rms_mm"] for c in LIB])
        out[f"{bname}|postural variability"] = summarize(np.abs(hd[:, None] - hl[None, :]))
        print(bname, "postural variability", out[f"{bname}|postural variability"]["hits"], flush=True)
# agreement of feedback kernel and kinematic + EMG response is computed from hits per animal below
out["P1"] = out["same|kinematic + EMG perturbation response"]["hits"] >= 24
beh = out["same|trial-averaged kinematics and EMG"]["hits"]
out["P2"] = all(out[f"same|{m}"]["hits"] <= beh for m in ("representational geometry", "DSA"))
out["P3"] = out["inertia x2|feedback kernel (IV)"]["hits"] > out["inertia x2|kinematic + EMG perturbation response"]["hits"]
print({k: out[k] for k in ("P1", "P2", "P3")})

# out-of-library (Exp 30 rule) with this library
OUTS = [(64, "lowfb", s) for s in range(12)] + [(64, r, s) for r in ("base-d5", "highfb-d5") for s in range(3)]
osig = {c: load(SIG, c) for c in OUTS}; allsig = {**lib, **osig}
for m, (cond, name) in MEAS.items():
    near = lambda a: min(((dist(allsig, a, b, "nominal", cond, name), b) for b in LIB if b != a and b[2] != a[2]), key=lambda x: x[0])
    lin = {a: near(a)[0] for a in LIB}
    fa = sum(int(lin[a] > np.percentile([v for b, v in lin.items() if b != a], 95)) for a in LIB)
    thr = float(np.percentile(list(lin.values()), 95))
    res = {"false alarms": fa}
    for gname, grp in (("50 ms delay", [c for c in OUTS if "-d5" in c[1]]), ("noisy senses", [c for c in OUTS if c[1] == "lowfb"])):
        fl = [int(near(a)[0] > thr) for a in grp]
        res[gname] = {"flagged": sum(fl), "n": len(grp), "pct": 100 * sum(fl) / len(grp), "ci": [100 * x for x in ci(sum(fl), len(grp))]}
    out[f"outlib|{m}"] = res
    print("outlib", m, res, flush=True)
(ROOT / "results" / "exp33_clean_library.json").write_text(json.dumps(out, indent=1, default=float))
