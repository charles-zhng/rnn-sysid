"""Review 33 checks. (1) Label-permutation tests for nearest-network counts (outcomes share one distance matrix, so the
binomial is too narrow): shuffle class labels across networks, recompute the seed-excluded count. (2) Body-mismatch
table with one rule (same seed excluded) for every body. (3) Hand deviation per body, to show the damping bodies change
the plant. Writes results/review33_checks.json."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.argv = [sys.argv[0], "8"]
import exp5_discrimination as e5  # noqa: E402
import exp14_factorial as f14  # noqa: E402


def _dist(sigs, a, b, body, cond, name):
    # the paper scores the neural response to force noise with CKA (as in analyze_neural_pert.py), not Euclidean
    if name.startswith("pert_neural"):
        return e5.d_cka(sigs[a][f"{body}|{cond}|0|{name}"], sigs[b][f"nominal|{cond}|1|{name}"])
    return f14.dist(sigs, a, b, body, cond, name)

rng = np.random.default_rng(0)
NPERM = 5000
LIB64 = [(64, f"{fb}{t}", s) for fb in ("base", "highfb") for t in ("", "-fixed") for s in range(8)] + \
        [(64, f"{fb}-ac{ac}", s) for fb in ("base", "highfb") for ac in ("0.001", "0.1") for s in range(8)]
LIBID = [0] * 32 + [1] * 32
MEAS = {"EMG kernel (IV)": ("force", "ctrl_emg_iv/post"), "hand response": ("force", "pert_behavior/post"),
        "natural behavior": ("natural", "behavior/all"), "neural geometry": ("natural", "geometry/all"), "DSA": ("natural", "DSA/all"),
        "neural response to force noise": ("force", "pert_neural/post")}
fb = lambda c: int(c[1].startswith("highfb"))
load = lambda d, c: dict(np.load(d / f"{e5.tag_of(*c)}.npz"))
SIG = e5.OUT / "sig"


def count(D, lab_a, lab_b, mask):
    """D[a, b] distances, mask[a, b] allowed; hits = label of nearest allowed b equals label of a."""
    Dm = np.where(mask, D, np.inf)
    return int(np.sum(lab_b[np.argmin(Dm, 1)] == lab_a))


def perm_p(D, lab_a, lab_b, mask, obs, joint=True, groups_a=None, groups_b=None):
    """Permute labels within library groups (keeps class balance per library)."""
    k = 0
    for _ in range(NPERM):
        if joint:  # same networks on both sides
            la = lab_a.copy()
            for g in np.unique(groups_a):
                i = np.where(groups_a == g)[0]; la[i] = rng.permutation(la[i])
            lb = la
        else:
            allab = rng.permutation(np.concatenate([lab_a, lab_b])); la, lb = allab[:len(lab_a)], allab[len(lab_a):]
        k += count(D, la, lb, mask) >= obs
    return (k + 1) / (NPERM + 1)


out = {}
lib = {c: load(SIG, c) for c in LIB64}
lab = np.array([fb(c) for c in LIB64]); seed = np.array([c[2] for c in LIB64]); gid = np.array(LIBID)
mask = (seed[:, None] != seed[None, :]) & (gid[:, None] == gid[None, :])
for body in ("nominal", "altered"):
    for m, (cond, name) in MEAS.items():
        D = np.array([[_dist(lib, a, b, body, cond, name) if a != b else np.inf for b in LIB64] for a in LIB64])
        obs = count(D, lab, lab, mask)
        out[f"perm|force-trained 64|{body}|{m}"] = {"hits": obs, "p_perm": perm_p(D, lab, lab, mask, obs, groups_a=gid)}
        print(body, m, out[f"perm|force-trained 64|{body}|{m}"], flush=True)

# body-mismatch table with one rule
BODIES = {"inertia0.75": ROOT / "results" / "exp19_bodies" / "inertia0.75" / "sig", "inertia2": ROOT / "results" / "exp19_bodies" / "inertia2" / "sig",
          "damp0.1": ROOT / "results" / "exp19_bodies" / "damp0.1" / "sig", "damp0.3": ROOT / "results" / "exp19_bodies" / "damp0.3" / "sig"}
for bname, d in BODIES.items():
    ani = {c: {**lib[c], **load(d, c)} for c in LIB64}
    meta = [json.loads((d / f"{e5.tag_of(*c)}_meta.json").read_text()) for c in LIB64]
    out[f"body|{bname}|hand_dev_mm"] = float(np.median([x["altered|force|0"]["hand_dev_rms_mm"] for x in meta]))
    for m in ("EMG kernel (IV)", "hand response", "natural behavior"):
        cond, name = MEAS[m]
        hits = 0
        for i, a in enumerate(LIB64):
            sigs = {**lib, a: ani[a]}
            cand = [b for j, b in enumerate(LIB64) if mask[i, j]]
            best = min(cand, key=lambda b: _dist(sigs, a, b, "altered", cond, name))
            hits += int(fb(best) == fb(a))
        out[f"body|{bname}|{m}"] = hits
    print(bname, {k: v for k, v in out.items() if k.startswith(f"body|{bname}")}, flush=True)
meta = [json.loads((SIG / f"{e5.tag_of(*c)}_meta.json").read_text()) for c in LIB64]
for b in ("nominal", "altered"):
    try:
        out[f"body|{b}|hand_dev_mm"] = float(np.median([x[f"{b}|force|0"]["hand_dev_rms_mm"] for x in meta]))
    except KeyError:
        pass

# held-out tests: exp26 geometry (force-trained new vs library), exp28 PR rule; permute labels jointly over library + new
pg = json.loads((ROOT / "results" / "penalty_geometry.json").read_text())
L26 = [(64, f"highfb-ac{p}", s) for p in ("0.001", "0.1") for s in range(8)]
N26 = [(64, f"highfb-ac{p}", s) for p in ("0.001", "0.1") for s in range(8, 14)]
pen = lambda c: int(c[1].endswith("0.1"))
sg = {c: load(SIG, c) for c in L26 + N26}
for body in ("nominal", "altered"):
    D = np.array([[_dist(sg, a, b, body, "natural", "geometry/all") for b in L26] for a in N26])
    la, lb = np.array([pen(c) for c in N26]), np.array([pen(c) for c in L26])
    msk = np.ones_like(D, bool); obs = count(D, la, lb, msk)
    out[f"perm|exp26 geometry|{body}"] = {"hits": obs, "p_perm": perm_p(D, la, lb, msk, obs, joint=False)}
    print("exp26", body, out[f"perm|exp26 geometry|{body}"], flush=True)
e28 = json.loads((ROOT / "results" / "exp28_dimensionality.json").read_text())
libpr = [(int(x["penalty"] == "0.1"), x["participation ratio"]) for x in pg["baseline|per network"] if x["seed"] < 8]
for body in ("nominal", "altered"):
    vals = e28[f"{body}|participation ratio rule"]["values"]
    new = [(int("ac0.1_" in k), v) for k, v in vals.items()]
    allv = np.array([v for _, v in libpr + new]); alll = np.array([l for l, _ in libpr + new]); nl = len(libpr)
    def score(labels):
        lt = labels[:nl]; thr = (np.median(allv[:nl][lt == 0]) + np.median(allv[:nl][lt == 1])) / 2
        return int(np.sum((allv[nl:] > thr).astype(int) == labels[nl:]))
    obs = score(alll); k = sum(score(rng.permutation(alll)) >= obs for _ in range(NPERM))
    out[f"perm|exp28 PR rule|{body}"] = {"hits": obs, "p_perm": (k + 1) / (NPERM + 1)}
    print("exp28", body, out[f"perm|exp28 PR rule|{body}"], flush=True)
(ROOT / "results" / "review33_checks.json").write_text(json.dumps(out, indent=1))
