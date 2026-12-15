"""Exp 16: the proposed two-axis protocol tested as proposed (rules fixed in exp_16_protocol_as_proposed_2026-11-02.md).
Library: feedback regime {base, highfb} x activity penalty {0.001, 0.1}, GRU-64, seeds 0-7 (32 networks).
  feedback factor <- regime of the nearest network by the post-hold IV sensory->EMG kernel (force noise), own excluded
  penalty factor  <- class whose library median log slowest-timescale (PBSID, cursor + force, 32 noisy units; own
                     excluded; feedback regimes pooled) is nearest the animal's log timescale
Comparators: nearest network by natural behavior / EMG kernel / DSA for both factors.
Also: intermediate contrast, PBSID timescale, penalty 0.01 (base s3-7) vs 0.1 (s3-7), pass if AUC >= 0.84.
Writes results/exp16_protocol.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import exp5_discrimination as e5  # noqa: E402
import exp14_factorial as f14  # noqa: E402
from analyze_helpers import wilson  # noqa: E402

R = ROOT / "results" / "exp5_realistic"
NETS = [(64, f"{fb}-ac{ac}", s) for fb in ("base", "highfb") for ac in ("0.001", "0.1") for s in range(8)]
fbk = lambda c: c[1].split("-")[0]
pen = lambda c: c[1].split("-ac")[1]


def tau_of(regime, seed):
    name = f"perturbation_gru64_s{seed}_d1.json" if regime == "base" else f"perturbation_gru64_{regime}_s{seed}_d1.json"
    d = json.loads((R / name).read_text())
    c = next(c for c in d["conditions"] if c["tag"] == "cursor+force0_realistic")
    return c["methods"]["PBSID"]["tau_eig_s"], c["methods"]["_truth"]["tau_eig_full_s"]


def main():
    sigs = {c: dict(np.load(e5.OUT / "sig" / f"{e5.tag_of(*c)}.npz")) for c in NETS}
    tau = {c: tau_of(c[1], c[2]) for c in NETS}
    n = len(NETS)
    out = {"tau": {e5.tag_of(*c): tau[c] for c in NETS}}
    # penalty factor from the timescale
    pen_hits = []
    for i, a in enumerate(NETS):
        med = {p: np.median([np.log(tau[b][0]) for b in NETS if b != a and pen(b) == p]) for p in ("0.001", "0.1")}
        pen_hits.append(min(med, key=lambda p: abs(np.log(tau[a][0]) - med[p])) == pen(a))
    for body in ("nominal", "altered"):
        M = {}
        for key, (cond, name) in {"emg": ("force", "ctrl_emg_iv/post"), "beh": ("natural", "behavior/all"), "dsa": ("natural", "DSA/all")}.items():
            D = np.full((n, n), np.inf)
            for i, a in enumerate(NETS):
                for j, b in enumerate(NETS):
                    if i != j:
                        D[i, j] = f14.dist(sigs, a, b, body, cond, name)
            M[key] = D
        nn = lambda k, i: NETS[int(np.argmin(M[k][i]))]
        rules = {"protocol (EMG kernel + timescale)": ([fbk(nn("emg", i)) == fbk(a) for i, a in enumerate(NETS)], pen_hits),
                 "behavior only": ([fbk(nn("beh", i)) == fbk(a) for i, a in enumerate(NETS)], [pen(nn("beh", i)) == pen(a) for i, a in enumerate(NETS)]),
                 "EMG kernel only": ([fbk(nn("emg", i)) == fbk(a) for i, a in enumerate(NETS)], [pen(nn("emg", i)) == pen(a) for i, a in enumerate(NETS)]),
                 "DSA only": ([fbk(nn("dsa", i)) == fbk(a) for i, a in enumerate(NETS)], [pen(nn("dsa", i)) == pen(a) for i, a in enumerate(NETS)])}
        for rule, (hf, hp) in rules.items():
            both = [x and y for x, y in zip(hf, hp)]
            out[f"{body}|{rule}"] = {"feedback": int(sum(hf)), "penalty": int(sum(hp)), "both": int(sum(both)), "n": n,
                                     "both_ci": wilson(int(sum(both)), n),
                                     "penalty_p": float(binomtest(int(sum(hp)), n, 0.5, alternative="greater").pvalue)}
    out["pass_penalty"] = int(sum(pen_hits)) >= 22
    out["pass_feedback"] = out["nominal|protocol (EMG kernel + timescale)"]["feedback"] >= 24
    out["pass_both_vs_behavior"] = out["nominal|protocol (EMG kernel + timescale)"]["both"] > out["nominal|behavior only"]["both"]
    # does feedback regime shift the timescale? (true and estimated, by cell)
    out["tau_by_cell"] = {f"{fb}|{p}": {"est": [tau[c][0] for c in NETS if fbk(c) == fb and pen(c) == p],
                                         "true": [tau[c][1] for c in NETS if fbk(c) == fb and pen(c) == p]}
                          for fb in ("base", "highfb") for p in ("0.001", "0.1")}
    # intermediate contrast
    hi = [tau_of("base", s)[0] for s in range(3, 8)]; lo = [tau_of("base-ac0.1", s)[0] for s in range(3, 8)]
    hit = [tau_of("base", s)[1] for s in range(3, 8)]; lot = [tau_of("base-ac0.1", s)[1] for s in range(3, 8)]
    a = lambda x, y: float(np.mean([(u > v) + 0.5 * (u == v) for u in x for v in y]))
    rng = np.random.default_rng(0); allv = np.r_[hi, lo]
    null = [a(*np.split(rng.permutation(allv), 2)) for _ in range(5000)]
    out["intermediate"] = {"auc": a(hi, lo), "p": float(np.mean(np.array(null) >= a(hi, lo) - 1e-12)), "truth_auc": a(hit, lot),
                           "est_01": hi, "est_1": lo, "pass": a(hi, lo) >= 0.84}
    (ROOT / "results" / "exp16_protocol.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        if k not in ("tau", "tau_by_cell"):
            print(k, v)


if __name__ == "__main__":
    main()
