"""Experiment 14: held-out test of the two-axis comparison protocol on a factorial library
(feedback regime {base, highfb} x cue timing {random, fixed}, GRU-64 seeds 0-3), with the decision
rule fixed in advance (exp_14_factorial_protocol_2026-11-02.md):
  feedback factor <- nearest network by the post-reach-hold sensory->EMG kernel (IV, force noise);
  timing factor   <- nearest network by whole-trial DSA (natural recording);
  the animal's own network excluded; success = both factors correct (chance 25 %).
Comparators: one measure for both factors, and the average of the two normalized distances.
Writes results/exp14_factorial.json"""
from __future__ import annotations

import json
from pathlib import Path

import exp5_discrimination as e5
import numpy as np

from analyze_helpers import wilson

ROOT = Path(__file__).resolve().parents[1]
import sys
SEEDS = tuple(range(int(sys.argv[1]))) if len(sys.argv) > 1 else (0, 1, 2, 3)
NETS = [(64, f"{fb}{t}", s) for fb in ("base", "highfb") for t in ("", "-fixed") for s in SEEDS]


def dist(sigs, a, b, body, cond, name):
    A, B = sigs[a][f"{body}|{cond}|0|{name}"], sigs[b][f"nominal|{cond}|1|{name}"]
    fam = name.split("/")[0]
    if fam == "DSA":
        return e5.d_eig_wasserstein(A, B)
    if fam == "geometry":
        return e5.d_cka(A, B)
    return e5.d_euclid(A, B)


def main():
    sigs = {c: dict(np.load(e5.OUT / "sig" / f"{e5.tag_of(*c)}.npz")) for c in NETS}
    fb = lambda c: c[1].split("-")[0]
    tm = lambda c: "fixed" if c[1].endswith("-fixed") else "random"
    n = len(NETS)
    out = {}
    for body in ("nominal", "altered"):
        M = {}
        for key, (cond, name) in {"emg_post": ("force", "ctrl_emg_iv/post"), "dsa_all": ("natural", "DSA/all"),
                                  "behavior": ("natural", "behavior/all"), "geometry": ("natural", "geometry/all")}.items():
            D = np.full((n, n), np.nan)
            for i, a in enumerate(NETS):
                for j, b in enumerate(NETS):
                    if a != b:
                        D[i, j] = dist(sigs, a, b, body, cond, name)
            M[key] = D
        M["average"] = 0.5 * (M["emg_post"] / np.nanmedian(M["emg_post"]) + M["dsa_all"] / np.nanmedian(M["dsa_all"]))
        rules = {"two-axis protocol": ("emg_post", "dsa_all"), "EMG kernel only": ("emg_post", "emg_post"),
                 "DSA only": ("dsa_all", "dsa_all"), "behavior only": ("behavior", "behavior"),
                 "geometry only": ("geometry", "geometry"), "average of the two distances": ("average", "average")}
        for rname, (kf, kt) in rules.items():
            hf, ht, both = [], [], []
            for i, a in enumerate(NETS):
                jf, jt = int(np.nanargmin(M[kf][i])), int(np.nanargmin(M[kt][i]))
                f_ok, t_ok = fb(NETS[jf]) == fb(a), tm(NETS[jt]) == tm(a)
                hf.append(f_ok); ht.append(t_ok); both.append(f_ok and t_ok)
            res = {"feedback": float(np.mean(hf)), "timing": float(np.mean(ht)), "both": float(np.mean(both)),
                   "both_ci": wilson(int(np.sum(both)), n), "feedback_ci": wilson(int(np.sum(hf)), n), "timing_ci": wilson(int(np.sum(ht)), n)}
            out[f"{body}|{rname}"] = res
            print(f"{body:8s} {rname:30s} feedback {res['feedback']:.2f} timing {res['timing']:.2f} both {res['both']:.2f} {np.round(res['both_ci'], 2)}")
    (ROOT / "results" / ("exp14_factorial.json" if len(SEEDS) == 4 else f"exp14_factorial_{len(SEEDS)}seeds.json")).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
