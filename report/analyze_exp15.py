"""Exp 15 summary: hold-epoch controller identification with feasible perturbations, and recovery of the
slowest hold timescale. Reads results/exp5_realistic/perturbation_*_d1.json, writes results/exp15_summary.json.

irf_err: relative error of the controller impulse response over 300 ms (1.0 = predicting zero).
'selected' = the method the data-only rule picks (lowest held-out probe-response score); 'best' = lowest error
in hindsight (needs the ground truth). Realistic = 32 recorded units, noise variance equal to signal variance.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "exp5_realistic"
GROUPS = {"gru64": "perturbation_gru64_s[012]_d1", "gru256": "perturbation_gru256_s2?_d1",
          "ac0.001": "perturbation_gru64_base-ac0.001_s[012]_d1", "ac0.1": "perturbation_gru64_base-ac0.1_s[012]_d1"}
# held-out networks trained after the rule was fixed (exp_15 doc): PBSID tau_eig_s, cursor + force, realistic;
# prediction penalty 0.001 > penalty 0.1; success if AUC over the 25 pairs >= 0.84
HELDOUT = {"ac0.001": "perturbation_gru64_base-ac0.001_s[34567]_d1", "ac0.1": "perturbation_gru64_base-ac0.1_s[34567]_d1"}
FAMILY_TAGS = {"sensory probes": ("probe61",), "cursor jitter": ("cursor1",), "hand-force noise": ("force1",),
               "cursor + force": ("cursor+force0",), "force pulses": ("pulses1",)}


def methods(c):
    return {m: v for m, v in c["methods"].items() if not m.startswith("_") and "@" not in m}


def main():
    data = {g: [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(R / f"{p}.json")))] for g, p in GROUPS.items()}
    kernel = {}
    for g in ("gru64", "gru256"):
        for fam, (tag,) in FAMILY_TAGS.items():
            for setting in ("ideal", "realistic"):
                best, sel, arx, prop, vis = [], [], [], [], []
                for d in data[g]:
                    c = next(c for c in d["conditions"] if c["tag"] == f"{tag}_{setting}")
                    ms = methods(c)
                    b = min(ms, key=lambda m: ms[m]["irf_err"])
                    best.append(ms[b]["irf_err"]); prop.append(ms[b]["irf_err_proprio"]); vis.append(ms[b]["irf_err_visual"])
                    sel.append(ms[min(ms, key=lambda m: ms[m]["probe_score"])]["irf_err"])
                    arx.append(ms["ARX_OLS"]["irf_err"])
                kernel[f"{g}|{fam}|{setting}"] = {"best": best, "selected": sel, "arx": arx,
                                                      "best_proprio": prop, "best_visual": vis}
    tau = {}
    for setting in ("ideal", "realistic"):
        rows = []
        for g in ("ac0.001", "gru64", "ac0.1"):
            for d in data[g]:
                c = next(c for c in d["conditions"] if c["tag"] == f"cursor+force0_{setting}")
                rows.append({"class": g, "seed": d["seed"], "truth": c["methods"]["_truth"]["tau_eig_full_s"],
                             **{m: v["tau_eig_s"] for m, v in methods(c).items()}})
        out = {"rows": rows}
        for m in ("ARX_OLS", "InputDSA", "PBSID"):
            est = np.array([r[m] for r in rows]); tru = np.array([r["truth"] for r in rows])
            lo = est[[r["class"] == "ac0.1" for r in rows]]; hi = est[[r["class"] == "ac0.001" for r in rows]]
            out[m] = {"spearman": float(spearmanr(est, tru).statistic),
                      "auc_low_vs_high_penalty": float(np.mean([(a > b) + 0.5 * (a == b) for a in hi for b in lo])),
                      "range": [float(est.min()), float(est.max())]}
        tru = np.array([r["truth"] for r in rows])
        out["truth_auc"] = float(np.mean([(a > b) for a in tru[:3] for b in tru[6:]]))
        tau[setting] = out
    alt = ("damp1", "damp2", "inert1.5", "inert2")
    hand = lambda h: float(np.mean([h[b]["force"]["hand"] for b in alt]))
    transfer = {"floor": [], "selected": []}
    for g in ("gru64", "gru256"):
        for d in data[g]:
            c = next(c for c in d["conditions"] if c["tag"] == "cursor+force0_realistic")
            ms = {m: v for m, v in methods(c).items() if "hybrid" in v}
            transfer["floor"].append(hand(d["truth_floor_hybrid"]))
            transfer["selected"].append(hand(ms[min(ms, key=lambda m: ms[m]["probe_score"])]["hybrid"]))
    held = {g: [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(R / f"{p}.json")))] for g, p in HELDOUT.items()}
    if all(len(v) == 5 for v in held.values()):
        rows = []
        for g, ds in held.items():
            for d in ds:
                c = next(c for c in d["conditions"] if c["tag"] == "cursor+force0_realistic")
                rows.append({"class": g, "seed": d["seed"], "truth": c["methods"]["_truth"]["tau_eig_full_s"],
                             **{m: v["tau_eig_s"] for m, v in methods(c).items()}})
        ho = {"rows": rows}
        rng_ = np.random.default_rng(0)
        for m in ("PBSID", "ARX_OLS", "InputDSA", "truth"):
            hi = np.array([r[m] for r in rows if r["class"] == "ac0.001"]); lo = np.array([r[m] for r in rows if r["class"] == "ac0.1"])
            a = lambda x, y: float(np.mean([(u > v) + 0.5 * (u == v) for u in x for v in y]))
            allv = np.r_[hi, lo]
            null = [a(*np.split(rng_.permutation(allv), 2)) for _ in range(5000)]
            ho[m] = {"auc": a(hi, lo), "p_one_sided": float(np.mean(np.array(null) >= a(hi, lo) - 1e-12)),
                     "hi": hi.tolist(), "lo": lo.tolist()}
        allrows = tau["realistic"]["rows"] + rows
        ho["spearman_all"] = {m: float(spearmanr([r[m] for r in allrows], [r["truth"] for r in allrows]).statistic) for m in ("PBSID", "ARX_OLS", "InputDSA")}
        ho["n_all"] = len(allrows)
        ho["success"] = ho["PBSID"]["auc"] >= 0.84
        tau["heldout"] = ho
        print("held-out", {m: (ho[m]["auc"], ho[m]["p_one_sided"]) for m in ("PBSID", "ARX_OLS", "InputDSA", "truth")}, ho["spearman_all"])
    per_method = {}
    for g in ("gru64", "gru256"):
        for d in data[g]:
            c = next(c for c in d["conditions"] if c["tag"] == "cursor+force0_realistic")
            ms = methods(c)
            for m, v in ms.items():
                per_method.setdefault(m, []).append(v["irf_err"])
            per_method.setdefault("data-only choice", []).append(ms[min(ms, key=lambda m: ms[m]["probe_score"])]["irf_err"])
    res = {"kernel": kernel, "tau": tau, "per_method_cursor_force_32": per_method, "transfer_cursor_force_32": transfer}
    (ROOT / "results" / "exp15_summary.json").write_text(json.dumps(res, indent=1))
    for k, v in kernel.items():
        print(k.ljust(40), "best", np.round(v["best"], 2), "selected", np.round(v["selected"], 2))
    for s, o in ((k, v) for k, v in tau.items() if k != "heldout"):
        print(s, {m: o[m] for m in ("ARX_OLS", "InputDSA", "PBSID")}, "truth_auc", o["truth_auc"])


if __name__ == "__main__":
    main()
