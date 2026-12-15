"""Aggregate results/ into report/report.json (compact, downsampled) for the HTML report.

Run: python report/build_report_data.py
"""

from __future__ import annotations

import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def r3(x, nd=4):
    if x is None:
        return None
    if isinstance(x, (list, tuple, np.ndarray)):
        return [r3(v, nd) for v in x]
    x = float(x)
    if not np.isfinite(x):
        return None
    return float(f"{x:.{nd}g}")


def q(vals):
    """median and 10/90 percentiles over replicates."""
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return None
    return [r3(np.median(v)), r3(np.percentile(v, 10)), r3(np.percentile(v, 90))]


# ---------------------------------------------------------------------------
def exp1_pointmass():
    s = json.loads((RES / "exp1_pointmass" / "summary.json").read_text())
    nom = np.load(RES / "exp1_pointmass" / "nominal.npz")
    tr = np.load(RES / "exp1_pointmass" / "intervention_traces.npz")
    out = {"gains": {g: {"tau_e_s": v["tau_e_s"], "half_life_s": r3(v["half_life_s"]), "L_norm": r3(v["L_norm"])}
                     for g, v in s["gains"].items()},
           "nominal_match": s["nominal_match_maxabs"], "max_abs_ctrl": r3(s["max_abs_ctrl"]), "selected": s["selected"]}
    # nominal traces: hand paths for 8 reaches (both gains identical) + h_x(t) for reach 0
    out["nominal"] = {
        "hand": {g: r3(nom[f"{g}_z"][:, :, :2] * 100, 3) for g in ("low", "high")},     # cm, [8, T+1, 2]
        "h_reach0": {g: r3(nom[f"{g}_h"][0] * np.array([100, 100, 100, 100]), 3) for g in ("low", "high")},
        "u_reach0": {g: r3(nom[f"{g}_u"][0], 3) for g in ("low", "high")},
    }
    out["nominal_fit"] = {g: {"rank": v["rank"], "sv": r3(v["sv"]), "A_err": r3(v["A_err"]), "B_err": r3(v["B_err"])}
                          for g, v in s["nominal_fit"].items()}
    out["family"] = [{"tau_e_s": r3(f["tau_e_s"]), "peak_cm": r3(f["cursor_peak_hand_cm"]), "hand_x": r3(f["cursor_hand_x"], 3)}
                     for f in s["nominal_family"]]
    # probed recovery: median / 10-90 % across reps
    agg = defaultdict(list)
    for r in s["probed"]:
        for k, v in r.items():
            if k.endswith("_err") or k in ("cc_min",):
                agg[(r["cond"], r["gain"], r["amp"], k)].append(v)
    rec = defaultdict(dict)
    for (cond, g, amp, k), vals in agg.items():
        rec[f"{cond}|{g}"].setdefault(str(amp), {})[k] = q(vals)
    out["recovery"] = rec
    # held-out interventions: scores + traces (direction-0 reach; perturbation index 2 = +y)
    out["interventions"] = s["interventions"]
    traces = {}
    for g in ("low", "high"):
        for kind in ("force", "cursor", "replay"):
            d = {"true_hand": r3(tr[f"{g}_true_{kind}_hand"][:, :, :] * 100, 3),
                 "true_hn": r3(np.linalg.norm(tr[f"{g}_true_{kind}_h"], axis=-1) * 100, 3)}
            for m in ("IV", "nominal-only"):
                key = f"{g}_{m}_{kind}_hand"
                if key in tr:
                    d[f"{m}_hand"] = r3(tr[key] * 100, 3)
                    d[f"{m}_hn"] = r3(np.linalg.norm(tr[f"{g}_{m}_{kind}_h"], axis=-1) * 100, 3)
            traces[f"{g}|{kind}"] = d
    out["traces"] = traces
    return out


def exp2_pointmass():
    s = json.loads((RES / "exp2_pointmass" / "summary.json").read_text())
    tr = np.load(RES / "exp2_pointmass" / "traces.npz")
    out = {"bodies": s["config"]["bodies"], "ground_truth": {b: {"loop_eigs": r3(g["loop_eigs"]), "tau": r3(g["loop_tau_max_s"]),
                                                                  "freq": r3(g["loop_freq_max_hz"]), "A_diff": g["A_minus_orig"]}
                                                              for b, g in s["ground_truth"].items()}}
    agg = defaultdict(list)
    for r in s["condition_fits"]:
        for k, v in r.items():
            if isinstance(v, (int, float)) and k != "rep":
                agg[(r["body"], k)].append(v)
    out["fits"] = defaultdict(dict)
    for (b, k), vals in agg.items():
        out["fits"][b][k] = q(vals)
    dmd_eigs = {}
    for r in s["condition_fits"]:
        if r["rep"] == 0 and "DMD_eigs" in r:
            dmd_eigs[r["body"]] = r3(r["DMD_eigs"])
    out["dmd_eigs"] = dmd_eigs
    tagg = defaultdict(list)
    for e in s["transfer"]:
        for m in ("OLS", "IV", "InputDSA", "truth", "orig_loop"):
            if m in e:
                for var in ("h", "u", "hand"):
                    tagg[(e["body"], m, var)].append(e[m][var])
    out["transfer"] = defaultdict(lambda: defaultdict(dict))
    for (b, m, var), vals in tagg.items():
        out["transfer"][b][m][var] = q(vals)
    out["dsa_vs_orig"] = {k: r3(v) for k, v in (s.get("dsa_vs_orig") or {}).items()}
    traces = {}
    for b in s["config"]["bodies"]:
        d = {"true_hand": r3(tr[f"{b}_intact_hand"][:, :, :] * 100, 3),
             "sens_replay_hand": r3(tr[f"{b}_sens_replay_hand"] * 100, 3),
             "cmd_replay_hand": r3(tr[f"{b}_cmd_replay_hand"] * 100, 3)}
        if f"transfer_{b}_IV_hand" in tr:
            d["IV_hand"] = r3(tr[f"transfer_{b}_IV_hand"] * 100, 3)
        traces[b] = d
    traces["orig_loop_hand"] = r3(tr["orig_intact_hand"] * 100, 3)
    out["traces"] = traces
    return out


def exp3_pointmass():
    s = json.loads((RES / "exp3_pointmass" / "summary.json").read_text())
    out = {"taus": s["taus"], "budgets": s["budgets"], "G": s["G"], "sigma_q": s["sigma_q"], "cells": {}}
    meths = ("OLS", "IV", "InputDSA", "PBSID", "ResDyn")
    for c in s["cells"]:
        agg = defaultdict(list)
        for r in c["rows"]:
            for k, v in r.items():
                if isinstance(v, (int, float)) and k not in ("N", "rep"):
                    agg[(r["N"], k)].append(v)
        cell = {"tau_true_s": r3(c["tau_true_s"]), "rho_true": r3(c["rho_true"]), "hp": c["hp"], "by_N": {}}
        for N in s["budgets"]:
            cell["by_N"][str(N)] = {k: q(agg[(N, k)]) for (n_, k) in agg if n_ == N}
        cell["held_out"] = {kind: {m: {v: r3(x) for v, x in d.items()} for m, d in c["held_out"][kind].items()}
                            for kind in c["held_out"]}
        out["cells"][f"{c['g']}|{c['tau']:g}"] = cell     # key matches JS String(tau)
    out["methods"] = meths
    return out


def arm_runs(sub):
    files = sorted(glob.glob(str(RES / sub / "gru*.json")))
    return {Path(f).stem: json.loads(Path(f).read_text()) for f in files}


def exp1_arm():
    runs = arm_runs("exp1_arm")
    out = {}
    for tag, s in runs.items():
        out[tag] = {"size": s["size"], "regime": s["regime"], "seed": s["seed"],
                    "behavior": {k: (r3(np.mean(v)) if isinstance(v, list) else r3(v)) for k, v in s["behavior"].items()},
                    "feedback": {k: r3(v) for k, v in s["feedback"].items()},
                    "windows": {amp: {w: {k: r3(v) for k, v in d.items()} for w, d in ws.items()} for amp, ws in s["windows"].items()},
                    "nominal_rank": s.get("nominal_rank_1e-6")}
        npz = RES / "exp1_arm" / f"{tag}_traces.npz"
        if npz.exists():
            t = np.load(npz)
            out[tag]["traces"] = {"nom_finger": r3((t["nom_finger"] - t["nom_finger"][:, :1]) * 100, 3),
                                  "cursor_lat": r3(t["cursor_lat"][:, 100:200] * 100, 3),
                                  "pulse_lat": r3(t["pulse_lat"][:, 100:200] * 100, 3)}
    return out


def exp2_arm():
    runs = arm_runs("exp2_arm")
    out = {}
    for tag, s in runs.items():
        d = {"size": s["size"], "seed": s["seed"], "amp": s["amp"], "pulse_N": s["pulse_N"], "iv_lag": s["iv_lag"],
             "amp_sweep": s.get("amp_sweep"), "equilibrium": s["equilibrium"],
             "ground_truth": {b: {k: g.get(k) for k in ("eq_shift", "loop_rho", "loop_tau_max_s", "loop_eigs_top", "cocontraction",
                                                       "saturated_frac", "excluded")} for b, g in s["ground_truth"].items()},
             "fits": s["condition_fits"], "transfer": s["transfer"], "dsa_vs_orig": s.get("dsa_vs_orig")}
        npz = RES / "exp2_arm" / f"{tag}_traces.npz"
        if npz.exists():
            t = np.load(npz)
            tr = {}
            for k in t.files:
                if k.endswith("_hand"):
                    tr[k] = r3(t[k][:, 15:60] * 100, 3)     # cm, from 50 ms before pulse onset
            d["traces"] = tr
        out[tag] = d
    return json.loads(json.dumps(out, default=lambda o: r3(o)))


def exp3_arm():
    runs = arm_runs("exp3_arm")
    out = {}
    for tag, s in runs.items():
        agg = defaultdict(list)
        for r in s["rows"]:
            for k, v in r.items():
                if isinstance(v, (int, float)) and k not in ("N", "rep"):
                    agg[(r["N"], k)].append(v)
        by_N = defaultdict(dict)
        for (N, k), vals in agg.items():
            by_N[str(N)][k] = q(vals)
        out[tag] = {"size": s["size"], "seed": s["seed"], "g": s["g"], "tau": s["tau"], "tau_star_s": r3(s["tau_star_s"]),
                    "visited_vs_star": {k: r3(v) for k, v in s["visited_vs_star"].items()}, "by_N": by_N,
                    "held_out": s["held_out_pulse"]}
    return out


def dsatune():
    """InputDSA re-tuning (results/inputdsa_tuning): point mass Exp 3 cells, arm Exp 3 and Exp 2."""
    D = RES / "inputdsa_tuning"
    rules = ("first_pass", "onestep", "probe", "oracle")
    out = {"pm": {}, "arm3": [], "arm2": []}
    for f in sorted(D.glob("pm_cell_??.json")):
        s = json.loads(f.read_text())
        agg = defaultdict(list)
        for r in s["rows"]:
            for k, v in r.items():
                if isinstance(v, (int, float)) and k not in ("N", "rep"):
                    agg[(r["N"], k)].append(v)
        by_N = defaultdict(dict)
        for (N, k), vals in agg.items():
            by_N[str(N)][k] = q(vals)
        out["pm"][f"{s['g']}|{s['tau']:g}"] = {"tau_true_s": r3(s["tau_true_s"]), "chosen": s["chosen"], "by_N": by_N,
                                               "held_out": s["held_out"]}
    for f in sorted(D.glob("arm3_*.json")):
        if f.stem.endswith("_quick"):
            continue
        s = json.loads(f.read_text())
        keys = [k for k in s["rows"][0] if isinstance(s["rows"][0][k], (int, float)) and k not in ("N", "rep")]
        out["arm3"].append({"size": s["size"], "seed": s["seed"], "g": s["g"], "tau": s["tau"], "k_val": s["k_val"],
                            "chosen": s["chosen"], "med": {k: r3(np.median([r[k] for r in s["rows"] if k in r])) for k in keys},
                            "held_out": s["held_out_pulse"]})
    for f in sorted(D.glob("arm2_*.json")):
        if f.stem.endswith("_quick"):
            continue
        s = json.loads(f.read_text())
        out["arm2"].append({"size": s["size"], "seed": s["seed"], "chosen": s["chosen"], "k_val": s["k_val"],
                            "fits": s["condition_fits"], "transfer": s["transfer"]})
    out["rules"] = rules
    return out


def main():
    rep = {}
    for name, fn in (("exp1_pm", exp1_pointmass), ("exp2_pm", exp2_pointmass), ("exp3_pm", exp3_pointmass),
                     ("exp1_arm", exp1_arm), ("exp2_arm", exp2_arm), ("exp3_arm", exp3_arm), ("dsatune", dsatune)):
        try:
            rep[name] = fn()
            print(f"{name}: ok")
        except FileNotFoundError as e:
            print(f"{name}: missing ({e})")
    txt = json.dumps(rep, separators=(",", ":"), default=lambda o: r3(o))
    txt = re.sub(r"NaN|Infinity|-Infinity", "null", txt)
    (ROOT / "report" / "report.json").write_text(txt)
    print(f"report.json: {len(txt) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
