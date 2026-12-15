"""Figure data for the paper page (report/paper.html): selected Exp 1-4 numbers from report.json
plus the Exp 5 (model discrimination) and Exp 6 (time-varying dynamics) results.

Run: python report/build_report_data.py && python report/analyze_exp5.py && python report/build_paper_data.py
Writes report/paper_data.json
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def r(x, nd=3):
    if isinstance(x, (list, tuple, np.ndarray)):
        return [r(v, nd) for v in x]
    if x is None or not np.isfinite(float(x)):
        return None
    return float(f"{float(x):.{nd}g}")


def fig1(rep):
    """Point mass: identical reaches from two observer gains; different cursor responses."""
    pm = rep["exp1_pm"]
    hand = pm["nominal"]["hand"]                                  # cm, [8, T+1, 2]
    tr = {g: pm["traces"][f"{g}|cursor"] for g in ("low", "high")}
    out = {"nominal_hand": {g: r(np.asarray(hand[g])[:, ::2], 3) for g in ("low", "high")},
           "nominal_max_diff": pm["nominal_match"],
           "cursor_true": {g: r(np.asarray(tr[g]["true_hand"])[0][:, 0], 3) for g in ("low", "high")},
           "cursor_nominal_only": {g: r(np.asarray(tr[g]["nominal-only_hand"])[0][:, 0], 3) for g in ("low", "high")},
           "cursor_iv": {g: r(np.asarray(tr[g]["IV_hand"])[0][:, 0], 3) for g in ("low", "high")},
           "nominal_rank": pm["nominal_fit"]["low"]["rank"],
           "heldout": {g: {m: {k: r(v["hand"]) for k, v in pm["interventions"][g][m].items()}
                           for m in ("nominal-only", "OLS", "IV", "InputDSA")} for g in ("low", "high")},
           "gains": pm["gains"]}
    return out


def fig3(rep):
    """Point mass under persistent upstream drive (G = velocity direction): impulse-response error
    vs correlation time (N = 400) and vs trial budget (tau = 0.2 s)."""
    cells, tune = rep["exp3_pm"]["cells"], rep["dsatune"]["pm"]
    taus = rep["exp3_pm"]["taus"]
    meths = {"OLS": "OLS_irf_err", "IV": "IV_irf_err"}
    vs_tau = {m: [] for m in ("OLS", "IV", "InputDSA (one-step tuned)", "InputDSA (probe tuned)")}
    tau_est = {m: [] for m in ("OLS", "IV", "ResDyn")}
    key = lambda t: f"vel|{t:g}"
    for t in taus:
        c, u = cells[key(t)]["by_N"]["400"], tune[key(t)]["by_N"]["400"]
        vs_tau["OLS"].append(r(c["OLS_irf_err"])); vs_tau["IV"].append(r(c["IV_irf_err"]))
        vs_tau["InputDSA (one-step tuned)"].append(r(u["onestep_irf_err"])); vs_tau["InputDSA (probe tuned)"].append(r(u["probe_irf_err"]))
        for m in tau_est:
            tau_est[m].append(r(c[f"{m}_tau_s"]))
    budgets = rep["exp3_pm"]["budgets"]
    vs_N = {m: [] for m in vs_tau}
    for N in budgets:
        c, u = cells["vel|0.2"]["by_N"][str(N)], tune["vel|0.2"]["by_N"][str(N)]
        vs_N["OLS"].append(r(c["OLS_irf_err"])); vs_N["IV"].append(r(c["IV_irf_err"]))
        vs_N["InputDSA (one-step tuned)"].append(r(u["onestep_irf_err"])); vs_N["InputDSA (probe tuned)"].append(r(u["probe_irf_err"]))
    return {"taus": taus, "budgets": budgets, "vs_tau": vs_tau, "vs_N": vs_N, "tau_est": tau_est,
            "tau_true": cells["vel|0.2"]["tau_true_s"], "heldout": cells["vel|0.2"]["held_out"],
            "heldout_tuned": tune["vel|0.2"]["held_out"]}


def fig4(rep):
    """Point mass, same controller on six bodies: DSA says the dynamics differ; the controller fit
    on the original body transfers, the original-loop model does not."""
    e2 = rep["exp2_pm"]
    bodies = list(e2["bodies"])
    return {"bodies": bodies, "params": e2["bodies"], "dsa": [r(e2["dsa_vs_orig"][b]) for b in bodies],
            "transfer": {m: [r(e2["transfer"][b][m]["hand"][0]) for b in bodies] for m in ("IV", "orig_loop")},
            "A_diff": [r(e2["ground_truth"][b]["A_diff"]) for b in bodies],
            "loop_tau": [r(e2["ground_truth"][b]["tau"]) for b in bodies]}


def fig5():
    """Exp 6: kernel error vs time from the go cue, median over the six controllers."""
    files = sorted(f for f in glob.glob(str(RES / "exp6_timevarying" / "*.json")) if "_strong" not in f)
    runs = sorted([json.loads(Path(f).read_text()) for f in files], key=lambda d: -len(d["results"]))
    ts = runs[0]["ts"]
    out = {"ts": ts, "phases": runs[0]["phases"], "controllers": [Path(f).stem for f in files], "cells": {}}
    speed = np.median([np.asarray(d["hand_speed_mps"])[np.asarray(ts)] for d in runs], 0)
    out["hand_speed"] = r(speed)
    for cell in runs[0]["results"]:
        runs_c = [d for d in runs if cell in d["results"] and "phase_means" in d["results"][cell]]
        curves = {}
        for key in runs[0]["results"][cell]["curves"]:
            vals = [d["results"][cell]["curves"][key] for d in runs_c if key in d["results"][cell]["curves"]]
            curves[key] = {"median": r(np.median(vals, 0)), "lo": r(np.min(vals, 0)), "hi": r(np.max(vals, 0)), "n": len(vals)}
        for key in ("truth_change_vs_hold", "truth_target_spread", "subspace_floor"):
            curves[key] = {"median": r(np.median([d["results"][cell][key] for d in runs_c], 0))}
        pm = {}
        for key in runs[0]["results"][cell]["phase_means"]:
            v = [d["results"][cell]["phase_means"][key] for d in runs_c if key in d["results"][cell]["phase_means"]]
            pm[key] = {ph: [r(np.median([x[ph] for x in v])), r(np.min([x[ph] for x in v])), r(np.max([x[ph] for x in v])), len(v)]
                       for ph in runs[0]["phases"]}
        out["cells"][cell] = {"curves": curves, "phase_means": pm}
    return out


def fig6():
    s = json.loads((RES / "exp5_discrimination" / "summary.json").read_text())
    sc = s["scores"]
    keep = {}
    for k, v in sc.items():
        body, cond, name = k.split("|")
        fam, ph = name.split("/")
        if ph in ("all", "phases"):
            keep[k] = {kk: r(vv) for kk, vv in v.items()}
    hand = {}
    for tag, m in s["meta"].items():
        for rid, v in m.items():
            hand.setdefault(rid, []).append(v["hand_dev_rms_mm"])
    return {"scores": keep, "pairs": s.get("pairs", {}), "hand_dev_mm": {k: r(np.median(v)) for k, v in hand.items()},
            "controllers": s["controllers"]}


def fig2c():
    """Exp 7: natural variability vs probes on the arm hold (median and range over networks)."""
    rows = []
    for f in sorted(glob.glob(str(RES / "exp7_natural" / "*.json"))):
        d = json.loads(Path(f).read_text())
        rows += d["rows"]
    out = {"budgets": [250, 1000, 4000], "n_networks": len(glob.glob(str(RES / "exp7_natural" / "*.json"))), "cells": {}}
    for drive in (0, 1):
        for probe in (0, 1):
            cell = {}
            for key in ("full_OLS", "full_IV_sub", "full_OLS_sub", "rec32_ARX_1step", "s_unexplained_by_h"):
                vals = [[r[key] for r in rows if r["drive"] == drive and r["probe"] == probe and r["N"] == N and key in r]
                        for N in out["budgets"]]
                if all(vals):
                    cell[key] = [[r(np.median(v)), r(np.min(v)), r(np.max(v))] for v in vals]
            out["cells"][f"{drive}|{probe}"] = cell
    return out


def fig8():
    f = RES / "exp8_outputnull" / "summary.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return {k: {kk: r(vv) for kk, vv in v.items() if not kk.startswith("per_")} for k, v in d["scores"].items()}


def strong_reach():
    """Exp 6 with 3x cursor + force: phase means of the time-resolved and split fits, and the fast-movement window."""
    files = sorted(glob.glob(str(RES / "exp6_timevarying" / "*_strong.json")))
    if not files:
        return None
    runs = [json.loads(Path(f).read_text()) for f in files]
    ts = np.asarray(runs[0]["ts"])
    win = {"fast": (ts >= 100) & (ts < 115), "late": (ts >= 115) & (ts < 140), "pre": (ts >= 70) & (ts < 100), "post": (ts >= 160) & (ts < 259)}
    out = {"n": len(runs)}
    cell = "noisy/cursor+force_x3"
    for k in ("global_ols", "phasedir_ols", "tvadapt_ols", "tvadapt_iv", "phasedir_iv"):
        out[k] = {w: r(np.median([np.mean(np.asarray(d["results"][cell]["curves"][k])[m]) for d in runs])) for w, m in win.items()}
    return out


def fig9():
    f = RES / "exp9_budget" / "summary.json"
    return json.loads(f.read_text()) if f.exists() else None


def fig4c():
    """Exp 10: hand nRMSE of force-pulse and cursor responses per body, median and range over networks."""
    files = sorted(glob.glob(str(RES / "exp10_transfer" / "*.json")))
    if not files:
        return None
    runs = [json.loads(Path(f).read_text()) for f in files]
    bodies = list(runs[0]["bodies"])
    out = {"bodies": bodies, "n": len(runs), "k": [d["k"] for d in runs]}
    for m in ("IV_sub", "OLS_sub", "OLS", "truth", "orig_loop"):
        for kind in ("force", "cursor"):
            for q in ("hand", "neural"):
                vals = [[d["bodies"][b][m][kind][q] for d in runs] for b in bodies]
                out[f"{m}|{kind}|{q}"] = [[r(np.median(v)), r(np.min(v)), r(np.max(v))] for v in vals]
    wins = []
    for d in runs:
        for b in bodies[1:]:
            wins.append(d["bodies"][b]["IV_sub"]["force"]["hand"] < d["bodies"][b]["orig_loop"]["force"]["hand"])
    out["iv_beats_loop_frac"] = r(np.mean(wins))
    out["ols_beats_loop_frac"] = r(np.mean([d["bodies"][b]["OLS"]["force"]["hand"] < d["bodies"][b]["orig_loop"]["force"]["hand"]
                                            for d in runs for b in bodies[1:]]))
    return out


def delay_scores():
    f = RES / "exp5_discrimination" / "summary-d5.json"
    if not f.exists():
        return None
    s = json.loads(f.read_text())
    return {"scores": {k: {kk: r(vv) for kk, vv in v.items()} for k, v in s["scores"].items()
                       if k.split("|")[2].split("/")[1] in ("all", "phases")}, "pairs": s["pairs"]}


def fig11():
    f = RES / "exp11_objective" / "summary.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    extra = {}
    for name in ("rg0.25", "adc1", "fixed", "fixed8"):
        g = RES / "exp11_objective" / f"{name}.json"
        if g.exists():
            e = json.loads(g.read_text())
            extra[name] = {"scores": {k: {kk: r(vv) for kk, vv in v.items()} for k, v in e["scores"].items()}, "gains": e["gains"]}
    return {"scores": {k: {kk: r(vv) for kk, vv in v.items()} for k, v in d["scores"].items()}, "gains": d["gains"], "extra": extra}


def arm_numbers(rep):
    """Arm facts quoted in the text."""
    out = {}
    e2 = sorted(glob.glob(str(RES / "exp2_arm" / "*.json")))
    ex = []
    for f in e2:
        d = json.loads(Path(f).read_text())
        ex.append({"tag": Path(f).stem, "n": d["n"], "excited": d["condition_fits"][0]["excited_dims"],
                   "truth_floor_hand": r(np.median([t["truth"]["hand"] for t in d["transfer"]]))})
    out["exp2"] = ex
    e1 = sorted(glob.glob(str(RES / "exp1_arm" / "*.json")))
    gains = {}
    for f in e1:
        d = json.loads(Path(f).read_text())
        gains.setdefault(f"gru{d['size']}_{d['regime']}", []).append(d["feedback"]["cursor_correction_gain"])
    out["cursor_gain"] = {k: [r(np.mean(v)), r(np.std(v))] for k, v in gains.items()}
    return out


def tau15():
    t = json.loads((RES / "exp15_summary.json").read_text())["tau"]
    pts = [{"cls": x["class"], "seed": x["seed"], "truth": r(x["truth"]), "est": r(x["PBSID"]), "held": h}
           for rows, h in ((t["realistic"]["rows"], False), (t["heldout"]["rows"], True)) for x in rows]
    return {"pts": pts, "auc": r(t["heldout"]["PBSID"]["auc"]), "p": r(t["heldout"]["PBSID"]["p_one_sided"]),
            "rho": r(t["heldout"]["spearman_all"]["PBSID"]),
            "large": [{"cls": "ac" + k.split("-ac")[1].split("_")[0], "fb": k.split("_")[1].split("-")[0], "est": r(v[0]), "truth": r(v[1])}
                      for k, v in json.loads((RES / "exp16_protocol.json").read_text())["tau"].items()]}


def main():
    rep = json.loads((ROOT / "report" / "report.json").read_text())
    data = {"fig1": fig1(rep), "fig3": fig3(rep), "fig4": fig4(rep), "fig5": fig5(), "fig6": fig6(), "fig2c": fig2c(), "fig8": fig8(), "fig9": fig9(), "fig4c": fig4c(), "delay": delay_scores(), "fig11": fig11(), "strong": strong_reach(), "factorial": json.loads((RES / "exp14_factorial_8seeds.json").read_text()), "timing_null": {k: (r(v) if isinstance(v, float) else [r(x) for x in v] if isinstance(v, list) else v) for k, v in json.loads((RES / "timing_null.json").read_text()).items()}, "combined": json.loads((RES / "combined_test.json").read_text()), "arm": arm_numbers(rep), "tau15": tau15()}
    (ROOT / "report" / "paper_data.json").write_text(json.dumps(data, separators=(",", ":")))
    print("wrote", (ROOT / "report" / "paper_data.json").stat().st_size, "bytes")


if __name__ == "__main__":
    main()
