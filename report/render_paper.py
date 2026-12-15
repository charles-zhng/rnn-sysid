"""Build the paper page: paper_template.html + paper_data.json -> paper.html.
Every number quoted in the text is filled from the data here, so text and figures stay in sync."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / "paper_data.json").read_text())


def pct(v, nd=0):
    return f"{100 * v:.{nd}f} %"


def rng(vals, nd=2):
    lo, hi = min(vals), max(vals)
    return f"{lo:.{nd}f}–{hi:.{nd}f}" if f"{lo:.{nd}f}" != f"{hi:.{nd}f}" else f"{lo:.{nd}f}"


def score(body, cond, name):
    return D["fig6"]["scores"][f"{body}|{cond}|{name}"]


def fill():
    f1, f3, f4, f5, f6, arm = D["fig1"], D["fig3"], D["fig4"], D["fig5"], D["fig6"], D["arm"]
    S = {}
    S["DATE"] = date.today().isoformat()
    S["PM_HL_LOW"] = f"{f1['gains']['low']['half_life_s']:.2f}"
    S["PM_HL_HIGH"] = f"{f1['gains']['high']['half_life_s']:.2f}"
    g = arm["cursor_gain"]
    S["GAIN_LOW"] = rng([g["gru64_lowfb"][0], g["gru256_lowfb"][0]])
    S["GAIN_HIGH"] = rng([g["gru64_highfb"][0], g["gru256_highfb"][0]])
    S["GAIN_BASE"] = rng([g["gru64_base"][0], g["gru256_base"][0]])
    hi = [v for v in f1["heldout"]["high"]["nominal-only"].values()]
    lo = [v for v in f1["heldout"]["low"]["nominal-only"].values()]
    S["NOM_HIGH"] = f"{100 * min(hi):.0f}–{100 * max(hi):.0f} %"
    S["NOM_LOW"] = f"{100 * min(lo):.0f}–{100 * max(lo):.0f} %"
    S["PROBE_ERR"] = "0.4 %"
    S["EXCITED"] = rng([e["excited"] for e in arm["exp2"]], 0)
    ols = [v[0] for t, v in zip(f3["taus"], f3["vs_tau"]["OLS"]) if t >= 0.02]
    S["OLS_ERR"] = rng(ols)
    S["OLS_TAU"] = f"{max(v[0] for v in f3['tau_est']['OLS']):.2f}"
    S["IV_ERR"] = f"{f3['vs_N']['IV'][-1][0]:.2f}"
    dsa = [v[0] for t, v in zip(f3["taus"], f3["vs_tau"]["InputDSA (probe tuned)"]) if t >= 0.02]
    S["DSA_ERR"] = rng(dsa)
    S["DSA_MIN"] = f"{min(f4['dsa'][1:]):.2f}"
    S["DSA_MAX"] = f"{max(f4['dsa'][1:]):.2f}"
    S["LOOP_MAX"] = pct(max(v for v in f4["transfer"]["orig_loop"] if v))
    # Exp 6 (median over networks; phase means)
    c = f5["cells"]["clean/probe6"]
    ts = np.asarray(f5["ts"])
    ph = {k: (ts >= a) & (ts < b) for k, (a, b) in f5["phases"].items()}
    tc = np.asarray(c["curves"]["truth_change_vs_hold"]["median"])
    sp = np.asarray(c["curves"]["truth_target_spread"]["median"])
    S["TV_CHANGE"] = f"{tc[ph['reach']].mean():.2f}"
    S["TV_SPREAD"] = f"{sp.mean():.2f}"
    pm = c["phase_means"]
    cr = f5["cells"]["noisy/cursor+force"]["phase_means"]
    S["TV_GLOBAL"] = (f"kernel error {cr['global_ols']['pre'][0]:.2f} before the go cue, {cr['global_ols']['reach'][0]:.2f} "
                      f"during the reach and {cr['global_ols']['post'][0]:.2f} after it (least squares; medians over six networks)")
    S["TV_PD_HOLD"] = f"{cr['phasedir_ols']['pre'][0]:.2f} and {cr['phasedir_ols']['post'][0]:.2f}"
    S["TV_PD_REACH"] = f"{cr['phasedir_ols']['reach'][0]:.2f}"
    S["TV_TV_REACH"] = (f"{cr['tvadapt_ols']['reach'][0]:.2f} in the reach, range {cr['tvadapt_ols']['reach'][1]:.2f}–"
                        f"{cr['tvadapt_ols']['reach'][2]:.2f} across networks; {cr['tvadapt_ols']['pre'][0]:.2f} and {cr['tvadapt_ols']['post'][0]:.2f} in the holds")
    S["TV_IDEAL"] = (f"{pm['tvadapt_ols']['pre'][0]:.2f}, {pm['tvadapt_ols']['reach'][0]:.2f} and {pm['tvadapt_ols']['post'][0]:.2f} "
                     f"(before, during and after the reach), against {pm['global_ols']['pre'][0]:.2f}, {pm['global_ols']['reach'][0]:.2f} and {pm['global_ols']['post'][0]:.2f} for one fit over the whole trial")
    cc = f5["cells"]["clean/cursor+force"]["phase_means"]
    S["TV_CF_CLEAN"] = f"{cc['tvadapt_ols']['reach'][0]:.2f}"
    # Exp 5
    a = lambda b, cnd, n: score(b, cnd, n)["auc"]
    S["GEO"] = f"{a('nominal', 'natural', 'geometry/all'):.2f}"
    S["DSA"] = f"{a('nominal', 'natural', 'DSA/all'):.2f}"
    S["IDSA"] = f"{max(a('nominal', 'natural', k) for k in ('InputDSA_A/all', 'InputDSA_A/phases', 'InputDSA_irf/all', 'InputDSA_irf/phases')):.2f}"
    S["BEH"] = f"{a('nominal', 'natural', 'behavior/all'):.2f}"
    S["CTRL_NAT"] = f"AUC {a('nominal', 'natural', 'ctrl_emg_ols/all'):.2f}"
    S["CTRL_NAT_ALT"] = f"{a('altered', 'natural', 'ctrl_emg_ols/all'):.2f}"
    hd = f6["hand_dev_mm"]
    S["HD_NAT"] = f"{hd['nominal|natural|0']:.1f}"
    S["HD_FORCE"] = f"{hd['nominal|force|0']:.1f}"
    cf = score("nominal", "force", "ctrl_emg_iv/all")
    S["CTRL_FORCE"] = f"{cf['auc']:.2f}"
    S["CTRL_FORCE_ACC"] = pct(cf["class"])
    S["CTRL_FORCE_ACC_CI"] = f"95 % interval {100 * cf['class_ci'][0]:.0f}–{100 * cf['class_ci'][1]:.0f} %; chance 17 %"
    S["CTRL_FORCE_SIZE"] = pct(cf["size"])
    S["CTRL_FORCE_REG"] = pct(cf["regime"])
    S["CTRL_FORCE_ALT"] = f"{a('altered', 'force', 'ctrl_emg_iv/all'):.2f}"
    S["CTRL_ALL"] = f"{a('nominal', 'all', 'ctrl_emg_iv/all'):.2f}"
    S["CTRL_ALL_ALT"] = f"{a('altered', 'all', 'ctrl_emg_iv/all'):.2f}"
    pb, pba = score("nominal", "force", "pert_behavior/all"), score("altered", "force", "pert_behavior/all")
    S["PB_FORCE"] = f"AUC {pb['auc']:.2f}"
    S["PB_FORCE_ACC"] = pct(pb["class"])
    S["PB_FORCE_ACC_ALT"] = pct(pba["class"])
    best = lambda cnd: max(v["auc"] for k, v in f6["scores"].items() if k.startswith(f"nominal|{cnd}|"))
    S["CURSOR_BEST"] = f"{best('cursor'):.2f}"
    S["STIM_BEST"] = f"{best('stim'):.2f}"
    S["NEUR_FORCE"] = f"{max(a('nominal', 'force', k) for k in ('ctrl_neural_iv/all', 'ctrl_neural_iv/phases')):.2f}"
    # Exp 7 (natural variability vs probes, with slow upstream input)
    c7 = D["fig2c"]
    nat, prb = c7["cells"]["1|0"], c7["cells"]["1|1"]
    nat0 = c7["cells"]["0|0"]
    med = lambda c, k: [v[0] for v in c[k]]
    S["N7"] = str(c7["n_networks"])
    S["NAT_SUNEXP"] = f"{100 * min(med(nat, 's_unexplained_by_h') + med(nat0, 's_unexplained_by_h')):.0f}–{100 * max(med(nat, 's_unexplained_by_h') + med(nat0, 's_unexplained_by_h')):.0f} %"
    S["PROBE_SUNEXP"] = f"{100 * np.median(med(prb, 's_unexplained_by_h')):.0f} %"
    S["NAT_FULL"] = f"{min(med(nat, 'full_OLS') + med(nat0, 'full_OLS')):.0f}–{max(med(nat, 'full_OLS') + med(nat0, 'full_OLS')):.0f}"
    S["NAT_REC"] = f"{min(med(nat, 'rec32_ARX_1step') + med(nat0, 'rec32_ARX_1step')):.1f}–{max(med(nat, 'rec32_ARX_1step') + med(nat0, 'rec32_ARX_1step')):.1f}"
    S["PRB_IV"] = rng(med(prb, "full_IV_sub"))
    S["PRB_LS"] = rng(med(prb, "full_OLS"))
    S["PRB_REC"] = rng(med(prb, "rec32_ARX_1step"))
    P = f6["pairs"]
    def fp(k, sign=1):
        d = sign * P[k]["auc"]["diff"]
        lo, hi = sorted(sign * np.array(P[k]["auc"]["ci"]))
        return f"{d:+.2f} (95 % interval {lo:+.2f} to {hi:+.2f})"
    S["P_OLSNAT_DROP"] = fp("least squares EMG on sensory, natural: same vs altered body")
    S["P_IV_BODY"] = fp("IV EMG kernel, force: same vs altered body", -1)
    S["P_VS_BEH"] = fp("IV EMG kernel (force) vs behavior (natural), altered body")
    S["P_VS_DSA"] = fp("IV EMG kernel (force) vs DSA (natural), altered body")
    S["P_IV_OLS"] = fp("IV vs least squares, EMG kernel, force, same body")
    S["P_IV_LOOP_NOM"] = "difference " + fp("IV EMG kernel vs loop behavior response, force, same body")
    S["P_IV_LOOP_ALT"] = fp("IV EMG kernel vs loop behavior response, force, altered body")
    S["P_NEUR_GEO"] = fp("IV neural kernel (force, per phase) vs neural geometry (natural), same body")
    S["P_BOTH"] = fp("both IV kernels vs EMG kernel alone, force, same body", -1).replace("+", "")
    S["P_OLSNAT_DROP"] = S["P_OLSNAT_DROP"].replace("+", "")
    ts5 = np.asarray(f5["ts"])
    fast, late = (ts5 >= 100) & (ts5 < 115), (ts5 >= 115) & (ts5 < 140)
    cv = lambda cell, k, w: float(np.nanmean(np.asarray(f5["cells"][cell]["curves"][k]["median"], float)[w]))
    rc, ic = "noisy/cursor+force", "clean/probe6"
    S["FAST_ALL"] = rng([cv(rc, k, fast) for k in ("global_ols", "phase_ols", "phasedir_ols")])
    S["FAST_TV"] = f"{cv(rc, 'tvadapt_ols', fast):.2f}"
    S["LATE_TV"] = f"{cv(rc, 'tvadapt_ols', late):.2f}"
    S["LATE_HOLD"] = f"{cv(rc, 'truth_change_vs_hold', late):.2f}"
    S["LATE_SPLIT"] = rng([cv(rc, k, late) for k in ("phase_ols", "phasedir_ols")])
    S["FAST_IDEAL"] = f"{cv(ic, 'tvadapt_ols', fast):.2f}"
    S["LATE_IDEAL"] = f"{cv(ic, 'tvadapt_ols', late):.2f}"
    cb = D["combined"]
    c1, c2 = cb["EMG kernel (IV) + neural geometry, reach"], cb["behavioral perturbation response + neural geometry, reach"]
    S["CMB_FB"] = f"{c1['feedback_classes']['auc']:.2f}"; S["CMB_IN"] = f"{c1['internal_classes']['auc']:.2f}"
    S["CMB_FB_ACC"] = pct(c1["feedback_classes"]["acc"]); S["CMB_IN_ACC"] = pct(c1["internal_classes"]["acc"])
    S["BASE_FB"] = f"AUC {c2['feedback_classes']['auc']:.2f}"; S["BASE_IN"] = f"{c2['internal_classes']['auc']:.2f}"
    S["GEO_ALONE_IN"] = f"{cb['neural geometry, reach, alone']['internal_classes']['auc']:.2f}"
    f9 = D["fig9"]
    g = lambda lib, model, t, u, m: f9[f"{lib}|{model}|T{t}|U{u}|{m}"]["auc"]
    S["BUDGET_TEXT"] = (
        "To size a study, we recorded every network twice with 2000 trials of force noise and recomputed the comparison "
        "measures on subsets (Figure S5). Trial count barely mattered. From 125 trials (16 per target) to 2000, the "
        f"sensory-to-EMG kernel stayed at AUC {rng([g('fb', 'gauss', t, 32, 'ctrl_emg_iv') for t in (125, 250, 500, 1000, 2000)])} "
        f"for the feedback classes and neural geometry at {rng([g('in', 'gauss', t, 32, 'geometry') for t in (125, 250, 500, 1000, 2000)])} "
        "for the internal-dynamics classes (networks given an extra population that never reaches the muscles; supplement S10). The ceiling is set by how much networks of the same class differ from each other, "
        "not by sampling noise. The number of recorded units mattered for the neural axis: geometry rose from "
        f"{g('in', 'gauss', 1000, 8, 'geometry'):.2f} with 8 units to {g('in', 'gauss', 1000, 64, 'geometry'):.2f} with 64. "
        f"For the feedback classes, more units did not turn geometry into a feedback measure: it stayed at AUC "
        f"{rng([v['auc'] for k, v in f9.items() if k.startswith('fb|gauss|T1000|') and k.endswith('|geometry')])} from 8 to 128 units "
        f"(above 64 units, only the 256-unit networks contribute), against {g('fb', 'gauss', 1000, 32, 'ctrl_emg_iv'):.2f} for the EMG kernel. "
        "Replacing Gaussian recording noise with Poisson spike counts at a 20 Hz baseline rate left the feedback axis unchanged "
        f"and lowered the neural axis (geometry {g('in', 'spikes', 1000, 32, 'geometry'):.2f} at 32 units, "
        f"{g('in', 'spikes', 1000, 128, 'geometry'):.2f} at 128). For model comparison, then, a session of a few hundred trials "
        "with subtle force noise is enough for the feedback axis, and the neural axis is limited by the number of recorded units.")
    t = D["fig4c"]
    md = lambda k: [v[0] for v in t[k]]
    S["TR_TEXT"] = (
        f"With every unit recorded and least squares (the identification data had private neural noise but no slow input, so least squares is unbiased here), "
        f"the fitted controller's error on force-pulse hand responses was nearly the same on every body: {min(md('OLS|force|hand')):.2f}–{max(md('OLS|force|hand')):.2f} "
        f"(medians over {t['n']} networks), against {min(md('truth|force|hand')):.2f}–{max(md('truth|force|hand')):.2f} for the true linearized controller. "
        f"A model of the original loop got worse as the body changed more, from {md('orig_loop|force|hand')[1]:.2f} with mild damping to {md('orig_loop|force|hand')[-1]:.2f} with doubled inertia. "
        f"The fitted controller won in {100 * t['ols_beats_loop_frac']:.0f} % of network–body pairs (the four altered bodies only; on the original body the loop model is exact), and its neural-response error was "
        f"{min(md('OLS|force|neural')):.2f}–{max(md('OLS|force|neural')):.2f} against {min(md('orig_loop|force|neural')[1:]):.2f}–{max(md('orig_loop|force|neural')[1:]):.2f}. "
        f"Restricting the fit to the 17–20 directions the probes reach (IV) doubled the error ({min(md('IV_sub|force|hand')):.2f}–{max(md('IV_sub|force|hand')):.2f}): the omitted directions matter for prediction. With every unit recorded, the network's private noise moves its state along those directions too, so least squares can fit them; the probes alone cannot, and with 32 units the private noise is not recorded well enough to help (supplement S1). "
        f"For cursor jumps, whose responses barely depend on the body, the original-loop model was as good or better "
        f"({min(md('orig_loop|cursor|hand')[1:]):.2f}–{max(md('orig_loop|cursor|hand')[1:]):.2f} against {min(md('OLS|cursor|hand')):.2f}–{max(md('OLS|cursor|hand')):.2f}). "
        "A controller model pays a fixed price for its fitting error and gains whenever the body matters.")
    chk = json.loads((HERE.parent / "results" / "review6_checks.json").read_text())
    S["OBJ_HOLD"] = rng([v["auc"] for k, v in chk.items() if k.startswith("ac_post|")])
    dl = D["delay"]
    dsc, dp = dl["scores"], dl["pairs"]
    dfp = lambda k: f"{dp[k]['auc']['diff']:+.2f} (95 % interval {dp[k]['auc']['ci'][0]:+.2f} to {dp[k]['auc']['ci'][1]:+.2f})"
    S["DELAY_TEXT"] = (
        "Real sensorimotor loops have feedback delays of tens of milliseconds. We retrained all 18 networks with every observation "
        "delayed by 50 ms (five control steps) and repeated the test. The delayed networks learned the task (final rewards within "
        "about 5 % of the undelayed ones, except for the regime trained with force pulses). The conclusions held and the contrast "
        f"sharpened. The sensory-to-EMG kernel with force noise reached AUC {dsc['nominal|force|ctrl_emg_iv/all']['auc']:.2f} on the matched body "
        f"and {dsc['altered|force|ctrl_emg_iv/all']['auc']:.2f} with the altered body. For the delayed networks, the loop-level behavioral response to force noise scored "
        f"{dsc['nominal|force|pert_behavior/all']['auc']:.2f} on the matched body and {dsc['altered|force|pert_behavior/all']['auc']:.2f} with the altered body, so under a body mismatch the IV-fitted EMG "
        f"kernel was better by {dfp('IV EMG kernel vs loop behavior response, force, altered body')} AUC. With delays, instruments also mattered: "
        f"IV beat least squares on the same data by {dfp('IV vs least squares, EMG kernel, force, same body')}. "
        f"For the delayed networks, natural-data DSA dropped from {dsc['nominal|natural|DSA/all']['auc']:.2f} to {dsc['altered|natural|DSA/all']['auc']:.2f} with the altered body. "
        f"Excluding the force-pulse regime, whose delayed networks learned the task less well, the kernel's advantage over the loop response under body mismatch was {chk['d5_no_highfb_pair']['diff']:+.2f} "
        f"(95 % interval {chk['d5_no_highfb_pair']['ci'][0]:+.2f} to {chk['d5_no_highfb_pair']['ci'][1]:+.2f}).")
    F11 = D["fig11"]
    gs = F11["gains"]
    tau = lambda cls: [g["hold_tau_s"] for g in gs if g["regime"] == cls]
    S["OBJ_TAU"] = (f"the slowest hold timescale ranged {min(tau('base')):.2f}–{max(tau('base')):.1f} s with the original penalty and "
                    f"{min(tau('base-ac0.1')):.2f}–{max(tau('base-ac0.1')):.2f} s with the highest")
    S["OBJ_GAIN"] = rng([g["cursor_correction_gain"] for g in gs])
    keys = ["nominal|natural|behavior/all", "nominal|natural|geometry/reach", "nominal|natural|DSA/all", "nominal|force|pert_behavior/all",
            "nominal|force|ctrl_emg_iv/all", "nominal|force|ctrl_neural_iv/reach"]
    S["OBJ_AUC"] = rng([F11["scores"][k]["auc"] for k in keys])
    S["SEED_AUC"] = rng([F11["scores"][k]["seed_auc"] for k in keys])
    ex = F11["extra"]
    S["RG_AUC"] = rng([ex["rg0.25"]["scores"][k]["auc"] for k in keys]); S["ADC_AUC"] = rng([ex["adc1"]["scores"][k]["auc"] for k in keys])
    S["RG_SEED"] = rng([ex["rg0.25"]["scores"][k]["seed_auc"] for k in keys]); S["ADC_SEED"] = rng([ex["adc1"]["scores"][k]["seed_auc"] for k in keys])
    allg = gs + ex["rg0.25"]["gains"] + ex["adc1"]["gains"]
    tb = sorted({(g["seed"], g["hold_tau_s"]) for g in allg if g["regime"] == "base"})
    tr = [g["hold_tau_s"] for g in ex["rg0.25"]["gains"] if g["regime"] == "base-rg0.25"]
    S["TAU_BASE"] = f"{min(t for _, t in tb):.1f}–{max(t for _, t in tb):.1f}"
    S["TAU_RG"] = f"{min(tr):.1f}–{max(tr):.1f}"
    S["GAIN_ALL"] = rng([g["cursor_correction_gain"] for g in allg])
    fs4, fs8, g8 = ex["fixed"]["scores"], ex["fixed8"]["scores"], ex["fixed8"]["gains"]
    ci = lambda sc: f"{sc['auc']:.2f}, 95 % interval {sc['auc_ci'][0]:.2f}–{sc['auc_ci'][1]:.2f}"
    S["FX_GAIN"] = rng([g["cursor_correction_gain"] for g in g8 if g["regime"] == "base-fixed"])
    S["BS_GAIN"] = rng([g["cursor_correction_gain"] for g in g8 if g["regime"] == "base"])
    S["FX_TAU"] = rng([g["hold_tau_s"] for g in g8 if g["regime"] == "base-fixed"], 1)
    S["BS_TAU"] = rng([g["hold_tau_s"] for g in g8 if g["regime"] == "base"], 1)
    S["FX4_DSA"] = ci(fs4["nominal|natural|DSA/all"])
    S["FX4_DSA_ACC"] = pct(fs4["nominal|natural|DSA/all"]["acc"])
    S["FX8_DSA"] = ci(fs8["nominal|natural|DSA/all"])
    S["FX8_DSA_ALT"] = f"{fs8['altered|natural|DSA/all']['auc']:.2f}"
    fkeys = ["nominal|natural|behavior/all", "nominal|force|pert_behavior/all", "nominal|force|ctrl_emg_iv/all", "nominal|natural|geometry/all",
             "nominal|natural|DSA/pre", "nominal|natural|DSA/reach", "nominal|force|ctrl_neural_iv/all"]
    S["FX8_OTHER"] = rng([fs8[k]["auc"] for k in fkeys])
    S["FX8_BEST"] = f"{max(v['auc'] for v in fs8.values()):.2f}"
    tn = D["timing_null"]
    S["NMEAS"] = str(tn["n_measures"])
    S["NULL_DRAW_FRAC"] = f"{100 * tn['draws_frac_ge_first4']:.0f} %"
    S["NULL_DRAW_Q"] = f"{tn['draws_q'][0]:.2f}–{tn['draws_q'][2]:.2f}"
    S["NULL4_MED"] = f"{tn['null4_q'][1]:.2f}"
    S["NULL4_FRAC"] = f"{100 * tn['null4_frac_ge_first4']:.0f} %"
    S["NULL4_Q95"] = f"{tn['null4_q'][2]:.2f}"
    S["NULL8_MED"] = f"{tn['null8_q'][1]:.2f}"
    S["NULL8_Q95"] = f"{tn['null8_q'][2]:.2f}"
    sz = json.loads((HERE.parent / "results" / "size_test.json").read_text())
    S["SIZE_GEO"] = f"{sz['nodelay|nominal|natural|geometry/reach']['auc']:.2f}"
    S["SIZE_BEH"] = f"{sz['nodelay|nominal|natural|behavior/all']['auc']:.2f}"
    S["SIZE_EMG"] = f"{sz['nodelay|nominal|force|ctrl_emg_iv/all']['auc']:.2f}"
    st = D["strong"]
    S["STRONG"] = (f"the time-resolved fit's error in the first 150 ms stayed at {st['tvadapt_ols']['fast']:.2f}, and the hold errors grew "
                   f"(to {st['tvadapt_ols']['pre']:.2f} and {st['tvadapt_ols']['post']:.2f}) because larger perturbations push the network out of its linear range.")
    fc = D["factorial"]
    rows = ""
    for rule in ("two-axis protocol", "DSA only", "EMG kernel only", "behavior only", "geometry only", "average of the two distances"):
        a, b = fc[f"nominal|{rule}"], fc[f"altered|{rule}"]
        cell = lambda x: f"{100 * x['both']:.0f} % ({100 * x['both_ci'][0]:.0f}–{100 * x['both_ci'][1]:.0f})"
        name = f"<b>{rule}</b>" if rule == "two-axis protocol" else rule
        rows += (f"<tr><td>{name}</td><td class='c num'>{cell(a)}</td><td class='c num'>{100 * a['feedback']:.0f} / {100 * a['timing']:.0f} %</td>"
                 f"<td class='c num'>{cell(b)}</td><td class='c num'>{100 * b['feedback']:.0f} / {100 * b['timing']:.0f} %</td></tr>")
    S["FACT_ROWS"] = rows
    rules = ("two-axis protocol", "DSA only", "EMG kernel only", "behavior only", "geometry only", "average of the two distances")
    S["FACT_FB"] = f"{100 * fc['nominal|two-axis protocol']['feedback']:.0f} %"
    S["FACT_FB_ALT"] = f"{100 * fc['altered|two-axis protocol']['feedback']:.0f} %"
    S["FACT_FB_BEH"] = f"{100 * fc['nominal|behavior only']['feedback']:.0f} %"
    S["FACT_FB_DSA"] = f"{100 * fc['nominal|DSA only']['feedback']:.0f} %"
    S["FACT_TIM"] = f"{100 * min(fc[f'{b}|{x}']['timing'] for b in ('nominal', 'altered') for x in rules):.0f}–{100 * max(fc[f'{b}|{x}']['timing'] for b in ('nominal', 'altered') for x in rules):.0f} %"
    S["FACT_BOTH"] = f"{100 * fc['nominal|two-axis protocol']['both']:.0f} % and {100 * fc['altered|two-axis protocol']['both']:.0f} %"
    rv = json.loads((HERE.parent / "results" / "review9_checks.json").read_text())
    sn = rv["exp5_search_null"]
    S["SN_NMEAS"] = str(sn["n_measures"]); S["SN_Q95"] = f"{sn['null_best_q'][1]:.2f}"; S["SN_Q99"] = f"{sn['null_best_q'][2]:.2f}"
    S["SN_ABOVE"] = str(sn["n_measures_above_null95"])
    fn = rv["factorial_new_animals"]
    k16 = lambda key: f"{round(16 * fn[key]['feedback'])} of 16"
    S["FN_EMG"] = k16("nominal|two-axis protocol"); S["FN_EMG_ALT"] = k16("altered|two-axis protocol"); S["FN_BEH"] = k16("nominal|behavior only")
    k15 = json.loads((HERE.parent / "results" / "exp15_summary.json").read_text())["kernel"]
    kr = lambda fam, st, f="best": rng([x for g in ("gru64", "gru256") for x in k15[f"{g}|{fam}|{st}"][f]])
    pm15 = json.loads((HERE.parent / "results" / "exp15_summary.json").read_text())["per_method_cursor_force_32"]
    names15 = {"InputDSA": "InputDSA, settings tuned by perturbation response", "FIR_IV": "IV impulse-response fit", "ARX_OLS": "least squares with delays (DMDc)",
               "FIR_OLS": "least-squares impulse-response fit", "PBSID": "PBSID", "data-only choice": "method chosen from the data alone"}
    S["PM15_ROWS"] = "".join(f"<tr><td>{names15[m]}</td><td class='c num'>{np.median(pm15[m]):.2f}</td><td class='c num'>{min(pm15[m]):.2f}–{max(pm15[m]):.0f}</td>"
                             f"<td class='c num'>{sum(x > 1 for x in pm15[m])} of {len(pm15[m])}</td></tr>" if max(pm15[m]) >= 10 else
                             f"<tr><td>{names15[m]}</td><td class='c num'>{np.median(pm15[m]):.2f}</td><td class='c num'>{min(pm15[m]):.2f}–{max(pm15[m]):.2f}</td>"
                             f"<td class='c num'>{sum(x > 1 for x in pm15[m])} of {len(pm15[m])}</td></tr>" for m in names15)
    S["PM15_IDSA"] = f"{min(pm15['InputDSA']):.2f}–{max(pm15['InputDSA']):.2f}"
    S["ID32_SUM"] = (f"With perturbations that can be delivered in vivo and 32 noisy units, no method gave a usable estimate of the controller: the closest, InputDSA tuned by the perturbation response, had relative error "
                     f"{min(pm15['InputDSA']):.2f}–{max(pm15['InputDSA']):.2f}, where 1 means predicting zero. The response to proprioceptive input was not recovered at all.")
    sel = [x for g in ("gru64", "gru256") for x in k15[f"{g}|cursor + force|realistic"]["selected"]]
    S["ID32_P"] = kr("sensory probes", "realistic"); S["ID32_PI"] = kr("sensory probes", "ideal")
    S["ID32_CF"] = kr("cursor + force", "realistic"); S["ID32_CFI"] = kr("cursor + force", "ideal")
    S["ID32_CU"] = kr("cursor jitter", "realistic"); S["ID32_F"] = kr("hand-force noise", "realistic"); S["ID32_PU"] = kr("force pulses", "realistic")
    S["ID32_VISI"] = kr("cursor + force", "ideal", "best_visual"); S["ID32_PROI"] = kr("cursor + force", "ideal", "best_proprio")
    S["ID32_VIS"] = kr("cursor + force", "realistic", "best_visual"); S["ID32_PRO"] = kr("cursor + force", "realistic", "best_proprio")
    S["ID32_SELBAD"] = f"{sum(x > 1 for x in sel)} of {len(sel)}"
    S["ID32_SELMAX"] = f"{max(sel):.0f}"
    tr15 = json.loads((HERE.parent / "results" / "exp15_summary.json").read_text())["transfer_cursor_force_32"]
    S["TR32"] = f"{100 * min(tr15['selected']):.0f}–{100 * max(tr15['selected']):.0f} %"
    S["TR32_FLOOR"] = f"{100 * min(tr15['floor']):.0f}–{100 * max(tr15['floor']):.0f} %"
    t15 = json.loads((HERE.parent / "results" / "exp15_summary.json").read_text())["tau"]
    ho, dis = t15["heldout"], t15["realistic"]
    S["T15_AUC"] = f"{ho['PBSID']['auc']:.2f}"; S["T15_P"] = f"{ho['PBSID']['p_one_sided']:.3f}"
    S["T15_TRUTH_AUC"] = f"{ho['truth']['auc']:.2f}"; S["T15_RHO"] = f"{ho['spearman_all']['PBSID']:.2f}"; S["T15_N"] = str(ho["n_all"])
    S["T15_DIS_AUC"] = f"{dis['PBSID']['auc_low_vs_high_penalty']:.2f}"; S["T15_DIS_RHO"] = f"{dis['PBSID']['spearman']:.2f}"
    S["T15_ARX"] = f"{ho['ARX_OLS']['auc']:.2f}"
    S["T15_IDSA"] = f"{dis['InputDSA']['auc_low_vs_high_penalty']:.2f}"; S["T15_IDSA_HO"] = f"{ho['InputDSA']['auc']:.2f}"
    allr = dis["rows"] + ho["rows"]
    S["T15_EST"] = f"{min(x['PBSID'] for x in allr):.2f}–{max(x['PBSID'] for x in allr):.1f}"
    S["T15_TRUE"] = f"{min(x['truth'] for x in allr):.2f}–{max(x['truth'] for x in allr):.1f}"
    r12 = json.loads((HERE.parent / "results" / "review12_checks.json").read_text())
    for tag, lib in (("R12", "exp14"), ("R12B", "exp16")):
        for body, short in (("nominal", "NOM"), ("altered", "ALT")):
            S[f"{tag}_EMG_{short}"] = f"{r12[f'{lib}|{body}|EMG kernel, IV (protocol)']['all']} of 32"
            hand = [r12[f"{lib}|{body}|hand response to force noise, {w}"]["all"] for w in ("hold", "whole trial")]
            S[f"{tag}_HAND_{short}"] = f"{min(hand)}–{max(hand)} of 32" if min(hand) != max(hand) else f"{hand[0]} of 32"
    e16 = json.loads((HERE.parent / "results" / "exp16_protocol.json").read_text())
    k16 = lambda body, rule, f: f"{e16[f'{body}|{rule}'][f]} of 32"
    PR = "protocol (EMG kernel + timescale)"
    rows = ""
    for rule in (PR, "EMG kernel only", "DSA only", "behavior only"):
        a, b = e16[f"nominal|{rule}"], e16[f"altered|{rule}"]
        cell = lambda x: f"{x['both']} of 32 ({100 * x['both_ci'][0]:.0f}–{100 * x['both_ci'][1]:.0f} %)"
        name = "<b>two-axis protocol</b>" if rule == PR else rule
        rows += (f"<tr><td>{name}</td><td class='c num'>{cell(a)}</td><td class='c num'>{a['feedback']} / {a['penalty']}</td>"
                 f"<td class='c num'>{cell(b)}</td><td class='c num'>{b['feedback']} / {b['penalty']}</td></tr>")
    S["P16_ROWS"] = rows
    for body, short in (("nominal", "NOM"), ("altered", "ALT")):
        for other, tag in (("natural behavior", "BEH"), ("hand response to force noise, hold", "HAND")):
            m = r12[f"mcnemar|exp14+exp16|{body}|{other}"]
            S[f"MC_K_{short}"] = f"{m['kernel']}"; S[f"MC_{tag}_{short}"] = f"{m['other']}"
            S[f"MC_{tag}_P_{short}"] = f"{m['p']:.2f}" if m["p"] >= 0.01 else f"{m['p']:.3f}"
    hv = json.loads((HERE.parent / "results" / "handvar_check.json").read_text())
    e24 = json.loads((HERE.parent / "results" / "exp24_lowfb.json").read_text())
    c23 = json.loads((HERE.parent / "results" / "exp23_dsa" / "compare_feedback.json").read_text())
    rk = lambda m: [r12[f"mcnemar|exp14+exp16|{b}|{m}"] for b in ("nominal", "altered")]
    ls = [sum(r12[f"{lb}|{b}|EMG kernel, least squares"]["all"] for lb in ("exp14", "exp16")) for b in ("nominal", "altered")]
    HO = {"force": {"EMG kernel (IV)": [rk("natural behavior")[0]["kernel"], rk("natural behavior")[1]["kernel"], 64],
                    "EMG kernel (least squares)*": [ls[0], ls[1], 64],
                    "hand response": [rk("hand response to force noise, hold")[0]["other"], rk("hand response to force noise, hold")[1]["other"], 64],
                    "hold variability": [hv["force-trained|nominal"]["hits"], hv["force-trained|altered"]["hits"], 64],
                    "natural behavior": [rk("natural behavior")[0]["other"], rk("natural behavior")[1]["other"], 64],
                    "DSA": [c23["default (10, 16)|nominal"]["all"], c23["default (10, 16)|altered"]["all"], 64]},
          "noise": {(m + "*" if "least" in m else m): [e24[f"nominal|{m}"]["all"], e24[f"altered|{m}"]["all"], 24] for m in ("EMG kernel (IV)", "EMG kernel (least squares)", "hand response", "natural behavior", "DSA", "neural geometry")}}
    HO["noise"]["hold variability"] = [hv["sensory-noise|nominal"]["hits"], hv["sensory-noise|altered"]["hits"], 24]
    e25 = json.loads((HERE.parent / "results" / "exp25_observer.json").read_text())
    m25 = {"EMG kernel (IV)": "command kernel (IV)", "EMG kernel (least squares)*": "command kernel (least squares, not pre-registered)",
           "hand response": "hand response", "hold variability": "hold variability", "natural behavior": "natural behavior", "DSA": "DSA", "neural geometry": "neural geometry"}
    HO["obs"] = {k: [e25[f"nominal|{v}"]["hits"], e25[f"altered|{v}"]["hits"], 24] for k, v in m25.items()}
    sl = json.loads((HERE.parent / "results" / "seed_leak_check.json").read_text())
    HO["force"]["neural geometry"] = [sl["nominal|neural geometry"]["own excluded"], sl["altered|neural geometry"]["own excluded"], 64]
    e35 = [json.loads((HERE.parent / "results" / f"exp35_observer_neural_{k}.json").read_text()) for k in ("s0", "s1")]
    npc = json.loads((HERE.parent / "results" / "neural_pert_check.json").read_text())
    HO["force"]["neural response"] = [npc["force-trained (64)|nominal|neural response to force noise"]["hits"], npc["force-trained (64)|altered|neural response to force noise"]["hits"], 64]
    HO["noise"]["neural response"] = [npc["noisy senses (24)|nominal|neural response to force noise"]["hits"], npc["noisy senses (24)|altered|neural response to force noise"]["hits"], 24]
    HO["obs"]["neural response"] = [e35[0]["nominal|neural response"]["hits"], e35[0]["altered|neural response"]["hits"], 24]
    nr = [e[f"{b}|neural response"]["hits"] for e in e35 for b in ("nominal", "altered")]
    S["E35_NRESP"] = f"{min(nr)}" if min(nr) == max(nr) else f"{min(nr)}–{max(nr)}"
    nl = [e[f"{b}|neural kernel (least squares)"]["hits"] for e in e35 for b in ("nominal", "altered")]
    S["E35_NLS"] = f"{min(nl)}–{max(nl)}"
    ph = [e["paired|altered|hand response vs neural response"]["p"] for e in e35]
    S["E35_P_HAND"] = f"{max(ph):.4f}"
    pb = [e["paired|nominal|neural response vs natural behavior"] for e in e35]
    S["E35_NB"] = " and ".join(f"{x['x_only']} to {x['y_only']}" for x in pb)
    S["E35_P_BEH"] = f"{max(x['p'] for x in pb):.4f}"
    S["HELDOUT_JSON"] = json.dumps(HO)
    gck = json.loads((HERE.parent / "results" / "emg_gain_check.json").read_text())
    for body, short in (("nominal", "NOM"), ("altered", "ALT")):
        S[f"G_{short}"] = f"{gck[f'{body}|gain']['hits_per_64']:.0f}"
        S[f"G_EXACT_{short}"] = f"{gck[f'{body}|exact']['hits_per_64']:.0f}"
        S[f"G_NORM_{short}"] = f"{gck[f'{body}|gain_normalized']['hits_per_64']:.0f}"
    e19 = json.loads((HERE.parent / "results" / "exp19_bodies.json").read_text())
    B19 = ("inertia0.75", "inertia2", "damp0.1", "damp0.3")
    k19 = [e19[f"{b}|EMG kernel (IV)"]["all"] for b in B19]
    S["B19_K"] = f"{min(k19)}–{max(k19)}"
    h19 = [e19[f"{b}|hand response"]["all"] for b in ("inertia0.75", "damp0.1", "damp0.3")]
    S["B19_HAND_EASY"] = f"{min(h19)}–{max(h19)} of 64"
    S["B19_HAND_I2"] = f"{e19['inertia2|hand response']['all']} of 64"
    pv = e19["inertia2|mcnemar|hand response"]["p"]; S["B19_P_I2"] = f"{pv:.4f}" if pv < 0.001 else f"{pv:.3f}"
    e20 = json.loads((HERE.parent / "results" / "exp20_motor.json").read_text())
    def g20(k): return e20[k]["all"]
    nets20 = [(64, f"{fb}{t}", sd) for fb in ("base", "highfb") for t in ("", "-fixed", "-ac0.001", "-ac0.1") for sd in range(8)]
    m5 = [json.loads((HERE.parent / "results" / "exp5_discrimination" / "sig" / f"gru64_{r}_s{sd}_meta.json").read_text()) for _, r, sd in nets20]
    hd5 = {c: float(np.median([m[f"nominal|{c}|0"]["hand_dev_rms_mm"] for m in m5])) for c in ("natural", "force", "stim")}
    S["M20_FORCE"] = f"{e20['force|nominal|EMG kernel (IV)']['all']}"
    rows = ""
    for name, label in (("none", "none (natural behavior only)"), ("force", "hand-force noise, 3 N (logged; IV kernel)"),
                        ("stim", "stimulation of 10 % of units (logged; IV kernel)"), ("add0.01", "motor noise, fixed SD 0.01"),
                        ("add0.03", "motor noise, fixed SD 0.03"), ("add0.1", "motor noise, fixed SD 0.1"),
                        ("mult0.3", "motor noise, SD 0.3 × command"), ("mult1", "motor noise, SD 1 × command")):
        km = "EMG kernel (IV)" if name in ("force", "stim") else "EMG kernel (least squares)"
        hd = {"none": f"{hd5['natural']:.1f}", "force": f"{hd5['force']:.1f}", "stim": f"{hd5['stim']:.1f}"}.get(name) or f"{e20[f'{name}|hand_dev_mm']:.1f}"
        nat = (lambda m: f"{g20(f'{name}|nominal|{m}')}" if f"{name}|nominal|{m}" in e20 else "–")
        rows += (f"<tr><td>{label}</td><td class='c num'>{hd}</td><td class='c num'>{g20(f'{name}|nominal|{km}')}</td>"
                 f"<td class='c num'>{g20(f'{name}|altered|{km}')}</td><td class='c num'>{nat('natural behavior')}</td><td class='c num'>{nat('DSA')}</td></tr>")
    S["M20_ROWS"] = rows
    S["M20_NONE"] = f"{g20('none|nominal|EMG kernel (least squares)')} of 64"
    S["M20_A03"] = f"{g20('add0.03|nominal|EMG kernel (least squares)')} of 64"
    S["M20_A03_P"] = f"{e20['mcnemar|add0.03|nominal|vs force']['p']:.2f}"
    S["M20_A1"] = f"{g20('add0.1|nominal|EMG kernel (least squares)')} of 64"; S["M20_A1_ALT"] = f"{g20('add0.1|altered|EMG kernel (least squares)')}"
    S["M20_STIM"] = f"{g20('stim|nominal|EMG kernel (IV)')} of 64"; S["M20_STIM_ALT"] = f"{g20('stim|altered|EMG kernel (IV)')}"
    e21 = json.loads((HERE.parent / "results" / "exp21_freely.json").read_text())
    K21 = "EMG kernel (least squares)"
    S["F21_SLOW"] = f"{e21[f'slow0.1|nominal|{K21}']['all']}"
    m21 = [e21[f"{s}|nominal|{K21}"]["all"] for s in ("add0.1_meas", "mult0.3_meas", "slow0.1_meas")]
    S["F21_MEAS"] = f"{min(m21)}–{max(m21)} of 64"
    S["F21_ADD_ALT"] = f"{e21[f'add0.1_meas|altered|{K21}']['all']} of 64"
    pv = e21["mcnemar|add0.1_meas|altered|vs add0.1"]["p"]; S["F21_ADD_ALT_P"] = f"{pv:.4f}" if pv < 0.001 else f"{pv:.3f}"
    S["M20_FORCE_ALT"] = f"{e20['force|altered|EMG kernel (IV)']['all']}"
    b21 = [e21[f"{s}|{b}|natural behavior"]["all"] for s in ("add0.1_meas", "mult0.3_meas", "slow0.1", "slow0.1_meas", "none_meas") for b in ("nominal", "altered")]
    S["F21_BEH"] = f"{min(b21)}–{max(b21)} of 64"
    e17 = json.loads((HERE.parent / "results" / "exp17_amplitude.json").read_text())
    AMP = ("force0.3", "force1", "base3N", "force9")
    rng32 = lambda v, unit=" of 32": (f"{min(v)}–{max(v)}" if min(v) != max(v) else f"{v[0]}") + unit
    S["A17_HD"] = f"{min(e17[f'{s}|hand_dev_mm'] for s in AMP):.1f}–{max(e17[f'{s}|hand_dev_mm'] for s in AMP):.1f}"
    S["A17_IV"] = rng32([e17[f"{s}|nominal|EMG kernel (IV)"] for s in AMP])
    S["A17_IV_ALT"] = rng32([e17[f"{s}|altered|EMG kernel (IV)"] for s in AMP])
    S["A17_LS03"] = f"{e17['force0.3|nominal|EMG kernel (least squares)']} of 32"
    S["A17_LS03_ALT"] = f"{e17['force0.3|altered|EMG kernel (least squares)']}"
    S["A17_EPS_HD"] = f"{e17['eps4x|hand_dev_mm']:.1f}"
    for k, m in (("IV", "EMG kernel (IV)"), ("DSA", "DSA"), ("BEH", "natural behavior")):
        S[f"A17_EPS_{k}"] = f"{e17[f'eps4x|nominal|{m}']} of 32"
    e18 = json.loads((HERE.parent / "results" / "exp18_spinal.json").read_text())
    for lib, tag in (("none", "NONE"), ("reflex", "G0"), ("reflex_half", "HALF"), ("reflex_double", "DBL")):
        S[f"S18_{tag}"] = f"{e18[f'library {lib}|nominal|EMG kernel (IV)']} of 32"
        S[f"S18_{tag}_ALT"] = f"{e18[f'library {lib}|altered|EMG kernel (IV)']}"
    S["S18_DBL_LS"] = f"{e18['library reflex_double|nominal|EMG kernel (least squares)']}"
    S["S18_DBL_HAND"] = f"{e18['library reflex_double|nominal|hand response']}"
    S["P16_FB"] = k16("nominal", PR, "feedback"); S["P16_FB_ALT"] = k16("altered", PR, "feedback")
    S["P16_PEN"] = k16("nominal", PR, "penalty"); S["P16_PEN_P"] = f"{e16[f'nominal|{PR}']['penalty_p']:.3f}"
    S["P16_BOTH"] = k16("nominal", PR, "both"); S["P16_BOTH_BEH"] = str(e16["nominal|behavior only"]["both"])
    S["P16_PEN_DSA"] = str(e16["nominal|DSA only"]["penalty"]); S["P16_PEN_BEH"] = str(e16["nominal|behavior only"]["penalty"])
    tc = e16["tau_by_cell"]

    def pen_hits(which):
        # The fixed penalty rule applied to estimated or true timescales: nearest class median of log-timescale, own network excluded.
        hits = {}
        for c in tc:
            n = 0
            for i in range(len(tc[c][which])):
                x = np.log(tc[c][which][i])
                med = {p: np.median([np.log(tc[cc][which][j]) for cc in tc for j in range(len(tc[cc][which]))
                                     if cc.endswith("|" + p) and not (cc == c and j == i)]) for p in ("0.001", "0.1")}
                n += min(med, key=lambda p: abs(x - med[p])) == c.split("|")[1]
            hits[c] = n
        return hits
    he, ht = pen_hits("est"), pen_hits("true")
    S["P16_PEN_TRUE"] = f"{sum(ht.values())} of 32"
    S["P16_PEN_CELL"] = f"{he['highfb|0.001']} of 8"
    S["P16_CELL_EST"] = f"{np.median(tc['highfb|0.001']['est']):.2f}"; S["P16_CELL_TRUE"] = f"{np.median(tc['highfb|0.001']['true']):.2f}"
    it = e16["intermediate"]
    S["P16_INT_AUC"] = f"{it['auc']:.2f}"; S["P16_INT_P"] = f"{it['p']:.2f}"; S["P16_INT_TRUTH"] = f"{it['truth_auc']:.2f}"
    oof = json.loads((HERE.parent / "results" / "out_of_family.json").read_text())
    kn = lambda k: f"{oof[k]['k']} of {oof[k]['n']}"
    P = "sensory-to-EMG kernel (protocol)"
    S["OOF_SIZE"] = kn(f"GRU-256 animal, GRU-64 library|nominal|{P}"); S["OOF_SIZE_R"] = kn(f"GRU-64 animal, GRU-256 library|nominal|{P}")
    S["OOF_SIZE_ALT"] = kn(f"GRU-256 animal, GRU-64 library|altered|{P}"); S["OOF_SIZE_R_ALT"] = kn(f"GRU-64 animal, GRU-256 library|altered|{P}")
    S["OOF_SIZE_DSA"] = kn("GRU-256 animal, GRU-64 library|nominal|DSA"); S["OOF_SIZE_GEO"] = kn("GRU-256 animal, GRU-64 library|nominal|neural geometry")
    S["OOF_SIZE_BEH"] = kn("GRU-256 animal, GRU-64 library|nominal|behavior")
    S["OOF_DEL"] = kn(f"delayed animal, undelayed library|nominal|{P}"); S["OOF_DEL_ALT"] = kn(f"delayed animal, undelayed library|altered|{P}")
    S["OOF_SPAN"] = kn(f"library spanning delay|nominal|{P}"); S["OOF_SPAN_ALT"] = kn(f"library spanning delay|altered|{P}")
    f8 = D["fig8"]
    S["ON_GEO"] = f"{f8['natural|geometry/reach']['auc']:.2f}"
    S["ON_GEO_ACC"] = pct(f8["natural|geometry/reach"]["acc"])
    S["ON_DSA"] = f"{f8['natural|DSA/all']['auc']:.2f}"
    S["ON_KER"] = rng([f8[k]["auc"] for k in ("force|ctrl_neural_iv/all", "force|ctrl_neural_iv/reach", "force|pert_neural/all", "force|pert_neural/reach") if k in f8])
    S.update(clean_set())
    S.update(matched_noise())
    S.update(noise_dose())
    n12 = json.loads((HERE.parent / "results" / "exp33_new12.json").read_text())
    for tag, k in (("KIN", "kinematic + EMG perturbation response"), ("IV", "feedback kernel (IV)"), ("LS", "feedback kernel (least squares)"),
                   ("NRESP", "neural perturbation response"), ("BEH", "trial-averaged kinematics and EMG"), ("GEO", "representational geometry"), ("DSA", "DSA")):
        S[f"N12_{tag}"] = str(n12[f"same|{k}"]["hits"]); S[f"N12_{tag}_15"] = str(n12[f"inertia x1.5|{k}"]["hits"])
    return S


def noise_dose():
    """Exp 34b plus Exp 33/34: the same 32 networks in several separate recordings and measurement-noise settings."""
    d = json.loads((HERE.parent / "results" / "exp34b_noise_dose.json").read_text())
    bs = json.loads((HERE.parent / "results" / "exp28_behavior_scalar.json").read_text())
    sets = sorted({k.split("|")[0] for k in d})
    tracking = [x for x in sets if x.startswith("angle")] + ["full noise (Exp 34)"]
    v = lambda st, b, m: d[f"{st}|{b}|{m}"]
    span = lambda xs: f"{min(xs)}–{max(xs)}" if min(xs) != max(xs) else f"{min(xs)}"
    S = {"E34B_NSET": str(len(sets)),
         "E34B_KIN": span([v(x, "same", "kinematic + EMG perturbation response") for x in sets]),
         "E34B_NRESP": span([v(x, "same", "neural perturbation response") for x in sets]),
         "E34B_NLS_CLEAN": f"{v('exact (Exp 33)', 'same', 'neural kernel (least squares)')} and {v('none', 'same', 'neural kernel (least squares)')}",
         "E34B_NLS_TRACK": span([v(x, "same", "neural kernel (least squares)") for x in tracking]),
         "E34B_ELS15_NONE": str(v("none", "inertia x1.5", "EMG kernel (least squares)")),
         "E34B_ELS15_TRACK": span([v(x, "inertia x1.5", "EMG kernel (least squares)") for x in tracking]),
         "E34B_EIV": span([v(x, "same", "EMG kernel (IV)") for x in sets]),
         "E34B_EIV15": span([v(x, "inertia x1.5", "EMG kernel (IV)") for x in sets])}
    g = lambda m: "–".join(sorted({str(bs[f"{b}|{m}"]["hits"]) for b in ("nominal", "altered")}))
    S["BS_EFFORT"] = g("effort (mean squared command)"); S["BS_MEAN"] = g("mean command")
    S["BS_SPEED"] = g("peak hand speed"); S["BS_MPR"] = g("muscle-command participation ratio")
    return S


def matched_noise():
    """Exp 34: the clean set re-recorded with realistic EMG and kinematic measurement noise."""
    m = json.loads((HERE.parent / "results" / "exp34_measured.json").read_text())
    h = lambda b, k: m[f"{b}|{k}"]["hits"]
    pp = lambda b, x, y: m[f"paired|{b}|{x} vs {y}"]
    from decimal import Decimal, ROUND_HALF_UP
    fp = lambda v: f"{v:.3f}" if v < 0.01 else str(Decimal(repr(v)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    S = {}
    S["E34_ELS_CKA"] = str(m["same|feedback kernel (least squares), CKA"]["hits"])
    rows = [("Kinematic + EMG response to force noise", "kinematic + EMG perturbation response"), ("Least-squares EMG kernel", "feedback kernel (least squares)"),
            ("IV-fitted EMG kernel", "feedback kernel (IV)"), ("Natural behavior", "trial-averaged kinematics and EMG"),
            ("Least-squares neural kernel", "neural kernel (least squares)"), ("Neural response to force noise", "neural perturbation response"),
            ("InputDSA, force-noise recording", "InputDSA, with pushes"), ("InputDSA, unperturbed recording", "InputDSA, natural"),
            ("DSA (autonomous)", "DSA"), ("Representational geometry (CKA)", "representational geometry"), ("IV-fitted neural kernel", "neural kernel (IV)")]
    ko = json.loads((HERE.parent / "results" / "kinematics_only.json").read_text())
    hand = (f"<tr><td>Hand response only, no EMG (post hoc)</td><td class='c num'>{ko['realistic noise (second recording)|same|hand-only response']}</td>"
            f"<td class='c num'>{ko['realistic noise (second recording)|inertia x1.5|hand-only response']}</td></tr>")
    S["E34_ROWS"] = hand + "".join(f"<tr><td>{lab}</td><td class='c num'>{h('same', k)}</td><td class='c num'>{h('inertia x1.5', k)}</td></tr>" for lab, k in rows)
    for tag, k in (("KIN", "kinematic + EMG perturbation response"), ("ELS", "feedback kernel (least squares)"), ("EIV", "feedback kernel (IV)"),
                   ("BEH", "trial-averaged kinematics and EMG"), ("NLS", "neural kernel (least squares)"), ("NRESP", "neural perturbation response"),
                   ("NIV", "neural kernel (IV)"), ("GEO", "representational geometry"), ("DSA", "DSA"), ("IDN", "InputDSA, natural"), ("IDF", "InputDSA, with pushes")):
        S[f"E34_{tag}"] = str(h("same", k)); S[f"E34_{tag}_15"] = str(h("inertia x1.5", k))
    S["E34_ELS_CKA_15"] = str(h("inertia x1.5", "feedback kernel (least squares), CKA"))
    S["E34_P_KIN_NRESP"] = fp(pp("same", "kinematic + EMG perturbation response", "neural perturbation response")["p"])
    S["E34_P_LS"] = fp(pp("same", "feedback kernel (least squares), CKA", "neural kernel (least squares)")["p"])
    S["E34_P_LS_15"] = fp(pp("inertia x1.5", "feedback kernel (least squares), CKA", "neural kernel (least squares)")["p"])
    S["E34_P_IV"] = fp(pp("same", "feedback kernel (IV)", "neural kernel (IV)")["p"])
    S["E34_P_GEO"] = fp(pp("same", "trial-averaged kinematics and EMG", "representational geometry")["p"])
    S["E34_P_DSA"] = fp(pp("same", "trial-averaged kinematics and EMG", "DSA")["p"])
    S["E34_P_IDN"] = fp(pp("same", "trial-averaged kinematics and EMG", "InputDSA, natural")["p"])
    S["E34_P_PRED"] = f"{m['prediction']['p_neural_better_one_sided']:.2f}"
    return S


def clean_set():
    """Exp 33: 32 uniformly trained GRU-64 networks (16 baseline, 16 trained with force pulses)."""
    c = json.loads((HERE.parent / "results" / "exp33_clean_library.json").read_text())
    ag = json.loads((HERE.parent / "results" / "exp33_agreement.json").read_text())
    pr = json.loads((HERE.parent / "results" / "exp33_paired.json").read_text())  # adds the neural kernel (review)
    from scipy.stats import beta
    for k, v in pr.items():
        if not k.startswith("paired") and k not in c:
            n, x = v["n"], v["hits"]
            lo = beta.ppf(0.025, x, n - x + 1) if x else 0.0; hi = beta.ppf(0.975, x + 1, n - x) if x < n else 1.0
            c[k] = {"hits": x, "n": n, "pct": 100 * x / n, "ci": [100 * lo, 100 * hi], "p_perm": None}
    S = {}
    pp_ = lambda b, x, y: pr[f"paired|{b}|{x} vs {y}"]["p_exact"]
    fp = lambda v: f"{v:.3f}" if v >= 0.001 else "&lt; 0.001"
    S["P33_IV_NEUR"] = fp(pp_("same", "feedback kernel (IV)", "neural kernel (IV)"))
    S["P33_IV_NEUR_15"] = fp(pp_("inertia x1.5", "feedback kernel (IV)", "neural kernel (IV)"))
    S["P33_IV_NEUR_2"] = fp(pp_("inertia x2", "feedback kernel (IV)", "neural kernel (IV)"))
    S["P33_LS_NEUR"] = fp(pp_("same", "feedback kernel (least squares)", "neural kernel (least squares)"))
    S["P33_KIN_NEUR"] = fp(pp_("same", "kinematic + EMG perturbation response", "neural perturbation response"))
    ck = json.loads((HERE.parent / "results" / "exp33_cka_kernels.json").read_text())
    bl = ("same", "inertia x1.5", "inertia x2")
    S["CKA_EMG_IV"] = ", ".join(str(ck[f"{b}|EMG kernel (IV), CKA"]) for b in bl)
    S["CKA_NEU_IV"] = ", ".join(str(ck[f"{b}|neural kernel (IV), CKA"]) for b in bl)
    S["CKA_P_IV"] = ", ".join(f"{ck[f'{b}|paired|EMG kernel (IV), CKA vs neural kernel (IV), CKA']['p']:.2f}" for b in bl)
    S["CKA_EMG_LS"] = ", ".join(str(ck[f"{b}|EMG kernel (LS), CKA"]) for b in bl)
    S["CKA_NEU_LS"] = ", ".join(str(ck[f"{b}|neural kernel (LS), CKA"]) for b in bl)
    S["CKA_P_LS"] = ", ".join((lambda v: f"{v:.3f}" if v < 0.01 else f"{v:.2f}")(ck[f'{b}|paired|EMG kernel (LS), CKA vs neural kernel (LS), CKA']['p']) for b in bl)
    S["P33_KIN_BEH"] = fp(pp_("same", "kinematic + EMG perturbation response", "trial-averaged kinematics and EMG"))
    S["P33_IV_BEH"] = fp(pp_("same", "feedback kernel (IV)", "trial-averaged kinematics and EMG"))
    S["P33_LS_BEH"] = fp(pp_("same", "feedback kernel (least squares)", "trial-averaged kinematics and EMG"))
    S["P33_KIN_BEH_15"] = fp(pp_("inertia x1.5", "kinematic + EMG perturbation response", "trial-averaged kinematics and EMG"))
    S["P33_IV_BEH_15"] = fp(pp_("inertia x1.5", "feedback kernel (IV)", "trial-averaged kinematics and EMG"))
    S["P33_LS_BEH_15"] = fp(pp_("inertia x1.5", "feedback kernel (least squares)", "trial-averaged kinematics and EMG"))
    S["P33_IV_KIN_2"] = fp(pp_("inertia x2", "feedback kernel (IV)", "kinematic + EMG perturbation response"))
    S["P33_BEH_GEO"] = f"{pp_('same', 'trial-averaged kinematics and EMG', 'representational geometry'):.2f}"
    S["P33_BEH_DSA"] = f"{pp_('same', 'trial-averaged kinematics and EMG', 'DSA'):.2f}"
    S["P33_BEH_IDSA"] = f"{pp_('same', 'trial-averaged kinematics and EMG', 'InputDSA, natural'):.2f}"
    h = lambda b, m: c[f"{b}|{m}"]["hits"]
    pc = lambda b, m: f"{100 * h(b, m) / 32:.0f} %"
    for tag, m in (("KIN", "kinematic + EMG perturbation response"), ("IV", "feedback kernel (IV)"), ("LS", "feedback kernel (least squares)"),
                   ("NEUR", "neural perturbation response"), ("BEH", "trial-averaged kinematics and EMG"), ("GEO", "representational geometry"),
                   ("DSA", "DSA"), ("IDSA_NAT", "InputDSA, natural"), ("IDSA_F", "InputDSA, with pushes")):
        S[f"C33_{tag}"] = pc("same", m)
        S[f"C33_{tag}_N"] = str(h("same", m))
    rows = [("Kinematic + EMG perturbation response", "kinematic + EMG perturbation response", "perturbed"),
            ("IV-fitted EMG kernel", "feedback kernel (IV)", "perturbed"),
            ("Least-squares EMG kernel", "feedback kernel (least squares)", "perturbed"),
            ("Neural perturbation response (32 units)", "neural perturbation response", "perturbed"),
            ("IV-fitted neural kernel (32 units)†", "neural kernel (IV)", "perturbed"),
            ("Least-squares neural kernel (32 units)†", "neural kernel (least squares)", "perturbed"),
            ("InputDSA, force-noise recordings*", "InputDSA, with pushes", "perturbed"),
            ("InputDSA input response, force-noise recordings*", "InputDSA input response, with pushes", "perturbed"),
            ("Natural behavior", "trial-averaged kinematics and EMG", "natural"),
            ("Postural variability (hold)", "postural variability", "natural"),
            ("DSA (autonomous)", "DSA", "natural"),
            ("InputDSA, natural recordings*", "InputDSA, natural", "natural"),
            ("Representational geometry (CKA)", "representational geometry", "natural")]
    out = ""
    for lab, m, rec in rows:
        r = c[f"same|{m}"]; p = r["p_perm"]
        out += (f"<tr><td>{lab}</td><td>{rec}</td><td class='c num'>{r['hits']} ({r['pct']:.0f} %)</td>"
                f"<td class='c num'>{r['ci'][0]:.0f}–{r['ci'][1]:.0f} %</td><td class='c num'>{'—' if p is None else ('&lt; 0.001' if p < 0.001 else f'{p:.3f}')}</td></tr>")
    ko = json.loads((HERE.parent / "results" / "kinematics_only.json").read_text())
    for lab, key in (("Hand response only, no EMG (post hoc)", "hand-only response"), ("Muscle response only (post hoc)", "muscle-only response")):
        x = ko[f"exact EMG (first recording)|same|{key}"]; lo = beta.ppf(0.025, x, 32 - x + 1); hi = beta.ppf(0.975, x + 1, 32 - x) if x < 32 else 1.0
        out = (f"<tr><td>{lab}</td><td>perturbed</td><td class='c num'>{x} ({100 * x / 32:.0f} %)</td>"
               f"<td class='c num'>{100 * lo:.0f}–{100 * hi:.0f} %</td><td class='c num'>—</td></tr>") + out if key == "muscle-only response" else out
        if key == "hand-only response":
            hand_row = (f"<tr><td>{lab}</td><td>perturbed</td><td class='c num'>{x} ({100 * x / 32:.0f} %)</td>"
                        f"<td class='c num'>{100 * lo:.0f}–{100 * hi:.0f} %</td><td class='c num'>—</td></tr>")
    out = hand_row + out
    for rec, tag in (("exact EMG (first recording)", "EX"), ("realistic noise (second recording)", "RN")):
        S[f"KO_HAND_{tag}"] = str(ko[f"{rec}|same|hand-only response"]); S[f"KO_HAND_{tag}_15"] = str(ko[f"{rec}|inertia x1.5|hand-only response"])
        S[f"KO_MUS_{tag}"] = str(ko[f"{rec}|same|muscle-only response"]); S[f"KO_NEU_{tag}"] = str(ko[f"{rec}|same|neural response"])
        pr = ko[f"{rec}|same|paired hand-only vs neural"]
        S[f"KO_P_{tag}"] = f"{pr['p']:.3f}" if pr["p"] < 0.05 else f"{pr['p']:.2f}"; S[f"KO_D_{tag}"] = f"{pr['hand_only']} against {pr['neural_only']}"
    S["C33_ROWS"] = out
    out = ""
    for b, lab in (("same", "same arm"), ("inertia x0.75", "inertia × 0.75"), ("inertia x1.5", "inertia × 1.5"), ("inertia x2", "inertia × 2")):
        a = ag[b]; n = a["agree"] + a["disagree"]
        out += (f"<tr><td>{lab}</td><td class='c num'>{h(b, 'feedback kernel (IV)')}</td><td class='c num'>{h(b, 'feedback kernel (least squares)')}</td>"
                f"<td class='c num'>{h(b, 'kinematic + EMG perturbation response')}</td><td class='c num'>{h(b, 'trial-averaged kinematics and EMG')}</td>"
                f"<td class='c num'>{h(b, 'neural perturbation response')}</td><td class='c num'>{c[f'{b}|neural kernel (IV)']['hits'] if f'{b}|neural kernel (IV)' in c else '—'}</td></tr>")
    S["C33_BODY_ROWS"] = out
    S["C33_AGREE"] = f"{ag['pooled']['agree_right']} of {ag['pooled']['agree']} animal–arm cases (32 networks × 4 arms; the cases are not independent, and this rule was found after the fact)"
    dis = {b: 100 * ag[b]["disagree"] / 32 for b in ("same", "inertia x0.75", "inertia x1.5", "inertia x2")}
    S["C33_DIS_EASY"] = f"{dis['same']:.0f} % and {dis['inertia x0.75']:.0f} %"; S["C33_DIS_HEAVY"] = f"{dis['inertia x1.5']:.0f} % and {dis['inertia x2']:.0f} %"
    S["C33_IV_RANGE"] = rng([100 * h(b, "feedback kernel (IV)") / 32 for b in ("same", "inertia x0.75", "inertia x1.5", "inertia x2")], 0) + " %"
    S["C33_KIN_15N"] = str(h("inertia x1.5", "kinematic + EMG perturbation response")); S["C33_IV_RANGE_N"] = rng([h(b, "feedback kernel (IV)") for b in ("same", "inertia x0.75", "inertia x1.5", "inertia x2")], 0)
    S["C33_KIN_15"] = pc("inertia x1.5", "kinematic + EMG perturbation response"); S["C33_KIN_2"] = pc("inertia x2", "kinematic + EMG perturbation response")
    pp = [c[f"same|{m}"]["p_perm"] for m in ("representational geometry", "DSA", "InputDSA, natural")]
    S["C33_NEURAL_P"] = rng(pp, 2)
    S["C33_IDSA_F_P"] = f"{c['same|InputDSA, with pushes']['p_perm']:.3f}"
    S["C33_IV_2"] = f"{h('inertia x2', 'feedback kernel (IV)')} of 32"
    S["C33_KIN_2N"] = f"{h('inertia x2', 'kinematic + EMG perturbation response')}"
    out = ""
    for lab, m in (("Least-squares EMG kernel", "feedback kernel (least squares)"), ("Kinematic + EMG perturbation response", "kinematic + EMG perturbation response"),
                   ("Neural perturbation response", "neural perturbation response"), ("IV-fitted EMG kernel", "feedback kernel (IV)"),
                   ("Natural behavior", "trial-averaged kinematics and EMG"), ("Representational geometry (CKA)", "representational geometry"),
                   ("DSA (autonomous)", "DSA"), ("InputDSA, force-noise recordings*", "InputDSA, with pushes"), ("InputDSA, natural recordings*", "InputDSA, natural")):
        r = c[f"outlib|{m}"]
        out += (f"<tr><td>{lab}</td><td class='c num'>{r['50 ms delay']['flagged']} of 6</td><td class='c num'>{r['noisy senses']['flagged']} of 12</td>"
                f"<td class='c num'>{r['false alarms']} of 32</td></tr>")
    S["C33_NM_ROWS"] = out
    return S


def main():
    html = (HERE / "paper_template.html").read_text()
    for k, v in fill().items():
        html = html.replace(f"__{k}__", v)
    html = html.replace("__DATA__", json.dumps(D, separators=(",", ":")).replace("</", "<\\/"))
    left = [w for w in html.split("__")[1::2] if w.isupper() and len(w) < 30]
    assert not left, f"unfilled placeholders: {left}"
    (HERE / "paper.html").write_text(html)
    print(f"paper.html: {len(html) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
