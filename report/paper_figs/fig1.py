"""Figure 1: RL and supervised learning arrive at two distinct, dynamically stable families of controllers, and this does
not need the arm's nonlinear joints. Plots only, from saved files; writes report/paper_figs/fig1.{png,pdf} and
report/paper_figs/fig1_numbers.json.

Model sets, task 2 (random reaches), project starting weights, 16 networks each (seeds 0-15):
  arm:        RL = `codol`, supervised = `codol-sl`
  point mass: RL = `codolpm`, supervised = `codolpm-sl` (the plain set the report page uses; the second set trained
              with learning rate 3e-4, `codolpm-sl..._lr3e-4`, is not drawn)

The four core measurements -> keys in the result files (report/codol_compare.py, report/codol_percent.py,
report/codol_pm_compare.py):
  filter   -> "fb_filter"     sensory-to-command feedback filter, fit on force-noise recordings
  push    -> "push"          hand displacement + command change after 10 N x 50 ms pushes
  activity -> "geometry"      hidden states of the unperturbed centre-out reaches, 1 - linear CKA
  dsa      -> "DSA"           DMD of unperturbed activity, eigenvalue Wasserstein distance

Sources:
  A  results/motornet/paper_figs/fig1a_traces.npz (scripts/fig1_example_reach.py)
     results/motornet/codol/<run>.json (per-network push features of scripts/codol_measure.py)
  B  results/motornet/codol/distances_project.npz (pair distances), percent_project.json (percent correct)
  C  results/motornet/exp36_spectra/codol/<run>__f64.{json,npz} (scripts/exp36_spectra.py, float64)
  D  results/motornet/codol_pm/arm_vs_pointmass.json (report/codol_pm_compare.py)

    python report/paper_figs/fig1.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import style  # noqa: E402

# "inputdsa" is not drawn (style.CORE); its within/between distances stay in fig1_numbers.json because
# report/exp52_summary.py checks them.
KEY = {"filter": "fb_filter", "inputdsa": "inputdsa_irf", "push": "push", "activity": "geometry", "dsa": "DSA"}
SEEDS = list(range(16))
RES = ROOT / "results/motornet"
F_TRACES = RES / "paper_figs/fig1a_traces.npz"
F_DIST = RES / "codol/distances_project.npz"
F_PCT = RES / "codol/percent_project.json"
F_SPEC = RES / "exp36_spectra/codol"
F_PM = RES / "codol_pm/arm_vs_pointmass.json"
CELL = {"rl": "codol", "sl": "codol-sl"}

# Panel A: which of the saved trials to draw (target index and push direction index of codol_measure.push_dirs,
# multiples of 45 deg counter-clockwise from +x) and how many steps.
A_TARGET, A_DIR, A_PHASE = 0, 2, "hold"
A_STEPS = 100          # 1 s
PAIR_NAMES = ("shoulder", "elbow", "biarticular")   # codol_measure.PAIRS order, (flexor, extensor) each
# The antagonist pair drawn is the one whose activation changes most after the push (largest peak |pushed -
# undisturbed|, summed over the two networks), chosen in panel_a.

NUM: dict = {}


def rel(p):
    return str(Path(p).relative_to(ROOT))


# ------------------------------------------------------------------------------------------------ panel A
def schematic(ax):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.2, 3.9), 3.0, 2.2, boxstyle="round,pad=0.1", fc="#eef1f5", ec=style.NEUTRAL,
                                lw=0.8))
    ax.text(1.7, 5.0, "GRU\n64 units", ha="center", va="center", fontsize=style.FONT)
    # two-link arm: shoulder, elbow, hand
    sh, el, ha = np.array([6.0, 3.2]), np.array([8.6, 4.9]), np.array([6.9, 7.3])
    ax.plot(*np.stack([sh, el, ha]).T, color="k", lw=2.2, solid_capstyle="round", zorder=3)
    for p in (sh, el):
        ax.add_patch(Circle(p, 0.22, fc="white", ec="k", lw=0.9, zorder=4))
    ax.add_patch(Circle(ha, 0.28, fc="k", ec="k", zorder=4))
    mus = dict(color="#b34a4a", lw=0.8, zorder=2)

    def along(a, b, f0, f1, off):
        d = (b - a) / np.linalg.norm(b - a)
        nrm = np.array([-d[1], d[0]]) * off
        return np.stack([a + f0 * (b - a) + nrm, a + f1 * (b - a) + nrm])
    # shoulder pair (on the upper arm), elbow pair (across the elbow), biarticular pair (further out)
    for seg in [along(sh, el, 0.1, 0.65, 0.32), along(sh, el, 0.1, 0.65, -0.32),
                along(sh, el, 0.15, 1.0, 0.62), along(sh, el, 0.15, 1.0, -0.62)]:
        ax.plot(*seg.T, **mus)
    for off in (0.32, -0.32):
        ax.plot(*np.concatenate([along(sh, el, 0.55, 0.95, off), along(el, ha, 0.05, 0.4, off)]).T, **mus)
    ax.text(10.0, 9.9, "arm: 2 joints,\n6 muscles", ha="right", va="top", fontsize=style.FONT - 1,
            color="#b34a4a")
    kw = dict(arrowstyle="-|>", mutation_scale=8, lw=0.9, color="k")
    ax.add_patch(FancyArrowPatch((2.0, 6.4), (5.9, 7.4), connectionstyle="arc3,rad=-0.3", **kw))
    ax.text(3.0, 8.3, "muscle\ncommands", ha="center", va="bottom", fontsize=style.FONT - 1)
    ax.add_patch(FancyArrowPatch((5.6, 2.6), (1.6, 3.6), connectionstyle="arc3,rad=-0.35", **kw))
    ax.text(0.0, 1.3, "sensory feedback: hand,\nmuscle lengths and\nvelocities, target", ha="left", va="top",
            fontsize=style.FONT - 1)


def panel_a(fig, rect_paths, rect_mus):
    z = np.load(F_TRACES)
    seed = int(z["seed"])
    meta = list(z["co_push_meta"])
    ip = meta.index(f"{A_PHASE}|{A_TARGET}|{A_DIR}")
    on = int(z[f"push_on_{A_PHASE}"])
    steps = int(z["push_steps"])
    go = int(z["go_step"])
    dt_ms = 1000 * float(z["dt_s"])
    c = z["co_center"]
    tgt = 100 * (z["co_targets"][A_TARGET] - c)
    pdir = z["push_dirs"][A_DIR]
    a_num = {"seed": seed, "networks": {g: str(z[f"{g}__run"]) for g in CELL},
             "seed_choice": json.loads(str(z["seed_choice_json"])),
             "push": {"force_N": float(z["push_N"]), "duration_ms": steps * dt_ms,
                      "onset_ms_after_trial_start": on * dt_ms, "onset_ms_after_go_cue": (on - go) * dt_ms,
                      "direction_deg": float(np.rad2deg(np.arctan2(pdir[1], pdir[0]))),
                      "phase": "target hold" if A_PHASE == "hold" else "start hold"},
             "trial": {"target_index": A_TARGET, "target_cm_from_start": tgt.tolist(), "reach_cm": 10.0,
                       "go_cue_ms": go * dt_ms, "steps_drawn": A_STEPS, "step_ms": dt_ms},
             "checks_vs_saved_recordings": {k: float(z[k]) for k in z.files if k.startswith("check__")},
             "source": rel(F_TRACES)}

    axp = fig.add_axes(rect_paths)
    x0, y0, w, h = rect_mus
    axm = {"sl": fig.add_axes([x0, y0 + h * 0.54, w, h * 0.46]), "rl": fig.add_axes([x0, y0, w, h * 0.46])}
    t = np.arange(A_STEPS + 1) * dt_ms
    disp, mus = {}, {}
    resp = np.zeros(3)
    for g in CELL:
        dd = np.abs(z[f"{g}__co_push__act"][ip, :A_STEPS + 1] - z[f"{g}__co__act"][A_TARGET, :A_STEPS + 1]).max(0)
        resp += np.array([dd[list(p)].max() for p in z["muscle_pairs"]])
    PAIR = int(np.argmax(resp))
    pname = PAIR_NAMES[PAIR]
    for g, col in (("sl", style.SL), ("rl", style.RL)):
        hu = 100 * (z[f"{g}__co__hand"][A_TARGET, :A_STEPS + 1] - c)
        hp = 100 * (z[f"{g}__co_push__hand"][ip, :A_STEPS + 1] - c)
        axp.plot(hu[:, 0], hu[:, 1], color=col, lw=1.2)
        axp.plot(hp[:, 0], hp[:, 1], color=col, lw=1.2, ls=(0, (2.5, 1.5)))
        d = np.linalg.norm(hp - hu, axis=-1)
        disp[g] = {"peak_cm": float(d[on + 1:on + 26].max()),
                   "time_of_peak_ms_after_push_onset": float((np.argmax(d[on + 1:on + 26]) + 1) * dt_ms),
                   "undisturbed_hand_at_push_onset_cm_from_target": float(np.linalg.norm(hu[on] - tgt))}
        au = z[f"{g}__co__act"][A_TARGET, :A_STEPS + 1]
        ap = z[f"{g}__co_push__act"][ip, :A_STEPS + 1]
        ax = axm[g]
        fl, ex = style.LIGHT, None
        ax.axvspan(on * dt_ms, (on + steps) * dt_ms, color=style.LIGHT, alpha=0.6, lw=0)
        ax.axvline(go * dt_ms, color=style.CHANCE, lw=0.6, ls=":")
        for k, (m, lw_) in enumerate(((z["muscle_pairs"][PAIR][0], 1.2), (z["muscle_pairs"][PAIR][1], 0.7))):
            ax.plot(t, au[:, m], color=col, lw=lw_)
            ax.plot(t, ap[:, m], color=col, lw=lw_, ls=(0, (2.5, 1.5)))
        mus[g] = {"peak_change_flexor": float(np.abs(ap[:, z["muscle_pairs"][PAIR][0]]
                                                    - au[:, z["muscle_pairs"][PAIR][0]]).max()),
                  "peak_change_extensor": float(np.abs(ap[:, z["muscle_pairs"][PAIR][1]]
                                                      - au[:, z["muscle_pairs"][PAIR][1]]).max())}
        ax.set_xlim(0, A_STEPS * dt_ms)
        ax.set_ylim(0, None)
        ax.text(0.98, 0.95, "supervised" if g == "sl" else "RL", transform=ax.transAxes, ha="right", va="top",
                color=col, fontsize=style.FONT, bbox=dict(fc="white", ec="none", pad=0.5))
    axm["sl"].tick_params(labelbottom=False)
    axm["rl"].text(0.98, 0.68, "thick: flexor\nthin: extensor", transform=axm["rl"].transAxes, ha="right",
                   va="top", fontsize=style.FONT - 2, color=style.NEUTRAL)
    axm["rl"].set_xlabel("time from trial start (ms)")
    axm["sl"].text(go * dt_ms, 1.02, "go", transform=axm["sl"].get_xaxis_transform(), ha="center", va="bottom",
                   fontsize=style.FONT - 1, color=style.NEUTRAL)
    axm["sl"].text((on + steps / 2) * dt_ms, 1.02, "push", transform=axm["sl"].get_xaxis_transform(),
                   ha="center", va="bottom", fontsize=style.FONT - 1, color=style.NEUTRAL)
    fig.text(x0 - 0.06, y0 + h / 2, f"{pname} muscle\nactivation", rotation=90,
             ha="center", va="center", fontsize=style.FONT - 1)
    # hand-path axis
    tc = Circle(tgt, 1.0, fc="none", ec=style.CHANCE, lw=0.6, ls="-")
    axp.add_patch(tc)
    axp.plot(0, 0, "o", color="k", ms=2.5)
    hu = 100 * (z["sl__co__hand"][A_TARGET, on] - c)
    axp.annotate("", xy=hu + 1.6 * pdir, xytext=hu + 0.2 * pdir,
                 arrowprops=dict(arrowstyle="-|>", color="k", lw=0.9, mutation_scale=7))
    axp.text(*(hu + 1.9 * pdir + np.array([-0.3, -0.6])), "push\n10 N, 50 ms", fontsize=style.FONT - 1,
             ha="right", va="bottom")
    axp.set_xlim(-1, 12.5)
    axp.set_ylim(-2.0, 5.5)
    axp.set_xticks([0, 5, 10])
    axp.set_yticks([-2, 0, 2, 4])
    axp.set_aspect("equal")
    ins = axp.inset_axes([0.05, 0.36, 0.42, 0.6])
    for g, col in (("sl", style.SL), ("rl", style.RL)):
        hu = 100 * (z[f"{g}__co__hand"][A_TARGET, :A_STEPS + 1] - c)
        hp = 100 * (z[f"{g}__co_push__hand"][ip, :A_STEPS + 1] - c)
        ins.plot(hu[:, 0], hu[:, 1], color=col, lw=1.0)
        ins.plot(hp[:, 0], hp[:, 1], color=col, lw=1.0, ls=(0, (2.5, 1.5)))
    ins.add_patch(Circle(tgt, 1.0, fc="none", ec=style.CHANCE, lw=0.6))
    ins.set_xlim(tgt[0] - 1.3, tgt[0] + 1.3)
    ins.set_ylim(tgt[1] - 1.3, tgt[1] + 1.3)
    ins.set_aspect("equal")
    ins.set_xticks([])
    ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_visible(True)
        sp.set_color(style.NEUTRAL)
        sp.set_linewidth(0.5)
    ins.text(0.5, 1.02, "target, enlarged", transform=ins.transAxes, ha="center", va="bottom", fontsize=style.FONT - 2,
             color=style.NEUTRAL)
    axp.set_xlabel("hand x (cm)")
    axp.set_ylabel("hand y (cm)")
    axp.plot([], [], color="k", lw=1.0, label="undisturbed")
    axp.plot([], [], color="k", lw=1.0, ls=(0, (2.5, 1.5)), label="pushed")
    axp.legend(loc="lower center", bbox_to_anchor=(0.5, 1.04), ncol=2, handlelength=2.0, borderaxespad=0.0)
    a_num["pushed_minus_undisturbed_hand_in_this_trial"] = disp
    a_num["muscle_drawn"] = (f"{pname} flexor (thick) and {pname} extensor (thin) activation, 0-1; pair chosen as "
                             "the one with the largest peak activation change after the push, summed over the two "
                             "networks; peak change per pair (shoulder, elbow, biarticular): " +
                             ", ".join(f"{v:.3f}" for v in resp))
    a_num["pushed_minus_undisturbed_activation_in_this_trial"] = mus
    # scalar push features of the two networks against their sets (codol_measure: 256 random reaches)
    feats = {}
    for g in CELL:
        rows = [json.loads((RES / f"codol/2link_muscle_mn__gru64__{CELL[g]}__s{s}.json").read_text()) for s in SEEDS]
        feats[g] = {}
        for k in ("push_start_disp_cm", "push_hold_disp_cm", "push_start_du", "push_hold_du"):
            v = np.array([r[k] for r in rows])
            feats[g][k] = {"this_network": float(v[seed]), "set_median": float(np.median(v)),
                           "set_min": float(v.min()), "set_max": float(v.max()),
                           "rank_in_set_0_is_smallest": int(np.argsort(np.argsort(v))[seed])}
    a_num["push_features_vs_set"] = {"values": feats, "n_per_set": 16,
                                     "source": "results/motornet/codol/2link_muscle_mn__gru64__<cell>__s<seed>.json"}
    NUM["A"] = a_num
    return axp, axm


# ------------------------------------------------------------------------------------------------ panel B
def within_between():
    npz = np.load(F_DIST)
    out = {}
    for m, k in KEY.items():
        rr, ss, rs = npz[f"{k}|rl|rl"], npz[f"{k}|sl|sl"], npz[f"{k}|rl|sl"]
        assert len(rr) == len(ss) == 120 and len(rs) == 240, (k, len(rr), len(ss), len(rs))
        ref = float(np.median(rs))
        out[m] = {lab: dict(zip(("q25", "median", "q75"), (np.percentile(v, [25, 50, 75]) / ref).tolist()),
                            n_pairs=int(len(v)))
                  for lab, v in (("RL to RL", rr), ("supervised to supervised", ss), ("RL to supervised", rs))}
        out[m]["median RL to supervised, raw units"] = ref
    return out


def panel_b(ax):
    wb = within_between()
    pct = json.loads(F_PCT.read_text())["rl_vs_sl"]
    x = np.arange(len(style.CORE))
    for dx, lab, col, mk in ((-0.2, "supervised to supervised", style.SL, "o"), (0.0, "RL to RL", style.RL, "o"),
                             (0.2, "RL to supervised", style.NEUTRAL, "D")):
        md = np.array([wb[m][lab]["median"] for m in style.CORE])
        lo = np.array([wb[m][lab]["q25"] for m in style.CORE])
        hi = np.array([wb[m][lab]["q75"] for m in style.CORE])
        ax.errorbar(x + dx, md, yerr=[md - lo, hi - md], fmt=mk, color=col, ms=4 if mk == "o" else 3.4, lw=1.0,
                    capsize=0, label={"supervised to supervised": "supervised to supervised",
                                      "RL to RL": "RL to RL", "RL to supervised": "RL to supervised"}[lab])
    ax.axhline(1.0, color=style.LIGHT, lw=0.8, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels([])
    ax.set_xlim(-0.5, len(x) - 0.5)
    ax.set_ylim(0, 2.3)
    ax.set_yticks([0, 0.5, 1.0, 1.5])
    ax.set_ylabel("distance between networks\n(÷ median RL to supervised)")
    for i, m in enumerate(style.CORE):
        s = pct[KEY[m]]
        ax.text(i, 2.28, f"{s['pct']:.0f} %", ha="center", va="top", fontsize=style.FONT - 1)
        ax.text(i, 2.11, f"[{s['ci95_pct'][0]:.0f}, {s['ci95_pct'][1]:.0f}]", ha="center", va="top",
                fontsize=style.FONT - 2, color=style.NEUTRAL)
    ax.text(-0.5, 2.34, "assigned to the correct learner (95 % interval):", ha="left", va="bottom",
            fontsize=style.FONT - 1, color=style.NEUTRAL)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.80), ncol=3, handletextpad=0.2, columnspacing=0.8,
              borderaxespad=0.2)
    NUM["B"] = {"what": "pair distances divided by the median RL-to-supervised distance of the same measurement; "
                        "median and interquartile range over pairs; pairs that share starting weights excluded; "
                        "'inputdsa' is listed under distances but not drawn",
                "model_sets": {"RL": "codol", "supervised": "codol-sl"}, "n_networks_per_set": 16,
                "distances": wb,
                "percent_assigned_to_correct_learner": {
                    m: {"correct": pct[KEY[m]]["correct"], "n": pct[KEY[m]]["n"], "pct": pct[KEY[m]]["pct"],
                        "ci95_clopper_pearson_pct": pct[KEY[m]]["ci95_pct"]} for m in style.CORE},
                "assignment_rule": "each of the 32 networks is assigned to the learner of its nearest other network, "
                                   "excluding the network of the other learner trained from the same starting weights",
                "result_keys": KEY, "source": [rel(F_DIST), rel(F_PCT)]}


# ------------------------------------------------------------------------------------------------ panel C
def stability():
    out = {}
    for g, cell in CELL.items():
        rows = [json.loads((F_SPEC / f"2link_muscle_mn__gru64__{cell}__s{s}__f64.json").read_text()) for s in SEEDS]
        fp_rho = [np.load(F_SPEC / f"2link_muscle_mn__gru64__{cell}__s{s}__f64.npz")["jac_fp_rho"] for s in SEEDS]
        out[g] = {
            "le_cl_max": np.array([r["le_cl_max"] for r in rows]),
            "le_fp_max_median": np.array([r["le_fp_max_median"] for r in rows]),
            "jac_fp_rho_median": np.array([r["jac_fp_rho_median"] for r in rows]),
            "jac_fp_rho_max": np.array([r["jac_fp_rho_max"] for r in rows]),
            "jac_traj_rho_median": np.array([r["jac_traj_rho_median"] for r in rows]),
            "jac_traj_rho_max": np.array([r["jac_traj_rho_max"] for r in rows]),
            "frac_fp_rho_ge_1": np.array([float((v >= 1.0).mean()) for v in fp_rho]),
            "n_fp": np.array([len(v) for v in fp_rho]),
            "n_fp_rho_ge_1": np.array([int((v >= 1.0).sum()) for v in fp_rho]),
            "le_cl_n_pos": np.array([r["le_cl_n_pos"] for r in rows]),
            "seeds": [r["seed"] for r in rows],
        }
        assert out[g]["seeds"] == SEEDS
    return out


def strip(ax, vals, boundary, ylab, title):
    for i, (g, col) in enumerate((("sl", style.SL), ("rl", style.RL))):
        v = vals[g]
        ax.scatter(i + style.jitter(len(v), 0.13, seed=i), v, s=9, color=col, alpha=0.75, lw=0, zorder=2)
        ax.plot([i - 0.28, i + 0.28], [np.median(v)] * 2, color="k", lw=1.3, zorder=3)
    ax.axhline(boundary, color=style.CHANCE, lw=0.8, ls=(0, (3, 2)), zorder=0)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["supervised", "RL"])
    ax.set_xlim(-0.45, 1.45)
    ax.set_ylabel(ylab)
    ax.set_title(title, fontsize=style.FONT, pad=4)


def panel_c(ax_cl, ax_fp):
    st = stability()
    strip(ax_cl, {g: st[g]["le_cl_max"] for g in CELL}, 0.0,
          "largest Lyapunov\nexponent (per step)", "network + arm,\nclosed loop")
    lo = min(st["sl"]["le_cl_max"].min(), st["rl"]["le_cl_max"].min())
    ax_cl.set_ylim(lo * 1.15, 0.008)
    ax_cl.text(-0.42, 0.0, "boundary", ha="left", va="bottom", fontsize=style.FONT - 1, color=style.NEUTRAL)
    strip(ax_fp, {g: st[g]["jac_fp_rho_median"] for g in CELL}, 1.0,
          "largest |eigenvalue|\nof dF/dh", "network alone,\nfixed points")
    ax_fp.set_ylim(0.78, 1.02)
    ax_fp.text(-0.42, 1.0, "boundary", ha="left", va="bottom", fontsize=style.FONT - 1, color=style.NEUTRAL)

    def summ(v):
        return {"median": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v)),
                "per_network_seed0_to_15": [float(a) for a in v]}
    c = {"model_sets": {"RL": "codol", "supervised": "codol-sl"},
         "excluded": "networks trained from the preprint's starting weights (codol-pinit, codol-pinit-sl) and the "
                     "noise-trained supervised sets",
         "n_networks_per_set": 16,
         "boundaries": {
             "note": "h[t+1] = F(h[t], s[t]) is a discrete-time map with 10 ms steps. Its local stability boundary is "
                     "an eigenvalue modulus of 1 for dF/dh (and a Lyapunov exponent of 0). The boundary 0 on the real "
                     "part of an eigenvalue belongs to a continuous-time system dh/dt = f(h) and does not apply to "
                     "these eigenvalues. An eigenvalue modulus r corresponds to a continuous-time rate ln(r) / 0.01 s.",
             "closed_loop_lyapunov": 0.0, "fixed_point_eigenvalue_modulus": 1.0},
         "drawn": {
             "left": "le_cl_max: largest Lyapunov exponent of the closed loop (64 hidden units + 2 joint angles + 2 "
                     "joint velocities + 6 muscle activations), QR method over 500 steps (5 s) of the 8 centre-out "
                     "reaches, mean over reaches; per 10 ms step, natural log",
             "right": "jac_fp_rho_median: largest eigenvalue modulus of dF/dh at the network's fixed points (input "
                      "clamped at the sensory input of each time point, every 5th step from 0 to 145 of the 8 "
                      "reaches, up to 240 fixed points per network), median over fixed points"},
         "values": {g: {k: summ(st[g][k]) for k in ("le_cl_max", "jac_fp_rho_median", "le_fp_max_median",
                                                     "jac_fp_rho_max", "jac_traj_rho_median", "jac_traj_rho_max",
                                                     "frac_fp_rho_ge_1")} for g in CELL},
         "counts_stable": {}, "source": rel(F_SPEC) + "/2link_muscle_mn__gru64__<cell>__s<seed>__f64.{json,npz} "
                                                      "(scripts/exp36_spectra.py; summary.json = report/exp36_figs/"
                                                      "spectra_task2.png)"}
    for g in CELL:
        s = st[g]
        c["counts_stable"][g] = {
            "closed-loop largest Lyapunov exponent < 0": int((s["le_cl_max"] < 0).sum()),
            "closed loop: no positive exponent on any reach (le_cl_n_pos = 0)": int((s["le_cl_n_pos"] == 0).sum()),
            "fixed points: median largest |eigenvalue| < 1": int((s["jac_fp_rho_median"] < 1).sum()),
            "fixed points: largest Lyapunov exponent at fixed points (paper's method), median < 0":
                int((s["le_fp_max_median"] < 0).sum()),
            "fixed points: EVERY fixed point has largest |eigenvalue| < 1": int((s["jac_fp_rho_max"] < 1).sum()),
            "along the reaches: median largest |eigenvalue| < 1": int((s["jac_traj_rho_median"] < 1).sum()),
            "along the reaches: every step largest |eigenvalue| < 1": int((s["jac_traj_rho_max"] < 1).sum()),
            "fixed points with largest |eigenvalue| >= 1, total over the 16 networks":
                f"{int(s['n_fp_rho_ge_1'].sum())} of {int(s['n_fp'].sum())}",
            "of 16": 16}
    NUM["C"] = c


# ------------------------------------------------------------------------------------------------ panel D
def panel_d(ax):
    d = json.loads(F_PM.read_text())
    x = np.arange(len(style.CORE))
    out = {}
    for dx, body, kw in ((-0.15, "arm", dict(fmt="o", color=style.NEUTRAL, mfc=style.NEUTRAL)),
                         (0.15, "point mass", dict(fmt="o", color=style.NEUTRAL, mfc="white", mew=1.0))):
        p, lo, hi = [], [], []
        out[body] = {}
        for m in style.CORE:
            r = d[body][KEY[m]]
            pc, el, eh = style.percent_with_ci(r["correct"], r["n"])
            assert np.isclose(pc, r["pct_correct"]) and np.allclose([pc - el, pc + eh], r["ci95"]), (body, m)
            p.append(pc), lo.append(el), hi.append(eh)
            out[body][m] = {"correct": r["correct"], "n": r["n"], "pct": pc, "ci95_clopper_pearson_pct":
                            [pc - el, pc + eh]}
        ax.errorbar(x + dx, p, yerr=[lo, hi], ms=4.5, lw=1.0, capsize=0, label=body, **kw)
    style.chance_line(ax)
    ax.text(len(x) - 0.45, 49, "random chance", ha="right", va="top", fontsize=style.FONT - 1, color=style.CHANCE)
    ax.set_ylim(0, 104)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlim(-0.5, len(x) - 0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([style.SHORT[m] for m in style.CORE])
    ax.set_ylabel("networks assigned to\nthe correct learner (%)")
    ax.legend(loc="lower left", ncol=2, handletextpad=0.2, columnspacing=1.0, borderaxespad=0.2)
    NUM["D"] = {"what": "percent of the 32 networks (16 RL, 16 supervised) assigned to the correct learner; 95 % "
                        "Clopper-Pearson interval; random chance 50 %",
                "model_sets": {"arm": {"RL": "codol", "supervised": "codol-sl"},
                               "point mass": {"RL": "codolpm", "supervised": "codolpm-sl (plain; the report page's "
                                                                            "set; the lr3e-4 set is not drawn)"}},
                "values": out, "result_keys": KEY, "source": rel(F_PM)}


# ------------------------------------------------------------------------------------------------ main
def main():
    style.apply()
    W, H = style.FULL_WIDTH, 6.9
    fig = plt.figure(figsize=(W, H))
    fx = lambda inch: inch / W  # noqa: E731
    fy = lambda inch: inch / H  # noqa: E731

    # A: schematic, hand paths, muscle activity
    ax_s = fig.add_axes([fx(0.0), fy(4.75), fx(2.05), fy(2.0)])
    schematic(ax_s)
    axp, axm = panel_a(fig, [fx(2.45), fy(4.9), fx(2.5), fy(1.55)], [fx(5.5), fy(4.95), fx(1.7), fy(1.8)])
    style.panel_label(ax_s, "A", dx=0.02, dy=0.97)

    # B (top left) and D (bottom left) share the measurement axis; C on the right
    ax_b = fig.add_axes([fx(0.65), fy(2.6), fx(3.3), fy(1.6)])
    panel_b(ax_b)
    style.panel_label(ax_b, "B", dx=-0.15)
    ax_d = fig.add_axes([fx(0.65), fy(0.55), fx(3.3), fy(1.55)])
    panel_d(ax_d)
    style.panel_label(ax_d, "D", dx=-0.15)
    ax_cl = fig.add_axes([fx(4.72), fy(0.55), fx(0.85), fy(3.4)])
    ax_fp = fig.add_axes([fx(6.35), fy(0.55), fx(0.85), fy(3.4)])
    panel_c(ax_cl, ax_fp)
    style.panel_label(ax_cl, "C", dx=-0.7, dy=1.08)

    path = style.save(fig, "fig1")
    NUM["files"] = {"figure": [str(path), str(path.with_suffix(".pdf"))], "script": rel(Path(__file__))}
    (HERE / "fig1_numbers.json").write_text(json.dumps(NUM, indent=1, default=float))
    print("wrote", path, HERE / "fig1_numbers.json")


if __name__ == "__main__":
    main()
