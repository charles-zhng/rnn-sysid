"""Figure 4: PPO's clipping and the feedback filter / sensory input gain (task 2, arm, GRU-64).

Plots only, from saved result files in results/motornet/codol/ (no training, no new measurements):
  clip_plateau_project.json    exp_42 + exp_44 clipping series (limits 0.1 and 0.03 = the longer-trained cells)
  small_step_project.json      exp_45 clipped PPO against unclipped PPO at a lower learning rate (matched KL per batch)
  ladder_nocritic_project.json exp_41 + exp_43 series of learners at action noise 0.2 (rungs 0, 1, 2L, 3)
  compare_project.json         exp_36 supervised networks under constant noise 0.2 (cross-check of rung 0)

Panel A: position between learners of the feedback filter, activity patterns and autonomous DSA against the
clipping limit (group position, 95 % bootstrap interval over the 16 networks), and the raw sensory input gain
(median and interquartile range over the 16 networks) on its own axes, because it has no 0-1 position.
Panel B: clipped PPO against unclipped PPO with the whole learning rate lowered (exp_45) and unclipped PPO with
only the policy's learning rate lowered (exp_51, results/motornet/exp51/summary.json), at a higher and a lower
level of KL per batch; each group is labelled with its own measured KL (the exp_51 policy-lr/45 group overshot
its 0.013 target). Learners are the list B_LEARNERS; a further learner is one more entry there.
Panel C: for each signature, the step of the series of learners where it makes its largest move toward the RL level.

Writes report/paper_figs/fig4.{png,pdf} and report/paper_figs/fig4_numbers.json.
    python report/paper_figs/fig4.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style  # noqa: E402

ROOT = HERE.parents[1]
RES = ROOT / "results/motornet/codol"
GAIN_COLOR = "#8b1e3f"   # sensory input gain: wine red (not blue, not orange, not a METRIC_COLOR)
GAIN_MARKER = "s"
SL_KEY, RL_KEY = "supervised (codol-sl)", "RL (codol)"   # feature keys of the reference sets


def load(name):
    return json.loads((RES / name).read_text())


def rel(path):
    return str(Path(path).relative_to(ROOT))


# Same rescaling as report/paper_figs/fig3.py (copied): the supervised set's (codol-sl) own position -> 0 and the
# RL set's (codol) own position -> 1, per measurement; reference values = the "supervised" and "RL" entries of
# "position" in the result files (identical across the files used here, asserted in panel_c_data).
RESCALE = True


def scale(p, ends):
    """Raw position -> plotted position (0 = supervised set, 1 = RL set when RESCALE)."""
    s, r = ends
    p = np.asarray(p, float)
    return (p - s) / (r - s) if RESCALE else p


def ends_of(d, metric):
    return (d["position"][metric]["supervised"], d["position"][metric]["RL"])


def pos_entry(d, metric, key):
    """Group position and its 95 % bootstrap interval, raw and rescaled."""
    lo, hi = d["position_ci95"][metric][key]
    ends = ends_of(d, metric)
    raw = d["position"][metric][key]
    return {"position": float(scale(raw, ends)), "ci95": [float(x) for x in scale([lo, hi], ends)],
            "position_raw": raw, "ci95_raw": [lo, hi],
            "end_positions_raw": {"supervised": ends[0], "RL": ends[1]}, "n_networks": 16}


def feat_entry(d, feat, key):
    f = d["features"][feat][key]
    return {"median": f["median"], "q25": f["q25"], "q75": f["q75"], "n_networks": f["n"]}


# ---------------------------------------------------------------- panel A: clipping limit
A_FILE = "clip_plateau_project.json"
A_LIMITS = [  # (label, key in clip_plateau_project.json, cell, env steps)
    ("none", "none", "codol-fs0.2-noclip", "6e9"),
    ("1.0", "1", "codol-fs0.2-clip1", "6e9"),
    ("0.3", "0.3", "codol-fs0.2-clip0.3", "6e9"),
    ("0.1", "0.1-12e9", "codol-fs0.2-clip0.1-12e9", "12e9 (exp_44)"),
    ("0.03", "0.03-24e9", "codol-fs0.2-clip0.03-24e9", "24e9 (exp_44)"),
]
A_METRICS = [  # (style key, key in the result file, drawn strongly)
    ("filter", "fb_filter", True),
    ("activity", "geometry", False),
    ("dsa", "DSA", False),
]


def panel_a_data():
    d = load(A_FILE)
    out = {"source": rel(RES / A_FILE), "spread": "position: 95 % bootstrap interval over the 16 networks "
           "(position_ci95); sensory input gain: interquartile range over the 16 networks",
           "rule_position": d["rule_position"],
           "note": "limits 0.1 and 0.03 use the longer-trained networks of exp_44 (codol-fs0.2-clip0.1-12e9, "
                   "12e9 env steps; codol-fs0.2-clip0.03-24e9, 24e9 env steps), as the report page does",
           "reference_sets": {"supervised": "codol-sl", "RL": "codol (PPO, own action noise, 6e9 env steps)"},
           "limits": []}
    for lab, key, cell, steps in A_LIMITS:
        assert d["cells"][key]["cell"] == cell, (key, cell)
        pc = d["policy_change"][key]["kl_mean"]
        row = {"clipping_limit": lab, "cell": cell, "env_steps": steps, "n_networks": 16,
               "kl_per_batch": {"median": pc["median"], "q25": pc["q25"], "q75": pc["q75"], "n": pc["n"]},
               "reward_mean": d["training"][key]["reward_mean"]}
        for sk, mk, _ in A_METRICS:
            row[sk] = pos_entry(d, mk, key)
        row["input_gain"] = feat_entry(d, "hold_B_norm", key)
        out["limits"].append(row)
    out["reference_positions"] = {sk: {"supervised": d["position"][mk]["supervised"],
                                       "RL": d["position"][mk]["RL"]} for sk, mk, _ in A_METRICS}
    out["reference_input_gain"] = {"supervised": feat_entry(d, "hold_B_norm", SL_KEY),
                                   "RL": feat_entry(d, "hold_B_norm", RL_KEY)}
    return out


# ---------------------------------------------------------------- panel B: clipping against small steps
# One entry per learner. "groups" maps each KL level to (result file relative to the project root, group key
# or cell). Levels are the two KL targets of exp_45; every group is drawn and labelled with its own measured KL.
# "fill": marker fill (full = clipping, none = whole learning rate lowered, half = policy learning rate lowered).
B_LEVELS = ["0.013", "0.004"]
B_LEVEL_LABEL = {"0.013": "higher KL", "0.004": "lower KL"}
SMALL_STEP = "results/motornet/codol/small_step_project.json"
EXP51 = "results/motornet/exp51/summary.json"
B_LEARNERS = [
    {"label": "clipping", "fill": "full",
     "groups": {"0.013": (SMALL_STEP, "clip0.3"), "0.004": (SMALL_STEP, "clip0.1-12e9")},
     "steps": {"0.013": "6e9", "0.004": "12e9 (exp_44)"},
     "detail": {"0.013": "clipping limit 0.3", "0.004": "clipping limit 0.1"}},
    {"label": "no clipping, lower learning rate", "fill": "none",
     "groups": {"0.013": (SMALL_STEP, "lr45-24e9"), "0.004": (SMALL_STEP, "lr60-24e9")},
     "steps": {"0.013": "24e9", "0.004": "24e9"},
     "detail": {"0.013": "learning rate / 45", "0.004": "learning rate / 60"}},
    {"label": "no clipping, lower policy learning rate only", "fill": "half",
     "groups": {"0.013": (EXP51, "codol-fs0.2-noclip-alr45-24e9"),
                "0.004": (EXP51, "codol-fs0.2-noclip-alr80-24e9")},
     "steps": {"0.013": "24e9 (exp_51)", "0.004": "24e9 (exp_51)"},
     "detail": {"0.013": "policy learning rate / 45, critic learning rate standard",
                "0.004": "policy learning rate / 80, critic learning rate standard"}},
]
B_REF_FILE = "small_step_project.json"
# exp_51 cells that are also drawn from small_step_project.json (cross-check of the two files)
B_CROSSCHECK = {"clip0.3": "codol-fs0.2-clip0.3", "clip0.1-12e9": "codol-fs0.2-clip0.1-12e9",
                "lr45-24e9": "codol-fs0.2-noclip-lr45-24e9", "lr60-24e9": "codol-fs0.2-noclip-lr60-24e9"}


def load_root(path):
    return json.loads((ROOT / path).read_text())


def exp51_ends(d):
    p = d["position"]["fb_filter"]
    return (p["codol-sl"]["set_level"], p["codol"]["set_level"])


def b_group(fname, key):
    """One panel-B group from small_step_project.json (group key) or exp51/summary.json (cell name)."""
    d = load_root(fname)
    if "position_ci95" in d:   # small_step_project.json
        pc = d["policy_change"][key]["kl_mean"]
        return {"cell": d["groups"][key]["cell"],
                "kl_per_batch": {"median": pc["median"], "q25": pc["q25"], "q75": pc["q75"], "n": pc["n"]},
                "filter": pos_entry(d, "fb_filter", key),
                "input_gain": feat_entry(d, "hold_B_norm", key),
                "reward_mean": d["training"][key]["reward_mean"],
                "nearest_rl_filter": d["percent_nearest_rl"]["fb_filter"][key]["correct"]}
    # exp51/summary.json: set-level position (codol_ladder rule) and its bootstrap interval (rng seed 0 per cell)
    pos = d["position"]["fb_filter"][key]
    ends = exp51_ends(d)
    raw, (lo, hi) = pos["set_level"], pos["set_level_ci95"]
    g = d["scalars"]["hold_B_norm"][key]["raw"]
    pc = d["policy_change"][key]["kl_mean"]
    return {"cell": key,
            "kl_per_batch": {"median": pc["median"], "q25": pc["q25"], "q75": pc["q75"], "n": pc["n"]},
            "filter": {"position": float(scale(raw, ends)), "ci95": [float(x) for x in scale([lo, hi], ends)],
                       "position_raw": raw, "ci95_raw": [lo, hi],
                       "end_positions_raw": {"supervised": ends[0], "RL": ends[1]}, "n_networks": pos["n"]},
            "input_gain": {"median": g["median"], "q25": g["q25"], "q75": g["q75"], "n_networks": len(g["values"])},
            "reward_mean": d["training"][key]["reward_mean"],
            "nearest_rl_filter": pos["nearest_rl"]}


def b_crosscheck():
    """exp51/summary.json against small_step_project.json for the cells drawn from the latter."""
    ss, e51 = load_root(SMALL_STEP), load_root(EXP51)
    ends_ss = (ss["position"]["fb_filter"]["supervised"], ss["position"]["fb_filter"]["RL"])
    assert np.allclose(exp51_ends(e51), ends_ss, rtol=1e-9, atol=0), (exp51_ends(e51), ends_ss)
    for k51, kss in (("codol-sl", SL_KEY), ("codol", RL_KEY)):
        assert np.isclose(e51["scalars"]["hold_B_norm"][k51]["raw"]["median"],
                          ss["features"]["hold_B_norm"][kss]["median"], rtol=1e-9, atol=0), k51
    out = {}
    for gk, cell in B_CROSSCHECK.items():
        a, b = b_group(SMALL_STEP, gk), b_group(EXP51, cell)
        r = {"position_raw": [a["filter"]["position_raw"], b["filter"]["position_raw"]],
             "input_gain_median_q25_q75": [[a["input_gain"][k] for k in ("median", "q25", "q75")],
                                           [b["input_gain"][k] for k in ("median", "q25", "q75")]],
             "kl_median": [a["kl_per_batch"]["median"], b["kl_per_batch"]["median"]],
             "nearest_rl_filter": [a["nearest_rl_filter"], b["nearest_rl_filter"]],
             "ci95_raw": [a["filter"]["ci95_raw"], b["filter"]["ci95_raw"]]}
        r["identical_except_ci95"] = bool(
            np.isclose(*r["position_raw"], rtol=1e-9, atol=0)
            and np.allclose(*r["input_gain_median_q25_q75"], rtol=1e-9, atol=0)
            and np.isclose(*r["kl_median"], rtol=1e-9, atol=0)
            and r["nearest_rl_filter"][0] == r["nearest_rl_filter"][1])
        r["ci95_raw_max_abs_diff"] = float(np.max(np.abs(np.subtract(*r["ci95_raw"]))))
        assert r["identical_except_ci95"], (gk, r)
        out[cell] = r
    return {"note": "each pair = [small_step_project.json (plotted), exp51/summary.json]; positions, input gain, "
                    "KL and nearest-RL counts are identical. The 95 % bootstrap intervals differ slightly because "
                    "small_step_project.json drew all groups from one rng (seed 0) in sequence, while exp51 "
                    "reseeds the rng (seed 0) per cell; the exp_51 learners use the exp51 intervals.",
            "cells": out}


def panel_b_data():
    out = {"rule_position": load(B_REF_FILE)["rule_position"],
           "spread": "feedback filter: 95 % bootstrap interval over the 16 networks; sensory input gain: "
                     "interquartile range over the 16 networks",
           "kl_per_batch_definition": "brax kl_mean, mean over log points 2-30 of a run, median over the 16 seeds",
           "levels_definition": ("level keys are the two KL targets of exp_45 (clipping limit 0.3 ~ 0.013, clipping "
                                 "limit 0.1 ~ 0.004). The groups at the 0.004 level match in KL; at the 0.013 level "
                                 "the policy-learning-rate/45 group (exp_51) overshot: its measured KL is about twice "
                                 "the target. The figure labels each group with its own measured KL."),
           "learners": []}
    for L in B_LEARNERS:
        ent = {"label": L["label"], "levels": {}}
        for lev in B_LEVELS:
            fname, key = L["groups"][lev]
            g = b_group(fname, key)
            ent["levels"][lev] = {"source": fname, "group_key": key, "cell": g.pop("cell"),
                                  "setting": L["detail"][lev], "env_steps": L["steps"][lev], "n_networks": 16,
                                  **g}
        out["learners"].append(ent)
    d = load(B_REF_FILE)
    out["reference"] = {"filter_position": {"supervised": d["position"]["fb_filter"]["supervised"],
                                            "RL": d["position"]["fb_filter"]["RL"]},
                        "input_gain": {"supervised": feat_entry(d, "hold_B_norm", SL_KEY),
                                       "RL": feat_entry(d, "hold_B_norm", RL_KEY)}}
    out["exp51_crosscheck"] = b_crosscheck()
    return out


# ---------------------------------------------------------------- panel C: summary matrix
C_STAGES = [  # (column label, source file, key; None = the plain supervised reference set)
    ("plain supervised", "ladder_nocritic_project.json", "supervised"),
    ("+ action noise 0.2", "ladder_nocritic_project.json", "0"),           # codol-cn0.2-sl
    ("+ RL objective", "ladder_nocritic_project.json", "1"),               # codol-cn0.2-disc-sl
    ("+ sampled gradient", "ladder_nocritic_project.json", "2L"),          # codol-fs0.2-pglin
    ("+ critic, short rollouts", "ladder_nocritic_project.json", "3"),     # codol-fs0.2-a2c
    ("+ minibatch epochs", "clip_plateau_project.json", "none"),           # codol-fs0.2-noclip
    ("+ clipping", "clip_plateau_project.json", "0.1"),                    # codol-fs0.2 (6e9, like the RL set)
]
C_COLS = ["Action\nnoise", "RL\nobjective", "Sampled\ngradient", "Critic on\nshort rollouts",
          "Minibatch epochs,\nno clipping", "Clipping"]
C_ROWS = [  # (label, kind, key)
    ("Push response", "position", "push"),
    ("Slow modes in hold", "feature", "hold_n_slow"),
    ("Activity patterns", "position", "geometry"),
    (style.LABEL["dsa"], "position", "DSA"),
    ("Feedback filter", "position", "fb_filter"),
    ("Sensory input gain", "feature", "hold_B_norm"),
]
SECONDARY = 1.0 / 3.0


def stage_value(kind, key, fname, gkey):
    d = load(fname)
    if kind == "position":
        return d["position"][key][gkey]
    fkey = SL_KEY if gkey == "supervised" else gkey
    return d["features"][key][fkey]["median"]


def stage_cell(fname, gkey):
    if gkey == "supervised":
        return "codol-sl"
    d = load(fname)
    return d.get("rungs", d.get("cells", {}))[gkey]["cell"]


def panel_c_data():
    ref = load("ladder_nocritic_project.json")
    stages = [{"label": lab, "source": rel(RES / f), "key": k, "cell": stage_cell(f, k)}
              for lab, f, k in C_STAGES]
    # Cross-checks: the stages read from different files share their reference sets and agree where they overlap.
    cp = load("clip_plateau_project.json")
    lp = load("ladder_project.json")
    for _, kind, key in C_ROWS:
        if kind == "position":
            assert np.isclose(cp["position"][key]["supervised"], ref["position"][key]["supervised"])
            assert np.isclose(cp["position"][key]["RL"], ref["position"][key]["RL"])
            assert np.isclose(lp["position"][key]["3b"], cp["position"][key]["none"])
    # exp_36: constant noise 0.2 push position from compare_project.json distances
    cmp36 = load("compare_project.json")["summary"]["push"]
    p36 = cmp36["noise 0.2 to supervised"]["median"] / (cmp36["noise 0.2 to supervised"]["median"]
                                                         + cmp36["noise 0.2 to RL"]["median"])
    assert np.isclose(p36, ref["position"]["push"]["0"], atol=1e-6), (p36, ref["position"]["push"]["0"])

    rows = []
    for lab, kind, key in C_ROWS:
        vals = [stage_value(kind, key, f, k) for _, f, k in C_STAGES]
        if kind == "position":
            sl, rl = ref["position"][key]["supervised"], ref["position"][key]["RL"]
        else:
            sl, rl = ref["features"][key][SL_KEY]["median"], ref["features"][key][RL_KEY]["median"]
        sgn = np.sign(rl - sl)
        sc = [float((v - sl) / (rl - sl)) for v in vals]
        steps = []
        for i in range(len(C_COLS)):
            a, b = vals[i], vals[i + 1]
            steps.append({"step": C_COLS[i].replace("\n", " "), "from_raw": a, "to_raw": b,
                          "from": sc[i], "to": sc[i + 1],
                          "move_toward_rl": float(sgn * (b - a)),
                          "move_as_fraction_of_gap": float(sgn * (b - a) / abs(rl - sl)),
                          "distance_reduction": float(abs(a - rl) - abs(b - rl))})
        mv = np.array([s["move_toward_rl"] for s in steps])
        big = int(np.argmax(mv))
        sec = [i for i in range(len(mv)) if i != big and mv[i] >= SECONDARY * mv[big]]
        dr = np.array([s["distance_reduction"] for s in steps])
        big_d = int(np.argmax(dr))
        sec_d = [i for i in range(len(dr)) if i != big_d and dr[i] >= SECONDARY * dr[big_d]]
        rows.append({"row": lab, "measure": key, "kind": kind,
                     "units": "position between learners" if kind == "position" else
                     ("median number of slow modes" if key == "hold_n_slow" else "median sensory input gain"),
                     "supervised_set_raw": sl, "RL_set_raw": rl, "values_along_series_raw": vals,
                     "values_along_series_rescaled": sc, "steps": steps,
                     "largest": big, "secondary": sec,
                     "alternative_rule_distance_reduction": {"largest": C_COLS[big_d].replace("\n", " "),
                                                             "secondary": [C_COLS[i].replace("\n", " ")
                                                                           for i in sec_d]}})
    return {"plotted_values": ("every row on one scale: (value - supervised set) / (RL set - supervised set), "
                               "0 = codol-sl, 1 = codol; for positions this is the fig3 rescaling, for slow modes "
                               "and input gain the change as a fraction of the gap between the two sets' medians"),
            "rule": ("move toward RL at a step = (value after - value before) x sign(RL set - supervised set), in "
                     "the row's own units (position for push, activity, DSA, filter; raw median for slow modes "
                     "and input gain). Filled dot: the step with the largest move; open dot: any other step "
                     "whose move is at least 1/3 of the largest. Dot area scales with the move as a fraction of "
                     "the supervised-to-RL gap of that row. 'alternative_rule_distance_reduction' gives the "
                     "result if a move is instead counted as the reduction of |value - RL set|."),
            "stages": stages, "rows": rows,
            "series_note": ("Same six learners as the report page's bar chart: rungs 0, 1, 2L, 3 of "
                            "ladder_nocritic_project.json, PPO without clipping (codol-fs0.2-noclip, 6e9) and full "
                            "PPO = codol-fs0.2 (6e9 env steps) from clip_plateau_project.json. The "
                            "first column starts at the plain supervised set codol-sl. All at action noise 0.2 "
                            "except codol-sl (none). Sampled gradient without critic: 48e9 env steps; critic and "
                            "PPO without clipping: 6e9."),
            "exp36_crosscheck_push_noise0.2": {"source": rel(RES / "compare_project.json"), "position": p36}}


# ---------------------------------------------------------------- drawing
def draw_a(ax, axg, A):
    xs = np.arange(len(A["limits"]))
    for sk, _, strong in A_METRICS:
        c, m = style.METRIC_COLOR[sk], style.METRIC_MARKER[sk]
        y = np.array([r[sk]["position"] for r in A["limits"]])
        lo = np.array([r[sk]["ci95"][0] for r in A["limits"]])
        hi = np.array([r[sk]["ci95"][1] for r in A["limits"]])
        kw = dict(lw=1.6, ms=5, alpha=1.0) if strong else dict(lw=0.8, ms=3.5, alpha=0.55)
        ax.errorbar(xs, y, yerr=[y - lo, hi - y], color=c, marker=m, capsize=0, elinewidth=kw["lw"] * 0.8,
                    lw=kw["lw"], ms=kw["ms"], alpha=kw["alpha"], zorder=3 if strong else 2)
    style.position_axis(ax, "y")
    ax.set_ylim(-0.06, 1.14)
    _limit_xaxis(ax, A)
    ax.set_ylabel("Position between learners")

    # input gain, raw
    y = np.array([r["input_gain"]["median"] for r in A["limits"]])
    lo = np.array([r["input_gain"]["q25"] for r in A["limits"]])
    hi = np.array([r["input_gain"]["q75"] for r in A["limits"]])
    axg.errorbar(xs, y, yerr=[y - lo, hi - y], color=GAIN_COLOR, marker=GAIN_MARKER, lw=1.6, ms=5,
                 elinewidth=1.2, capsize=0, zorder=3)
    for k, col, lab in (("supervised", style.SL, "supervised set"), ("RL", style.RL, "RL set")):
        g = A["reference_input_gain"][k]["median"]
        axg.axhline(g, color=col, lw=0.8, alpha=0.5, zorder=0)
        axg.text(1.02, g, lab, color=col, transform=axg.get_yaxis_transform(), va="center", ha="left",
                 fontsize=style.FONT - 1)
    axg.set_ylim(0, 1.6)
    _limit_xaxis(axg, A)
    axg.set_ylabel("Sensory input gain")


def _limit_xaxis(ax, A):
    xs = list(range(len(A["limits"])))
    ax.set_xticks(xs)
    ax.set_xticklabels([r["clipping_limit"] for r in A["limits"]])
    ax.set_xlim(-0.4, len(xs) - 0.6)
    ax.set_xlabel("Clipping limit (loosest to tightest)")
    ax.tick_params(axis="x", length=0)


def fill_kw(fill, col):
    """Marker fill of a panel-B learner: full, none (white) or half (left half filled)."""
    if fill == "full":
        return dict(mfc=col)
    if fill == "none":
        return dict(mfc="white")
    return dict(mfc=col, fillstyle="left", markerfacecoloralt="white")


B_OFF = 0.36   # spacing of the learners within a KL level (data units)
B_LEVEL_GAP = 1.2   # spacing of the two KL levels (data units)


def draw_b(axf, axg, B):
    nL = len(B["learners"])
    off = B_OFF * (np.arange(nL) - (nL - 1) / 2)
    xs, kls = [], []
    for j, lev in enumerate(B_LEVELS):
        for i, L in enumerate(B["learners"]):
            xs.append(j * B_LEVEL_GAP + off[i])
            kls.append(L["levels"][lev]["kl_per_batch"]["median"])
    for ax, kind, col in ((axf, "filter", style.METRIC_COLOR["filter"]), (axg, "input_gain", GAIN_COLOR)):
        mk = style.METRIC_MARKER["filter"] if kind == "filter" else GAIN_MARKER
        for j, lev in enumerate(B_LEVELS):
            for i, L in enumerate(B["learners"]):
                e = L["levels"][lev][kind]
                if kind == "filter":
                    y, lo, hi = e["position"], e["ci95"][0], e["ci95"][1]
                else:
                    y, lo, hi = e["median"], e["q25"], e["q75"]
                ax.errorbar([j * B_LEVEL_GAP + off[i]], [y], yerr=[[y - lo], [hi - y]], color=col, marker=mk, ms=7 if mk == "o" else 6,
                            mew=1.0, elinewidth=1.2, capsize=0, ls="none", zorder=3,
                            **fill_kw(B_LEARNERS[i]["fill"], col))
        # each group's own measured KL per batch is the tick label under its marker; level names below
        ax.set_xticks(xs)
        ax.set_xticklabels([_fmt_kl(v) for v in kls], fontsize=style.FONT - 1.5, color=style.NEUTRAL)
        for j, lev in enumerate(B_LEVELS):
            ax.annotate(B_LEVEL_LABEL[lev], (j * B_LEVEL_GAP, 0), xycoords=("data", "axes fraction"), xytext=(0, -15),
                        textcoords="offset points", ha="center", va="top", fontsize=style.FONT - 1)
        ax.set_xlim(-0.52, (len(B_LEVELS) - 1) * B_LEVEL_GAP + 0.52)
        ax.set_xlabel("Measured policy change per batch (KL)", labelpad=13)
        ax.tick_params(axis="x", length=2, pad=2)
    style.position_axis(axf, "y")
    axf.set_ylim(-0.06, 1.14)
    axf.set_ylabel("Feedback filter position")
    for k, c in (("supervised", style.SL), ("RL", style.RL)):
        axg.axhline(B["reference"]["input_gain"][k]["median"], color=c, lw=0.8, alpha=0.5, zorder=0)
    axg.set_ylim(0, 1.6)
    axg.set_ylabel("Sensory input gain")
    axg.text(1.02, B["reference"]["input_gain"]["RL"]["median"], "RL set", color=style.RL, transform=axg.get_yaxis_transform(),
             va="center", ha="left", fontsize=style.FONT - 1)
    axg.text(1.02, B["reference"]["input_gain"]["supervised"]["median"], "supervised set", color=style.SL,
             transform=axg.get_yaxis_transform(), va="center", ha="left", fontsize=style.FONT - 1)


def _fmt_kl(v):
    return f"{v:.3f}" if v >= 0.01 else f"{v:.4f}"


def draw_c(ax, C):
    nR, nC = len(C["rows"]), len(C_COLS)
    ax.set_xlim(-0.5, nC - 0.5)
    ax.set_ylim(nR - 0.5, -2.5)
    for i, r in enumerate(C["rows"]):
        ax.axhline(i, color=style.LIGHT, lw=0.4, zorder=0)
        for j, s in enumerate(r["steps"]):
            frac = max(s["move_as_fraction_of_gap"], 0.0)
            fmt = "{:.2f}"
            txt = fmt.format(round(s["from"], 2) + 0.0) + " → " + fmt.format(round(s["to"], 2) + 0.0)
            if j == r["largest"]:
                ax.scatter(j, i, s=30 + 220 * min(frac, 1.0), color=style.NEUTRAL, zorder=3, lw=0)
                ax.annotate(txt, (j, i), xytext=(4 + 0.5 * np.sqrt(30 + 220 * min(frac, 1.0)), 0), textcoords="offset points",
                            ha="left", va="center", fontsize=style.FONT - 1, color="black")
            elif j in r["secondary"]:
                ax.scatter(j, i, s=30 + 220 * min(frac, 1.0), facecolor="white", edgecolor=style.NEUTRAL,
                           lw=0.9, zorder=3)
                ax.annotate(txt, (j, i), xytext=(4 + 0.5 * np.sqrt(30 + 220 * min(frac, 1.0)), 0), textcoords="offset points",
                            ha="left", va="center", fontsize=style.FONT - 1.5, color=style.NEUTRAL)
            else:
                ax.scatter(j, i, s=3, color=style.LIGHT, zorder=2, lw=0)
    ax.set_yticks(range(nR))
    ax.set_yticklabels([r["row"] for r in C["rows"]])
    ax.set_xticks([])
    for j, lab in enumerate(C_COLS):
        ax.text(j, -0.65, lab, ha="center", va="bottom", fontsize=style.FONT - 0.5)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    # brackets above the column labels
    for a, b, lab in ((0, 3, "ingredients with a biological counterpart"), (4, 5, "specific to PPO")):
        yb = -1.95
        ax.plot([a - 0.42, a - 0.42, b + 0.42, b + 0.42], [yb + 0.15, yb, yb, yb + 0.15], color="black", lw=0.7,
                clip_on=False)
        ax.text((a + b) / 2, yb - 0.1, lab, ha="center", va="bottom", fontsize=style.FONT, clip_on=False)


def main():
    style.apply()
    A, B, C = panel_a_data(), panel_b_data(), panel_c_data()

    fig = plt.figure(figsize=(style.FULL_WIDTH, 7.6))
    gs = GridSpec(3, 1, figure=fig, height_ratios=[1.0, 1.0, 1.35], hspace=0.62)
    gA = gs[0].subgridspec(1, 2, width_ratios=[1.45, 1.0], wspace=0.35)
    axA, axAg = fig.add_subplot(gA[0]), fig.add_subplot(gA[1])
    gB = gs[1].subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.42)
    axBf, axBg = fig.add_subplot(gB[0]), fig.add_subplot(gB[1])
    axC = fig.add_subplot(gs[2])

    draw_a(axA, axAg, A)
    # legend for A
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=style.METRIC_COLOR[sk], marker=style.METRIC_MARKER[sk],
                lw=1.6 if s else 0.8, ms=5 if s else 3.5, alpha=1 if s else 0.55)
         for sk, _, s in A_METRICS]
    axA.legend(h, [style.LABEL[sk] for sk, _, _ in A_METRICS], loc="lower right", handlelength=2.2,
               borderaxespad=0.2)

    draw_b(axBf, axBg, B)
    hb = [Line2D([], [], color=style.NEUTRAL, marker="o", ls="none", ms=7, mew=1.0,
                 **fill_kw(L["fill"], style.NEUTRAL)) for L in B_LEARNERS]
    pf, pg = axBf.get_position(), axBg.get_position()
    fig.legend(hb, [L["label"] for L in B_LEARNERS], loc="lower center", ncol=len(B_LEARNERS),
               bbox_to_anchor=((pf.x0 + pg.x1) / 2, pf.y1 + 0.012), borderaxespad=0, handletextpad=0.3,
               columnspacing=1.6)

    draw_c(axC, C)

    for ax, letter in ((axA, "A"), (axBf, "B"), (axC, "C")):
        style.panel_label(ax, letter, dx=-0.16 if ax is not axC else -0.2)
    out = style.save(fig, "fig4")

    numbers = {"figure": "fig4", "task": "task 2 (random reaches after Codol et al.), two-joint six-muscle arm, "
               "GRU-64, project starting weights, 16 networks per model set (seeds 0-15)",
               "reference_sets": {"supervised": "codol-sl (supervised, no action noise)",
                                  "RL": "codol (PPO, clipping limit 0.1, own action noise, 6e9 env steps)"},
               "plotted_scale": "positions rescaled as in fig3: (pos - pos_supervised_set) / (pos_RL_set - "
                                "pos_supervised_set), supervised set = codol-sl, RL set = codol; 'position' and "
                                "'ci95' are rescaled, 'position_raw' and 'ci95_raw' are the values in the result files",
               "position_definition": "raw pos = d_S / (d_S + d_R): median distance to the 16 codol-sl networks over "
                                      "that plus the median distance to the 16 codol networks (pairs of different "
                                      "seeds); the reference sets themselves are not at 0 and 1",
               "input_gain_definition": "hold_B_norm: how strongly the network state responds to its sensory "
                                        "input while holding still (no 0-1 position is defined; raw value)",
               "panel_A": A, "panel_B": B, "panel_C": C}
    (HERE / "fig4_numbers.json").write_text(json.dumps(numbers, indent=1))
    print("wrote", out, HERE / "fig4_numbers.json")


if __name__ == "__main__":
    main()
