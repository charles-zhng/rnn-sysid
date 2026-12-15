"""Figure 2: which measurements still tell RL from supervised networks when the recorded arm differs from the arm of the
model set (library).

Plots only, from saved files:
  task 1, fixed training arm      results/motornet/exp36/d_base.json      (report/analyze_exp36.py --preset d_base)
  task 1, varying training arm    results/motornet/exp36/d_varbody.json   (--preset d_varbody; RL set varbody-u300)
  task 2, training arm            results/motornet/codol/percent_project.json   (report/codol_percent.py)
  task 2, trained on own arm      results/motornet/exp53/body_vs_learner.json   (scripts/exp53_body_vs_learner.py)
  panel C                         push signatures results/motornet/codol/sig (x1 library, seeds 0-7) and
                                  results/motornet/exp53/scale2/sig (trained and recorded on x2, seeds 100-107)

Panels: A, percent assigned to the correct learner on the training arm, task 1 (fixed arm) next to task 2;
B left, task 1 test-time swap: networks trained on varying arms around x1, recorded on the test arm, compared with a
model set recorded on x1; B right, task 2 (experiment 53): networks trained on the x1.5 or x2 arm and recorded on it,
compared with a library of x1 networks of both learners plus the other learner's networks on every arm (supervised
test networks are correct if nearest is supervised x1, RL test networks if nearest is RL x1; 8 per group);
C, median hand displacement after a push for the x1 library and for networks trained and recorded on x2.
Supplementary: B left for task 1 fixed-arm networks (also a test-time swap).
Writes fig2.{png,pdf}, fig2_supp_fixed_arm.{png,pdf} and fig2_numbers.json next to this file.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style  # noqa: E402

ROOT = HERE.parents[1]
F_DBASE = "results/motornet/exp36/d_base.json"
F_DVAR = "results/motornet/exp36/d_varbody.json"
F_T2 = "results/motornet/codol/percent_project.json"
F_EXP53 = "results/motornet/exp53/body_vs_learner.json"
F_SIG_X1 = "results/motornet/codol/sig"           # library x1 signatures (seeds 0-7 used here)
F_SIG_X2 = "results/motornet/exp53/scale2/sig"    # networks trained and recorded on the x2 arm
E53_SCALES = ["1.5", "2"]
PHASES = ["start", "hold"]                        # scripts/codol_measure.py PUSH_ON order

# The four core measurements: figure key -> key in each result file.
T1_KEY = {  # report/analyze_exp36.py MEAS keys
    "filter": "feedback kernel (IV)",                       # sensory-to-EMG feedback filter, fit using pushes
    "push": "kinematic + EMG perturbation response",        # push response: hand movement + EMG
    "activity": "representational geometry",                # neural activity patterns, undisturbed reaches
    "dsa": "DSA",                                           # DSA on undisturbed activity, no inputs
}
T2_KEY = {"filter": "fb_filter", "push": "push", "activity": "geometry", "dsa": "DSA"}
T1_ARMS = ["inertia x0.75", "same", "inertia x1.5", "inertia x2"]      # exp_36 body keys, in order of the scale
SCALES = [0.75, 1.0, 1.5, 2.0]
ARM_TICKS = ["×0.75", "×1\ntraining", "×1.5", "×2"]
A_TICKS = ["Feedback\nfilter", "Push\nresponse", "Activity\npatterns", "Dynamical\nsimilarity\nanalysis (DSA)"]
ARM_XLABEL = "Test arm: mass and inertia"


def load(rel):
    return json.loads((ROOT / rel).read_text())


def kn(score):
    return int(score["correct"]), int(score["n"])


def entry(k, n, source, **extra):
    p, lo, hi = style.percent_with_ci(k, n)
    return dict(k=k, n=n, percent=round(p, 2), ci95=[round(p - lo, 2), round(p + hi, 2)], source=source, **extra)


# ------------------------------------------------------------------------------------------------ data
def task1_by_arm(rel):
    d = load(rel)["scores"]
    return {m: [kn(d[a][T1_KEY[m]]) for a in T1_ARMS] for m in style.CORE}


# ------------------------------------------------------------------------------------------------ panels
def panel_a(ax, numbers):
    t1 = load(F_DBASE)["scores"]["same"]
    t2 = load(F_T2)["rl_vs_sl"]
    numbers["A"] = {}
    x = np.arange(len(style.CORE))
    for i, m in enumerate(style.CORE):
        pts = []
        for dx, (k, n), src, filled, task in ((-0.17, kn(t1[T1_KEY[m]]), F_DBASE, False, "task 1 (fixed arm)"),
                                              (0.17, kn(t2[T2_KEY[m]]), F_T2, True, "task 2")):
            p, lo, hi = style.percent_with_ci(k, n)
            c = style.METRIC_COLOR[m]
            ax.errorbar(i + dx, p, yerr=[[lo], [hi]], fmt=style.METRIC_MARKER[m], color=c, mfc=c if filled else "white",
                        mec=c, ms=4.5, mew=1.0, lw=0.9, capsize=0, zorder=3)
            pts.append(p)
            numbers["A"].setdefault(m, {})[task] = entry(k, n, src, key=T1_KEY[m] if not filled else T2_KEY[m])
        ax.plot([i - 0.17, i + 0.17], pts, color=style.LIGHT, lw=0.8, zorder=1)
    style.chance_line(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(A_TICKS, fontsize=style.FONT - 1.5)
    ax.set_xlim(-0.6, len(style.CORE) - 0.4)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Correct learner (%)")
    ax.set_title("Training arm", loc="left")
    h = [Line2D([], [], marker="o", ls="", color="k", mfc="white", ms=4.5, label="task 1"),
         Line2D([], [], marker="o", ls="", color="k", ms=4.5, label="task 2")]
    ax.legend(handles=h, loc="lower left", ncol=2, handletextpad=0.2, columnspacing=0.8, borderaxespad=0.1)
    ax.text(len(style.CORE) - 0.45, 51.5, "random chance", ha="right", va="bottom", fontsize=style.FONT - 1.5,
            color=style.CHANCE)


def arm_lines(ax, by_arm, title, numbers_key, numbers, sources):
    """Four lines (one per measurement) of percent correct against the test arm, with 95 % interval bars."""
    x = np.arange(len(SCALES))
    off = np.linspace(-0.16, 0.16, len(style.CORE))
    ax.axvspan(0.62, 1.38, color=style.LIGHT, alpha=0.35, lw=0, zorder=0)
    numbers[numbers_key] = {}
    for dx, m in zip(off, style.CORE):
        p = np.array([100.0 * k / n for k, n in by_arm[m]])
        ci = np.array([style.percent_with_ci(k, n)[1:] for k, n in by_arm[m]]).T
        c = style.METRIC_COLOR[m]
        ax.errorbar(x + dx, p, yerr=ci, color=c, marker=style.METRIC_MARKER[m], ms=3.6, lw=1.1, elinewidth=0.6,
                    capsize=0, alpha=0.95, label=style.LABEL[m], zorder=3)
        numbers[numbers_key][m] = {arm: entry(k, n, src) for arm, (k, n), src in
                                   zip(["x0.75", "x1 (training arm)", "x1.5", "x2"], by_arm[m], sources)}
    style.chance_line(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(ARM_TICKS)
    ax.set_xlim(-0.4, len(SCALES) - 0.6)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel(ARM_XLABEL)
    ax.set_title(title, loc="left")


def task2_trained_on_arm(numbers):
    """Experiment 53: each heavier-arm network (trained and recorded on its own arm) against a library that holds
    supervised x1 and RL x1 networks plus the RL (for supervised test networks) or supervised (for RL test networks)
    networks of every heavier arm. Correct = nearest is the own learner's x1 group. Same-seed pairs excluded."""
    d = load(F_EXP53)["measures"]
    out = {}
    numbers["B_task2_trained_on_arm"] = {
        "source": F_EXP53, "key": "measures[m]['same_seed_excluded']",
        "rule": "supervised test networks (test 'A'): candidates SL x1 + RL x1 + RL x1.5 + RL x2, correct if nearest is "
                "SL x1; RL test networks (test 'mirror'): candidates RL x1 + SL x1 + SL x1.5 + SL x2, correct if nearest "
                "is RL x1; 8 networks per group, each recorded on its own training arm",
        "pooled_leave_one_out_all_48": {m: d[m]["same_seed_excluded"]["B"]["all"] for m in style.CORE}}
    for m in style.CORE:
        e = d[m]["same_seed_excluded"]
        for learner, test in (("sl", "A"), ("rl", "mirror")):
            for s in E53_SCALES:
                r = e[test][f"{learner.upper()} x{s}"]
                k, n = int(r["correct"]), int(r["n"])
                out[(m, learner, s)] = (k, n)
                numbers["B_task2_trained_on_arm"].setdefault(m, {})[f"{learner} x{s}"] = entry(
                    k, n, F_EXP53, test=test, nearest_group_counts=r["nearest_group_counts"])
    return out


def panel_b_task2(ax, counts):
    """Percent correct for networks trained on the x1.5 / x2 arm and recorded there: supervised (filled) and RL (open)."""
    groups = [("sl", s, i) for i, s in enumerate(E53_SCALES)] + [("rl", s, 2.3 + i) for i, s in enumerate(E53_SCALES)]
    off = np.linspace(-0.18, 0.18, len(style.CORE))
    ax.axvspan(-0.45, 1.45, color=style.SL, alpha=0.06, lw=0, zorder=0)
    ax.axvspan(1.85, 3.75, color=style.RL, alpha=0.06, lw=0, zorder=0)
    for dx, m in zip(off, style.CORE):
        c = style.METRIC_COLOR[m]
        for g, s, x0 in groups:
            k, n = counts[(m, g, s)]
            p, lo, hi = style.percent_with_ci(k, n)
            ax.errorbar(x0 + dx, p, yerr=[[lo], [hi]], fmt=style.METRIC_MARKER[m], color=c, ms=4.0, mew=1.0,
                        mfc=c if g == "sl" else "white", mec=c, elinewidth=0.6, capsize=0, zorder=3)
    style.chance_line(ax)
    ax.set_xticks([x0 for _, _, x0 in groups])
    ax.set_xticklabels(["\u00d71.5", "\u00d72"] * 2)
    ax.set_xlim(-0.45, 3.75)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    for xc, txt, col in ((0.5, "supervised networks (filled)", style.SL), (2.8, "RL networks (open)", style.RL)):
        ax.text(xc, -0.17, txt, transform=tr, ha="center", va="top", fontsize=style.FONT, color=col)
    ax.set_title("Task 2: each network trained and recorded on its own arm;\nlibrary = \u00d71 networks + the other "
                 "learner on every arm", loc="left")


def push_profiles(sig_path):
    """Hand displacement (cm) after a push, |pushed - unpushed| averaged over the 64 pushes of each phase, from the
    saved push-response signature (report/codol_compare.py: per push trial, hand displacement [R x 2] then command
    change [R x 6]; phases start, hold; 8 targets x 8 directions each)."""
    v = np.load(ROOT / sig_path)["push"].reshape(2 * 64, -1)
    r = v.shape[1] // 8
    h = v[:, :r * 2].reshape(2, 64, r, 2)
    return {ph: np.linalg.norm(h[p], axis=-1).mean(0) for p, ph in enumerate(PHASES)}


def panel_c(ax_s, ax_h, numbers):
    """Task 2, push response: median hand displacement after a push for the x1 library (supervised and RL, seeds 0-7)
    and for the networks trained and recorded on the x2 arm (seeds 100-107), from saved signatures only."""
    groups = load(F_EXP53)["groups"]
    sets = [("SL x1", F_SIG_X1, style.SL, "-"), ("RL x1", F_SIG_X1, style.RL, "-"),
            ("SL x2", F_SIG_X2, style.SL, (0, (2.5, 1.5))), ("RL x2", F_SIG_X2, style.RL, (0, (2.5, 1.5)))]
    e = load(F_EXP53)["measures"]["push"]["same_seed_excluded"]
    numbers["C"] = {"sources": [F_SIG_X1, F_SIG_X2, F_EXP53],
                    "quantity": "hand displacement (cm) after a 10 N, 50 ms push, |pushed - unpushed|, mean over 8 "
                                "targets x 8 push directions, median over the 8 networks of each group; the "
                                "displacement part of the push-response signature of report/codol_compare.py, each "
                                "network on its own training arm",
                    "push_x2_supervised_nearest_group_counts": e["A"]["SL x2"]["nearest_group_counts"],
                    "push_x2_rl_nearest_group_counts": e["mirror"]["RL x2"]["nearest_group_counts"]}
    prof = {g: [push_profiles(f"{d}/{r}.npz") for r in groups[g]] for g, d, _, _ in sets}
    ymax = 0.0
    for ax, ph, title in ((ax_s, "start", "Push before go cue"), (ax_h, "hold", "Push in target hold")):
        for g, _, c, ls in sets:
            v = np.median([p[ph] for p in prof[g]], 0)
            ymax = max(ymax, float(v.max()))
            ax.plot(10.0 * np.arange(len(v)), v, color=c, ls=ls, lw=1.2)
            numbers["C"].setdefault(g, {"n": len(prof[g])})[f"{ph}_hand_cm_median"] = [round(float(x), 4) for x in v]
        ax.set_title(title, loc="left", fontsize=style.FONT - 0.5)
        ax.set_xlim(0, 240)
        ax.set_xticks([0, 100, 200])
        ax.set_xlabel("Time after push (ms)")
    top = np.ceil(ymax * 1.1 / 0.5) * 0.5
    for ax in (ax_s, ax_h):
        ax.set_ylim(0, top)
        ax.set_yticks(np.arange(0, top + 1e-9, 0.5))
    ax_s.set_ylabel("Hand displacement (cm)")
    plt.setp(ax_h.get_yticklabels(), visible=False)
    h = [Line2D([], [], color="k", lw=1.2, ls="-", label="\u00d71 arm"),
         Line2D([], [], color="k", lw=1.2, ls=(0, (2.5, 1.5)), label="\u00d72 arm"),
         Line2D([], [], color=style.SL, lw=1.2, label="supervised"),
         Line2D([], [], color=style.RL, lw=1.2, label="RL")]
    ax_h.legend(handles=h, loc="upper right", fontsize=style.FONT - 1.5, handlelength=1.8, labelspacing=0.25,
                borderaxespad=0.0)


# ------------------------------------------------------------------------------------------------ figures
def main():
    style.apply()
    numbers = {"note": "percent = 100 k / n; ci95 = Clopper-Pearson 95 % interval in percent; rule: each network is "
                       "assigned to the learner of its nearest network in the model set, excluding the network "
                       "trained from the same starting weights"}
    # task 1 is not in the report: A = networks trained on heavier arms, B = push response on the x1 and x2 arms
    fig = plt.figure(figsize=(style.FULL_WIDTH, 3.3))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1], wspace=0.25, left=0.08, right=0.98, top=0.83, bottom=0.3)
    ax_a = fig.add_subplot(gs[0, 0])
    gsb = gs[0, 1].subgridspec(1, 2, wspace=0.12)
    ax_b, ax_b2 = fig.add_subplot(gsb[0, 0]), fig.add_subplot(gsb[0, 1])
    panel_b_task2(ax_a, task2_trained_on_arm(numbers))
    ax_a.set_title("Each network trained and recorded on its own arm;\nlibrary = \u00d71 networks + the other "
                   "learner on every arm", loc="left")
    ax_a.set_ylabel("Correct learner (%)")
    panel_c(ax_b, ax_b2, numbers)
    h = [Line2D([], [], marker=style.METRIC_MARKER[m], color=style.METRIC_COLOR[m], ls="", ms=4.5,
                label=style.LABEL[m]) for m in style.CORE]
    fig.legend(handles=h, loc="lower center", ncol=len(style.CORE), bbox_to_anchor=(0.53, 0.0), columnspacing=1.0)
    for ax, letter in ((ax_a, "A"), (ax_b, "B")):
        style.panel_label(ax, letter, dx=-0.1)
    style.save(fig, "fig2")

    fig, ax = plt.subplots(figsize=(style.FULL_WIDTH / 2, 3.0))
    arm_lines(ax, task1_by_arm(F_DBASE), "Task 1, fixed training arm", "supp_task1_fixed_arm", numbers, [F_DBASE] * 4)
    ax.set_ylabel("Correct learner (%)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), handlelength=1.6)
    style.save(fig, "fig2_supp_fixed_arm")
    (HERE / "fig2_numbers.json").write_text(json.dumps(numbers, indent=1))
    print("wrote", HERE / "fig2.png", HERE / "fig2_supp_fixed_arm.png", HERE / "fig2_numbers.json")


if __name__ == "__main__":
    main()
