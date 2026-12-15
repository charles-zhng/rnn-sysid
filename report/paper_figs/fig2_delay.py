"""Draft Figure 2 with a sensory delay (experiment 55) in place of arm mass, task 2 only.

Plots only, from saved files:
  results/motornet/exp55/summary.json        (scripts/exp55_delay.py analyze)
  results/motornet/codol/percent_project.json (report/codol_percent.py; Figure 2A's task 2 numbers, 32 networks)

A: percent of networks assigned to the correct learner by their nearest other network (same starting weights excluded),
   at each delay: 0 ms = Figure 2A (16 RL + 16 supervised, seeds 0-15), 30 and 60 ms = the 16 networks trained and
   recorded with that delay (8 + 8).
B: each delayed network against a model set of no-delay networks of both learners (seeds 0-7) plus the other learner's
   networks at 30 and 60 ms; supervised test networks are correct if the nearest is supervised 0 ms, RL test networks
   if it is RL 0 ms; 8 per group.
Writes fig2_delay.{png,pdf} and fig2_delay_numbers.json next to this file.
    python report/paper_figs/fig2_delay.py [--summary RESULTS_JSON] [--name OUTPUT_STEM] [--b-note TEXT] [--delays 30,60]
(defaults: the first run's summary, fig2_delay). The first run's figure is kept as fig2_delay_r1.*.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style  # noqa: E402

ROOT = HERE.parents[1]
F_EXP55 = "results/motornet/exp55/summary.json"
F_T2 = "results/motornet/codol/percent_project.json"
T2_KEY = {"filter": "fb_filter", "push": "push", "activity": "geometry", "dsa": "DSA"}
DELAYS_MS = [30, 60]


def load(rel):
    return json.loads((ROOT / rel).read_text())


def entry(k, n, source, **extra):
    p, lo, hi = style.percent_with_ci(k, n)
    return dict(k=k, n=n, percent=round(p, 2), ci95=[round(p - lo, 2), round(p + hi, 2)], source=source, **extra)


def panel_a(ax, d55, numbers):
    t2 = load(F_T2)["rl_vs_sl"]
    x = np.arange(1 + len(DELAYS_MS))
    off = np.linspace(-0.18, 0.18, len(style.CORE))
    numbers["A"] = {}
    for dx, m in zip(off, style.CORE):
        c = style.METRIC_COLOR[m]
        pts = [(int(t2[T2_KEY[m]]["correct"]), int(t2[T2_KEY[m]]["n"]), F_T2)]
        for d in DELAYS_MS:
            a = d55[m]["test1"][f"{d} ms"]["all"]
            pts.append((int(a["correct"]), int(a["n"]), F_EXP55))
        for xi, (k, n, src) in zip(x, pts):
            p, lo, hi = style.percent_with_ci(k, n)
            ax.errorbar(xi + dx, p, yerr=[[lo], [hi]], fmt=style.METRIC_MARKER[m], color=c, mfc=c, mec=c, ms=4.0,
                        mew=1.0, elinewidth=0.7, capsize=0, zorder=3, label=style.LABEL[m] if xi == 0 else None)
        numbers["A"][m] = {lab: entry(k, n, src) for lab, (k, n, src) in
                           zip(["0 ms (figure 2A, 32 networks)"] + [f"{d} ms" for d in DELAYS_MS], pts)}
    style.chance_line(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(["0 ms\n(Fig. 2A)"] + [f"{d} ms" for d in DELAYS_MS])
    ax.set_xlim(-0.5, len(x) - 0.5)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Sensory delay (training and recording)")
    ax.set_ylabel("Correct learner (%)")
    ax.set_title("Nearest network among networks\nwith the same delay", loc="left")
    ax.text(-0.45, 51.5, "random chance", ha="left", va="bottom", fontsize=style.FONT - 1.5,
            color=style.CHANCE)


def panel_b(ax, d55, numbers):
    groups = [("sl", d, i) for i, d in enumerate(DELAYS_MS)] + [("rl", d, 2.3 + i) for i, d in enumerate(DELAYS_MS)]
    off = np.linspace(-0.18, 0.18, len(style.CORE))
    ax.axvspan(-0.45, 1.45, color=style.SL, alpha=0.06, lw=0, zorder=0)
    ax.axvspan(1.85, 3.75, color=style.RL, alpha=0.06, lw=0, zorder=0)
    rl_d = " + ".join(f"RL {d} ms" for d in DELAYS_MS)
    sl_d = " + ".join(f"SL {d} ms" for d in DELAYS_MS)
    numbers["B"] = {"source": F_EXP55, "rule": f"supervised test networks (test 'A'): candidates SL 0 ms + RL 0 ms + "
                    f"{rl_d}, correct if nearest is SL 0 ms; RL test networks (test 'mirror'): candidates "
                    f"RL 0 ms + SL 0 ms + {sl_d}, correct if nearest is RL 0 ms; same seed excluded",
                    "pooled_leave_one_out_all_48": {m: d55[m]["B"]["all"] for m in style.CORE}}
    for dx, m in zip(off, style.CORE):
        c = style.METRIC_COLOR[m]
        for g, d, x0 in groups:
            # a delay shifts the filter kernel in time, so panel B uses the delay-aligned filter when the summary has it
            mk = "filter_aligned" if m == "filter" and "filter_aligned" in d55 else m
            r = d55[mk]["A" if g == "sl" else "mirror"][f"{g.upper()} {d} ms"]
            k, n = int(r["correct"]), int(r["n"])
            p, lo, hi = style.percent_with_ci(k, n)
            ax.errorbar(x0 + dx, p, yerr=[[lo], [hi]], fmt=style.METRIC_MARKER[m], color=c, ms=4.0, mew=1.0,
                        mfc=c if g == "sl" else "white", mec=c, elinewidth=0.6, capsize=0, zorder=3)
            numbers["B"].setdefault(m, {})[f"{g} {d} ms"] = entry(k, n, F_EXP55, measure=mk,
                                                                   nearest_group_counts=r["nearest_group_counts"])
    style.chance_line(ax)
    ax.set_xticks([x0 for _, _, x0 in groups])
    ax.set_xticklabels([f"{d} ms" for d in DELAYS_MS] * 2)
    ax.set_xlim(-0.45, 3.75)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    for xc, txt, col in ((0.5, "supervised networks (filled)", style.SL), (2.8, "RL networks (open)", style.RL)):
        ax.text(xc, -0.13, txt, transform=tr, ha="center", va="top", fontsize=style.FONT, color=col)
    ax.set_title("Each delayed network against a model set of\nno-delay networks + the other learner at every "
                 "delay", loc="left")


def main():
    global F_EXP55
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=F_EXP55)
    ap.add_argument("--name", default="fig2_delay")
    ap.add_argument("--b-note", default="", help="text under panel B's title (e.g. which no-delay networks)")
    ap.add_argument("--delays", default="30,60", help="delays in ms (two), as in the summary's groups")
    a = ap.parse_args()
    F_EXP55 = a.summary
    DELAYS_MS[:] = [int(x) for x in a.delays.split(",")]
    style.apply()
    d55 = load(F_EXP55)["measures"]
    numbers = {"note": "percent = 100 k / n; ci95 = Clopper-Pearson 95 % interval in percent; each network is assigned "
                       "to the learner of its nearest network in the model set, excluding networks trained from the "
                       "same starting weights; every network trained, evaluated and recorded with its own delay; "
                       "measurements unchanged from Figure 2"}
    fig = plt.figure(figsize=(style.FULL_WIDTH, 3.1))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.15], wspace=0.22, left=0.08, right=0.98, top=0.86, bottom=0.27)
    ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    panel_a(ax_a, d55, numbers)
    panel_b(ax_b, d55, numbers)
    numbers["summary"] = F_EXP55
    if a.b_note:
        ax_b.set_title(ax_b.get_title(loc="left") + "\n" + a.b_note, loc="left")
    ax_b.set_ylabel("Correct learner (%)")
    h, lab = ax_a.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(style.CORE), bbox_to_anchor=(0.53, 0.0), handlelength=1.4,
               columnspacing=1.0)
    for ax in (ax_a, ax_b):
        style.panel_label(ax, "AB"[ax is ax_b], dx=-0.1)
    style.save(fig, a.name)
    (HERE / f"{a.name}_numbers.json").write_text(json.dumps(numbers, indent=1))
    print("wrote", HERE / f"{a.name}.png", HERE / f"{a.name}_numbers.json")


if __name__ == "__main__":
    main()
