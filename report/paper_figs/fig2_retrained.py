"""Figure 2, task 2 panels, with performance-matched networks (experiment 56). fig2.png is unchanged.

Plots only, from saved files:
  results/motornet/exp56/summary.json      (scripts/exp56_fig2_retrained.py analyze)
  push signatures: retrained x1 in results/motornet/exp55/r2/d0/sig (s100-107), retrained x2 in
  results/motornet/exp56/x2/sig (falls back to the Figure 2 x2 networks, results/motornet/exp53/scale2/sig, if the
  retrained x2 set is not there yet; the title says which).

Matched networks: RL `codol-ent4x` (Figure 2 RL recipe, entropy schedule x4), supervised `codol-u60k-sl` (Figure 2
supervised recipe, 60k updates); heavier arms `codol-m<s>-ent4x` / `codol-m<s>-u60k-sl`.
Panels: A, percent assigned to the correct learner on the training arm (open: Figure 2 networks, 16 per learner;
filled: matched networks, 16 per learner if trained, else 8); B, experiment 53's test with the model set built from
matched networks (grey bars: the Figure 2 value); C, median hand displacement after a push, matched x1 and x2 networks.
Writes fig2_retrained.{png,pdf} and fig2_retrained_numbers.json next to this file.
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
F_SUM = "results/motornet/exp56/summary.json"
SCALES = ["1.5", "2"]
PHASES = ["start", "hold"]
A_TICKS = ["Feedback\nfilter", "Push\nresponse", "Activity\npatterns", "Dynamical\nsimilarity\nanalysis (DSA)"]
FIG2_A = "Figure 2 (codol / codol-sl, seeds 0-15)"


def entry(k, n, **extra):
    p, lo, hi = style.percent_with_ci(k, n)
    return dict(k=k, n=n, percent=round(p, 2), ci95=[round(p - lo, 2), round(p + hi, 2)], **extra)


def panel_a(ax, S, numbers):
    a = S["fig2a"]
    new = "retrained, seeds 100-115" if "retrained, seeds 100-115" in a else \
        "retrained (codol-u60k-sl / codol-ent4x, seeds 100-107)"
    numbers["A"] = {"open": FIG2_A, "filled": new}
    for i, m in enumerate(style.CORE):
        pts = []
        for dx, key, filled in ((-0.17, FIG2_A, False), (0.17, new, True)):
            r = a[key]["measures"][m]
            p, lo, hi = style.percent_with_ci(r["correct"], r["n"])
            c = style.METRIC_COLOR[m]
            ax.errorbar(i + dx, p, yerr=[[lo], [hi]], fmt=style.METRIC_MARKER[m], color=c, mfc=c if filled else "white",
                        mec=c, ms=4.5, mew=1.0, lw=0.9, capsize=0, zorder=3)
            pts.append(p)
            numbers["A"].setdefault(m, {})[key] = entry(r["correct"], r["n"])
        ax.plot([i - 0.17, i + 0.17], pts, color=style.LIGHT, lw=0.8, zorder=1)
    style.chance_line(ax)
    ax.set_xticks(np.arange(len(style.CORE)))
    ax.set_xticklabels(A_TICKS, fontsize=style.FONT - 1.5)
    ax.set_xlim(-0.6, len(style.CORE) - 0.4)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Correct learner (%)")
    ax.set_title("Task 2, training arm", loc="left")
    n_new = a[new]["measures"]["filter"]["n"] // 2
    h = [Line2D([], [], marker="o", ls="", color="k", mfc="white", ms=4.5, label="Figure 2 networks (16 + 16)"),
         Line2D([], [], marker="o", ls="", color="k", ms=4.5, label=f"matched networks ({n_new} + {n_new})")]
    ax.legend(handles=h, loc="lower left", ncol=1, handletextpad=0.2, borderaxespad=0.1)
    ax.text(len(style.CORE) - 0.45, 51.5, "random chance", ha="right", va="bottom", fontsize=style.FONT - 1.5,
            color=style.CHANCE)


def panel_b(ax, S, numbers):
    b = S["fig2b"]
    key = "all groups retrained" if "all groups retrained" in b else "x1 retrained, x1.5 / x2 original"
    ref = b["original (Figure 2B)"]["measures"]
    numbers["B"] = {"variant": key, "groups": b[key]["groups"]}
    groups = [("sl", s, i) for i, s in enumerate(SCALES)] + [("rl", s, 2.3 + i) for i, s in enumerate(SCALES)]
    off = np.linspace(-0.18, 0.18, len(style.CORE))
    ax.axvspan(-0.45, 1.45, color=style.SL, alpha=0.06, lw=0, zorder=0)
    ax.axvspan(1.85, 3.75, color=style.RL, alpha=0.06, lw=0, zorder=0)
    for dx, m in zip(off, style.CORE):
        c = style.METRIC_COLOR[m]
        for g, s, x0 in groups:
            t = "A" if g == "sl" else "mirror"
            gn = f"{g.upper()} x{s}"
            r, r0 = b[key]["measures"][m][t][gn], ref[m][t][gn]
            p, lo, hi = style.percent_with_ci(r["correct"], r["n"])
            p0 = 100 * r0["correct"] / r0["n"]
            ax.plot([x0 + dx - 0.03, x0 + dx + 0.03], [p0, p0], color="0.45", lw=2.2, zorder=2,
                    solid_capstyle="butt")
            ax.errorbar(x0 + dx, p, yerr=[[lo], [hi]], fmt=style.METRIC_MARKER[m], color=c, ms=4.0, mew=1.0,
                        mfc=c if g == "sl" else "white", mec=c, elinewidth=0.6, capsize=0, zorder=3)
            numbers["B"].setdefault(m, {})[gn] = dict(
                matched=entry(r["correct"], r["n"], nearest_group_counts=r["nearest_group_counts"]),
                figure2=entry(r0["correct"], r0["n"], nearest_group_counts=r0["nearest_group_counts"]))
    style.chance_line(ax)
    ax.set_xticks([x0 for _, _, x0 in groups])
    ax.set_xticklabels(["×1.5", "×2"] * 2)
    ax.set_xlim(-0.45, 3.75)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Correct learner (%)")
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    for xc, txt, col in ((0.5, "supervised networks (filled)", style.SL), (2.8, "RL networks (open)", style.RL)):
        ax.text(xc, -0.17, txt, transform=tr, ha="center", va="top", fontsize=style.FONT, color=col)
    heavy = "matched" if key == "all groups retrained" else "Figure 2"
    ax.set_title(f"Task 2, each network trained and recorded on its own arm; model set = matched ×1 networks\n"
                 f"+ the other learner on every arm (×1.5, ×2: {heavy} networks)", loc="left")
    return heavy


def push_profiles(path):
    v = np.load(path)["push"].reshape(2 * 64, -1)
    r = v.shape[1] // 8
    h = v[:, :r * 2].reshape(2, 64, r, 2)
    return {ph: np.linalg.norm(h[p], axis=-1).mean(0) for p, ph in enumerate(PHASES)}


def sig_path(run):
    for d in ("results/motornet/exp55/r2/d0/sig", "results/motornet/exp56/x1/sig", "results/motornet/exp56/x2/sig",
              "results/motornet/exp53/scale2/sig"):
        p = ROOT / d / f"{run}.npz"
        if p.exists():
            return p
    raise FileNotFoundError(run)


def panel_c(ax_s, ax_h, S, numbers):
    rn = lambda c, s: f"2link_muscle_mn__gru64__{c}__s{s}"  # noqa: E731
    seeds = range(100, 108)
    new2 = all((ROOT / "results/motornet/exp56/x2/sig" / f"{rn(c, s)}.npz").exists()
               for c in ("codol-m2-ent4x", "codol-m2-u60k-sl") for s in seeds)
    c2 = ("codol-m2-u60k-sl", "codol-m2-ent4x") if new2 else ("codol-m2-sl", "codol-m2")
    sets = [("SL x1", "codol-u60k-sl", style.SL, "-"), ("RL x1", "codol-ent4x", style.RL, "-"),
            ("SL x2", c2[0], style.SL, (0, (2.5, 1.5))), ("RL x2", c2[1], style.RL, (0, (2.5, 1.5)))]
    numbers["C"] = {"cells": {g: c for g, c, _, _ in sets}, "seeds": list(seeds),
                    "quantity": "hand displacement (cm) after a 10 N, 50 ms push, |pushed - unpushed|, mean over 8 "
                                "targets x 8 push directions, median over the 8 networks of each group"}
    ymax = 0.0
    for ax, ph, title in ((ax_s, "start", "Push before go cue"), (ax_h, "hold", "Push in target hold")):
        for g, c, col, ls in sets:
            v = np.median([push_profiles(sig_path(rn(c, s)))[ph] for s in seeds], 0)
            ymax = max(ymax, float(v.max()))
            ax.plot(10.0 * np.arange(len(v)), v, color=col, ls=ls, lw=1.2)
            numbers["C"].setdefault(g, {})[f"{ph}_hand_cm_median"] = [round(float(x), 4) for x in v]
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
    h = [Line2D([], [], color="k", lw=1.2, ls="-", label="×1 arm"),
         Line2D([], [], color="k", lw=1.2, ls=(0, (2.5, 1.5)), label="×2 arm" + ("" if new2 else " (Fig. 2)")),
         Line2D([], [], color=style.SL, lw=1.2, label="supervised"),
         Line2D([], [], color=style.RL, lw=1.2, label="RL")]
    ax_h.legend(handles=h, loc="upper right", fontsize=style.FONT - 1.5, handlelength=1.8, labelspacing=0.25,
                borderaxespad=0.0)


def main():
    style.apply()
    S = json.loads((ROOT / F_SUM).read_text())
    numbers = {"source": F_SUM, "note": "percent = 100 k / n; ci95 = Clopper-Pearson 95 % interval in percent; each "
               "network is assigned to the learner of its nearest network in the model set, excluding networks "
               "trained from the same starting weights"}
    fig = plt.figure(figsize=(style.FULL_WIDTH, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.08], width_ratios=[1, 1], hspace=0.62, wspace=0.28,
                          left=0.08, right=0.98, top=0.95, bottom=0.17)
    ax_a = fig.add_subplot(gs[0, 0])
    gsc = gs[0, 1].subgridspec(1, 2, wspace=0.12)
    ax_c, ax_c2 = fig.add_subplot(gsc[0, 0]), fig.add_subplot(gsc[0, 1])
    ax_b = fig.add_subplot(gs[1, :])
    panel_a(ax_a, S, numbers)
    panel_c(ax_c, ax_c2, S, numbers)
    panel_b(ax_b, S, numbers)
    h = [Line2D([], [], color=style.METRIC_COLOR[m], marker=style.METRIC_MARKER[m], ls="", ms=4, label=style.LABEL[m])
         for m in style.CORE] + [Line2D([], [], color="0.45", lw=2.2, label="B: Figure 2 value")]
    fig.legend(handles=h, loc="lower center", ncol=len(h), bbox_to_anchor=(0.53, 0.0), handlelength=1.4,
               columnspacing=1.0)
    for ax, letter in ((ax_a, "A"), (ax_c, "C"), (ax_b, "B")):
        style.panel_label(ax, letter, dx=-0.1 if ax is not ax_b else -0.045, dy=1.04 if ax is not ax_b else 1.13)
    style.save(fig, "fig2_retrained")
    (HERE / "fig2_retrained_numbers.json").write_text(json.dumps(numbers, indent=1))
    print("wrote", HERE / "fig2_retrained.png", HERE / "fig2_retrained_numbers.json")


if __name__ == "__main__":
    main()
