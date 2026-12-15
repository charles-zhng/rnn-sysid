"""exp_49 figure: which samples PPO's ratio clipping acts on (results/motornet/exp49/summary.json).

a  clipped fraction in each trial phase divided by the clipped fraction over all samples, at four points of training,
   for clipping limits 0.3 / 0.1 / 0.03 (cells codol-fs0.2-clip0.3, codol-fs0.2, codol-fs0.2-clip0.03-12e9).
   Points: mean over 4 seeds; bars: SD over seeds.
b  clipped fraction against the size of the action-noise draw |z| (in units of the noise SD), all phases.
c  clipped fraction against the hand-to-target distance during the hold at the target, at 50 % and 97 % of training.
   b: each seed's values averaged over the four training points; c: over the two points; mean over seeds, bars = SD
   over seeds; bins holding fewer than 1e6 samples (all seeds, points, updates, epochs) are not drawn.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
S = json.loads((ROOT / "results/motornet/exp49/summary.json").read_text())
MAIN = [("codol-fs0.2-clip0.3", "0.3"), ("codol-fs0.2", "0.1"), ("codol-fs0.2-clip0.03-12e9", "0.03")]
LIMIT_COL = {"0.3": "#b0b0b0", "0.1": "#6d6d6d", "0.03": "#1a1a1a"}
LIMIT_MARK = {"0.3": "o", "0.1": "s", "0.03": "^"}
PHASE_COL = ["#7b4ea3", "#c2185b", "#00796b"]
PHASE_LABEL = ["Hold before go cue", "Reach", "Hold at target"]
POINTS = ("start", "quarter", "half", "end")
POINT_LABEL = ["3 %", "23 %", "50 %", "97 %"]


def seeds(cell, p, key):
    return np.asarray([[np.nan if v is None else v for v in np.atleast_1d(r)]
                       for r in S["summary"][cell][p][key]["per_seed"]], float)


def pooled(cell, key, phase=None, points=POINTS):
    """[seed, bin]: per-seed mean over the training points (nan-aware)."""
    arr = []
    for p in points:
        x = np.asarray(S["summary"][cell][p][key]["per_seed"], dtype=object)
        x = np.array([[np.nan if v is None else v for v in (row[phase] if phase is not None else row)] for row in x],
                     float)
        arr.append(x)
    with np.errstate(all="ignore"):
        return np.nanmean(np.stack(arr), 0)


def counts(cell, key, phase=None, points=POINTS):
    c = [np.asarray(S["summary"][cell][p][key]) for p in points]
    c = np.sum(c, 0)
    return c[phase] if phase is not None else c


def centers(edges, last_width):
    e = [np.nan if v is None else v for v in edges]
    e[-1] = e[-2] + last_width
    e = np.asarray(e, float)
    return 0.5 * (e[:-1] + e[1:])


style.apply()
fig, axes = plt.subplots(1, 3, figsize=(style.FULL_WIDTH, 2.4), gridspec_kw={"width_ratios": [1.25, 1, 1]})

ax = axes[0]
xs = np.arange(len(POINTS))
for j, (cell, lab) in enumerate(MAIN):
    rel = np.stack([seeds(cell, p, "by_phase") / seeds(cell, p, "overall") for p in POINTS])   # [point, seed, phase]
    for k in range(3):
        off = (j - 1) * 0.09
        ax.errorbar(xs + off, rel[:, :, k].mean(1), yerr=rel[:, :, k].std(1, ddof=1), color=PHASE_COL[k],
                    marker=LIMIT_MARK[lab], ms=3.2, lw=0.9, elinewidth=0.6, capsize=1.2,
                    mfc=PHASE_COL[k] if lab == "0.1" else "white", ls="-" if lab == "0.1" else (0, (2, 1.5)))
ax.axhline(1.0, color=style.LIGHT, lw=0.8, zorder=0)
ax.set_yscale("log")
ax.set_yticks([0.5, 1, 2, 4])
ax.set_yticklabels(["0.5", "1", "2", "4"])
ax.set_xticks(xs)
ax.set_xticklabels(POINT_LABEL)
ax.set_xlabel("Point in training")
ax.set_ylabel("Clipped fraction in phase /\nclipped fraction overall")
h_phase = [plt.Line2D([], [], color=c, lw=1.2, label=l) for c, l in zip(PHASE_COL, PHASE_LABEL)]
h_lim = [plt.Line2D([], [], color="k", marker=LIMIT_MARK[l], ls="none", ms=3.2,
                    mfc="k" if l == "0.1" else "white", label=f"limit {l}") for _, l in MAIN]
leg = ax.legend(handles=h_phase, loc="upper right", fontsize=6.5, handlelength=1.2)
ax.add_artist(leg)
ax.legend(handles=h_lim, loc="lower center", fontsize=6.5, handletextpad=0.2, ncol=3, columnspacing=0.8)
ax.set_ylim(0.3, 12)
style.panel_label(ax, "A", dx=-0.25)

for ax, key, phase, var, last_w, xl, letter, logx, pts in (
        (axes[1], "by_noise", None, "noise", 1.0, "Action-noise draw |z| (noise SD)", "B", False, POINTS),
        (axes[2], "by_err_objective_phase", 2, "err_objective", 0.2, "Hand to target (mm)", "C", False,
         ("half", "end"))):
    xc = centers(S["description"]["bins"][var], last_w)
    ckey = "count_noise" if phase is None else "count_err_objective_phase"
    for cell, lab in MAIN:
        x = 100 * pooled(cell, key, phase, pts)
        ok = counts(cell, ckey, phase, pts) >= 1e6
        with np.errstate(all="ignore"):
            m, sd = np.nanmean(x, 0), np.nanstd(x, 0, ddof=1)
        xpos = xc if phase is None else np.arange(len(xc))      # c: one position per distance bin
        ax.errorbar(xpos[ok], m[ok], yerr=sd[ok], color=LIMIT_COL[lab], marker=LIMIT_MARK[lab], ms=3, lw=1,
                    capsize=1.2, elinewidth=0.6, label=f"limit {lab}")
    ax.set_xlabel(xl)
    ax.set_ylabel("Samples clipped (%)")
    if logx:
        ax.set_xscale("log")
    ax.set_ylim(bottom=0)
    style.panel_label(ax, letter, dx=-0.2)
axes[1].legend(loc="upper left")
edges = [1000 * e for e in S["description"]["bins"]["err_objective"][:4]]
axes[2].set_xticks(range(3))
axes[2].set_xticklabels([f"{edges[i]:g}-{edges[i + 1]:g}" for i in range(3)])
axes[2].set_xlim(-0.4, 2.4)
axes[2].set_ylim(0, 27)
axes[2].text(0.03, 0.97, "Hold at target,\n50 % and 97 % of training", transform=axes[2].transAxes, va="top",
             fontsize=6.5)
fig.tight_layout(w_pad=1.2)
print(style.save(fig, "fig4_clipping_where"))
