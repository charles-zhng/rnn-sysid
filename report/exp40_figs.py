"""exp_40 figures from results/motornet/exp40/compare.json (report/exp40_compare.py).

  part1: test episode reward and median distance to the standard supervised set (in within-set median units) against
         the penalty weight lam, from random weights (circles) and from the trained network (squares)
  part2: per measure, distance to the supervised set (x) against distance to the RL set (y), both in units of the
         within-supervised median; arrows from each starting network to where continued training took it

    python report/exp40_figs.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "report"))
import codol_compare as cc        # noqa: E402

D = json.loads((ROOT / "results/motornet/exp40/compare.json").read_text())
REF, RUNS = D["ref"], D["runs"]
FIG = ROOT / "report/exp36_figs"
C_SL, C_RL = cc.SET_COLOR["sl"], cc.SET_COLOR["rl"]
LAM0 = 3e-4                                    # x position of lam = 0 on the log axis
SHORT = {m: t.split("\n")[0].rstrip(":") for m, (t, _) in cc.MEASURES.items()}


def plain_log(ax, axes="xy"):
    """log axis with plain-number tick labels"""
    from matplotlib.ticker import FormatStrFormatter, LogLocator, NullFormatter
    for a in axes:
        axis = ax.xaxis if a == "x" else ax.yaxis
        axis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
        axis.set_major_formatter(FormatStrFormatter("%g"))
        axis.set_minor_formatter(NullFormatter())


def cell(run):
    return run.split("__")[2]


def lam_of(run):
    m = re.search(r"codol-x40([rt])-lam([0-9.e-]+)-sl__s\d+$", run)
    return (m.group(1), float(m.group(2))) if m else (None, None)


def part1():
    import matplotlib.pyplot as plt
    cc.style()
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.4))
    rng = np.random.default_rng(0)
    for k, (start, mk, col) in enumerate((("r", "o", "0.15"), ("t", "s", "#2ca02c"))):
        pts = [(lam_of(r)[1], r) for r in RUNS if lam_of(r)[0] == start]
        for ax_i, ax in enumerate(axes.flat):
            for lam, r in pts:
                x = (lam if lam > 0 else LAM0) * np.exp(rng.uniform(-0.12, 0.12) + (0.15 if start == "t" else -0.15))
                if ax_i == 0:
                    y = RUNS[r].get("episode_reward", np.nan)
                    y = max(y, -3.0)
                else:
                    m = list(cc.MEASURES)[ax_i - 1]
                    y = RUNS[r][m]["to_sl"] / REF[m]["unit"]
                ax.plot(x, y, mk, ms=3.5, mfc="none" if start == "t" else col, mec=col, mew=0.8)
    ax = axes.flat[0]
    ax.axhspan(-2.23, -2.17, color=C_SL, alpha=0.2, lw=0)
    ax.axhline(-2.30, color=C_SL, ls=":", lw=0.8)
    ax.set_ylabel("test episode reward (clipped at -3)")
    ax.set_title("task performance\n(band: standard supervised range; dotted: -2.30)", fontsize=7.5)
    for ax, m in zip(axes.flat[1:], cc.MEASURES):
        ax.axhline(REF[m]["spread_max"] / REF[m]["unit"], color=C_SL, ls="--", lw=0.8)
        ax.axhline(REF[m]["rl_to_sl"] / REF[m]["unit"], color=C_RL, ls=":", lw=0.9)
        ctl = [RUNS[r][m]["to_sl"] / REF[m]["unit"] for r in RUNS if lam_of(r) == ("t", 0.0)]
        if ctl:
            ax.axhline(max(ctl), color="#2ca02c", ls="--", lw=0.8)
        ax.set_title(SHORT[m] + "\nmedian distance to standard supervised", fontsize=7.5)
        ax.set_ylabel("within-supervised median units", fontsize=7)
        ax.set_yscale("log")
        plain_log(ax, "y")
    for ax in axes.flat:
        ax.set_xscale("log")
        ticks = [LAM0, 1e-3, 1e-2, 1e-1, 1]
        ax.set_xticks(ticks, ["0", "0.001", "0.01", "0.1", "1"])
        ax.set_xlabel("penalty weight λ", fontsize=7)
    fig.suptitle("Part 1. Supervised training with the similarity penalty (task 2, GRU-64). Filled circles: from random "
                 "weights; open squares: from the trained standard network.\nBlue dashed: largest median distance of a "
                 "standard supervised network to the others (edge of the standard spread); red dotted: median RL to "
                 "supervised distance.\nGreen dashed: largest value among the λ = 0 restarts from the trained network (restart control).", fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"exp40_part1.{ext}", dpi=200, bbox_inches="tight")
    print("wrote", FIG / "exp40_part1.png")


def part2():
    import matplotlib.pyplot as plt
    cc.style()
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.6))
    for ax, m in zip(axes.flat, cc.MEASURES):
        u = REF[m]["unit"]
        ax.plot(np.array(REF[m]["own_sl"]) / u, np.array(REF[m]["sl_own_to_rl"]) / u, "o", ms=3, color=C_SL,
                alpha=0.6, mew=0, label="standard supervised")
        ax.plot(np.array(REF[m]["rl_own_to_sl"]) / u, np.array(REF[m]["rl_own_to_rl"]) / u, "o", ms=3, color=C_RL,
                alpha=0.6, mew=0, label="standard RL")
        for r, x in RUNS.items():
            src = x.get("source")
            if src is None or "x40" not in r or lam_of(r)[0] == "t" or x["seed"] > 3:
                continue                            # seeds 0-3: those continued with both learners
            p1 = (x[m]["to_sl"] / u, x[m]["to_rl"] / u)
            if src in RUNS:
                p0 = (RUNS[src][m]["to_sl"] / u, RUNS[src][m]["to_rl"] / u)
            else:                                   # a standard supervised network
                s = x["seed"]
                p0 = (REF[m]["own_sl"][s] / u, REF[m]["sl_own_to_rl"][s] / u)
            rl = "_x40w-" in r
            col = C_RL if rl else C_SL
            ax.annotate("", p1, p0, arrowprops=dict(arrowstyle="->", color=col, lw=0.7,
                                                    ls="-" if src in RUNS else "--"))
            if src in RUNS:
                ax.plot(*p0, "x", color="k", ms=4, mew=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        plain_log(ax)
        ax.set_title(SHORT[m], fontsize=7.5)
        ax.set_xlabel("median distance to supervised set", fontsize=7)
        ax.set_ylabel("median distance to RL set", fontsize=7)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0, 0.5, "units: within-supervised median distance\n\nblue / red dots: standard networks\n"
                       "black x: penalized network (penalty then removed)\nsolid blue arrow: continued with supervised "
                       "training\nsolid red arrow: continued with PPO\ndashed red arrow: standard supervised network\n"
                       "continued with PPO (control)", fontsize=7, va="center")
    fig.suptitle("Part 2. Where continued training takes each network once the penalty is removed (trained-start alternatives "
                 "at λ = 0.003 and 0.01, seeds 0-3)", fontsize=8.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"exp40_part2.{ext}", dpi=200, bbox_inches="tight")
    print("wrote", FIG / "exp40_part2.png")


if __name__ == "__main__":
    part1()
    if any("_x40w-" in r or "x40ret" in r for r in RUNS):
        part2()
