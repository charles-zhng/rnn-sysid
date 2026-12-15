"""Task 2 in task 1's percent-correct form, and three figures that put the two tasks side by side.

Reads only saved outputs, no recordings:
  task 2: results/motornet/codol/distances_<init>.npz and compare_<init>.json (report/codol_compare.py)
  task 1: results/motornet/exp36/{d_base,noise_rl_or_sl,noise_distances}.json (analyze_exp36.py, exp36_noise_distances.py)

Assignment rule (analyze_exp36.nearest / score): each test network is assigned to the group of its nearest candidate
network; candidates with the test network's seed (itself and the network of the other learner trained from the same
starting weights) are excluded; 95 % Clopper-Pearson interval on the count.
  RL against supervised: test = all 32 networks of `codol` and `codol-sl` (or their -pinit sets), candidates = the
    same 32. Percent assigned to their own learner; chance 50 %.
  Noise: test = the 16 supervised networks trained under noise X, candidates = RL + plain supervised (32). Percent
    assigned to RL.
Task 2 has one recording per network for each measure (noise-based measures: force-noise recording 0), so test and
candidate signatures come from the same recording; task 1 used a second recording for the test network.
The npz stores each unordered pair once; distances are treated as symmetric.

Writes results/motornet/codol/percent_<init>.json and report/exp36_figs/
  tasks_rl_vs_sl_<init>, tasks_noise_to_rl_<init>, tasks_within_between_<init> (.png, .pdf).
    python report/codol_percent.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "report"))
import analyze_exp36 as a36  # noqa: E402

RES2 = ROOT / "results/motornet/codol"
RES1 = ROOT / "results/motornet/exp36"
FIGS = ROOT / "report/exp36_figs"
LEVELS = (0.2, 0.4, 0.7)
SEEDS = list(range(16))

# Order: measures with pushes or force noise first, unperturbed activity last. Same slot = same kind of measure.
T2 = {  # codol_compare key -> label
    "push": "push response\n(hand +\ncommands)",
    "fb_filter": "feedback filter,\nsensory to\ncommands\n(force noise)",
    "inputdsa_irf": "InputDSA:\nneural response\nto sensory input\n(force noise)",
    "inputdsa_A": "InputDSA:\nneural dynamics\nwith sensory input\n(force noise)",
    "avg_reach": "average reach\n(hand +\ncommands)",
    "geometry": "neural activity\npatterns",
    "DSA": "neural\ndynamics\n(DSA)",
}
T1 = {  # analyze_exp36 MEAS key -> label
    "kinematic + EMG perturbation response": "push response\n(hand + EMG)",
    "feedback kernel (IV)": "feedback filter,\nsensory to EMG\n(pushes)",
    "InputDSA input response, with pushes": "InputDSA:\nneural response\nto sensory input\n(pushes)",
    "InputDSA, with pushes": "InputDSA:\nneural dynamics\nwith sensory input\n(pushes)",
    "trial-averaged kinematics and EMG": "average reach\n(hand + EMG)",
    "representational geometry": "neural activity\npatterns",
    "DSA": "neural\ndynamics\n(DSA)",
}
N_PERTURBED = 4  # first four measures in each list use pushes or force noise
RL_C, SL_C = "#D55E00", "#0072B2"
NOISE_C = {0.2: "#9e9ac8", 0.4: "#6a51a3", 0.7: "#3f007d"}
TASK1 = "Task 1: delayed centre-out reach (fixed body, same arm)"
PAPER_NOTE = ("\nNote, paper starting weights: not all task 2 supervised networks had plateaued (plain 10, noise 0.2: 15,"
              "\nnoise 0.4: 7, noise 0.7: 5 of 16); RL 16 of 16")


def task2_title(init):
    return f"Task 2: random reaches ({init} starting weights)"


# ------------------------------------------------------------------------------------------------ task 2 numbers
def matrices(npz, m):
    """Full 16 x 16 matrices {(ga, gb): M} from the pair lists of codol_compare.distances (same seed -> NaN)."""
    out = {}
    for key in npz.files:
        parts = key.split("|")
        if len(parts) != 3 or parts[0] != m:  # skips the retest|<measure> entries
            continue
        _, ga, gb = parts
        v, M, k = npz[key], np.full((16, 16), np.nan), 0
        for i in SEEDS:
            for j in SEEDS:
                if i == j or (ga == gb and j <= i):
                    continue
                M[i, j] = v[k]
                if ga == gb:
                    M[j, i] = v[k]
                k += 1
        assert k == len(v), key
        out[(ga, gb)] = M
    return out


def task2_scores(init):
    npz = np.load(RES2 / f"distances_{init}.npz")
    comp = json.loads((RES2 / f"compare_{init}.json").read_text())
    assert all(comp["networks"][g] == SEEDS for g in ["sl", "rl"] + [f"n{lv}" for lv in LEVELS]), comp["networks"]
    res = {"init": init, "rule": __doc__.split("Assignment rule")[1].split("Writes")[0].strip(),
           "rl_vs_sl": {}, "noise_to_rl": {str(lv): {} for lv in LEVELS}, "median_check": {}}
    for m in T2:
        M = matrices(npz, m)
        # check: medians from the rebuilt matrices equal those saved by codol_compare
        for lab, (ga, gb) in [("RL to RL", ("rl", "rl")), ("supervised to supervised", ("sl", "sl")),
                              ("RL to supervised", ("rl", "sl"))]:
            A = M[(ga, gb)]
            v = A[np.triu_indices(16, 1)] if ga == gb else A[np.isfinite(A)]
            v = v[np.isfinite(v)]
            saved = comp["summary"][m][lab]["median"]
            res["median_check"][f"{m} | {lab}"] = [float(np.median(v)), saved]
            assert np.isclose(np.median(v), saved, rtol=1e-12), (m, lab, np.median(v), saved)
        # RL against supervised, 32 networks
        full = np.block([[M[("rl", "rl")], M[("rl", "sl")]], [M[("rl", "sl")].T, M[("sl", "sl")]]])
        lab = ["rl"] * 16 + ["sl"] * 16
        r = a36.score(full, lab, lab, SEEDS * 2, SEEDS * 2)
        r["nearest"] = [f"{lab[j]}_s{(SEEDS * 2)[j]}" for j in r["nearest"]]
        r["test"] = [f"{g}_s{s}" for g, s in zip(lab, SEEDS * 2)]
        res["rl_vs_sl"][m] = r
        # noise-trained supervised -> RL or plain supervised
        for lv in LEVELS:
            Dn = np.concatenate([M[(f"n{lv}", "rl")], M[(f"n{lv}", "sl")]], 1)
            r = a36.score(Dn, ["sl"] * 16, lab, SEEDS, SEEDS * 2, assigned_to="rl")
            r["nearest"] = [f"{lab[j]}_s{(SEEDS * 2)[j]}" for j in r["nearest"]]
            res["noise_to_rl"][str(lv)][m] = r
    res["distances_median"] = {m: {k: v["median"] for k, v in comp["summary"][m].items()} for m in T2}
    return res


# ------------------------------------------------------------------------------------------------ figures
def style():
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                                "pdf.fonttype": 42})


def pct_panel(ax, labels, series, title, ylab):
    """series: list of (legend, color, [score dicts]) drawn side by side at each measure."""
    x = np.arange(len(labels))
    w = 0.22 if len(series) > 1 else 0
    for k, (leg, col, scores) in enumerate(series):
        dx = (k - (len(series) - 1) / 2) * w
        p = np.array([s["pct"] for s in scores])
        lo = np.array([s["ci95_pct"][0] for s in scores])
        hi = np.array([s["ci95_pct"][1] for s in scores])
        ax.errorbar(x + dx, p, yerr=[p - lo, hi - p], fmt="o", color=col, ms=6, lw=1.4, capsize=0, label=leg,
                    mec="k" if len(series) > 1 else col, mew=0.5)
    ax.axhline(50, color="0.45", ls="--", lw=1)
    ax.text(-0.55, 48.5, "random chance", ha="left", va="top", fontsize=8, color="0.35")
    ax.axvline(N_PERTURBED - 0.5, color="0.8", lw=0.8)
    ax.text(N_PERTURBED / 2 - 0.5, 104, "with pushes or force noise", ha="center", fontsize=8, color="0.35")
    ax.text(N_PERTURBED + (len(labels) - N_PERTURBED) / 2 - 0.5, 104, "unperturbed", ha="center", fontsize=8,
            color="0.35")
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.set_ylim(-3, 110)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel(ylab)
    ax.set_title(title, fontsize=10, pad=16)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    print("wrote", FIGS / f"{name}.png", flush=True)


def fig_rl_vs_sl(t2, init):
    import matplotlib.pyplot as plt
    d1 = json.loads((RES1 / "d_base.json").read_text())["scores"]["same"]
    fig, axes = plt.subplots(2, 1, figsize=(10, 9.5))
    pct_panel(axes[0], list(T1.values()), [("", "#1f4e79", [d1[m] for m in T1])], TASK1,
              "% of networks assigned to the correct learner\n(bars: 95 % interval)")
    pct_panel(axes[1], list(T2.values()), [("", "#1f4e79", [t2["rl_vs_sl"][m] for m in T2])], task2_title(init),
              "% of networks assigned to the correct learner\n(bars: 95 % interval)")
    assert all(d1[m]["n"] == 32 for m in T1) and all(t2["rl_vs_sl"][m]["n"] == 32 for m in T2)
    fig.suptitle("Which measurements tell RL from supervised networks?\n32 networks per task (16 RL, 16 supervised); "
                 "each is assigned to the learner of its nearest other network,\nexcluding the network trained from "
                 "the same starting weights" + (PAPER_NOTE if init == "paper" else ""), fontsize=10)
    fig.tight_layout()
    save(fig, f"tasks_rl_vs_sl_{init}")
    plt.close(fig)


def fig_noise(t2, init):
    import matplotlib.pyplot as plt
    d1 = json.loads((RES1 / "noise_rl_or_sl.json").read_text())
    assert d1["assigned_to"] == "rl"
    d1 = d1["scores"]["same"]
    fig, axes = plt.subplots(2, 1, figsize=(11, 9.8))
    pct_panel(axes[0], list(T1.values()), [("noise 0.2", NOISE_C[0.2], [d1[m] for m in T1])], TASK1,
              "% of noise-trained supervised networks\nwhose nearest network is RL\n(bars: 95 % interval)")
    pct_panel(axes[1], list(T2.values()),
              [(f"noise {lv}", NOISE_C[lv], [t2["noise_to_rl"][str(lv)][m] for m in T2]) for lv in LEVELS],
              task2_title(init), "% of noise-trained supervised networks\nwhose nearest network is RL\n(bars: 95 % interval)")
    for ax in axes:
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8,
                  title="noise SD in\nsupervised training", title_fontsize=8)
    fig.suptitle("Does supervised training under noise make networks look like RL?\n16 noise-trained networks per "
                 "noise level; candidates: 16 RL + 16 plain supervised networks,\nexcluding networks trained from the "
                 "same starting weights. Noise: per-step, added to the command before the sigmoid"
                 + (PAPER_NOTE if init == "paper" else ""), fontsize=10)
    fig.tight_layout()
    save(fig, f"tasks_noise_to_rl_{init}")
    plt.close(fig)


def fig_within_between(t2, init):
    import matplotlib.pyplot as plt
    nd = json.loads((RES1 / "noise_distances.json").read_text())["summary"]["same"]
    rows1 = {m: (nd[m]["RL to RL"]["median"], nd[m]["supervised to supervised"]["median"],
                 nd[m]["RL to supervised"]["median"]) for m in T1}
    dm = t2["distances_median"]
    rows2 = {m: (dm[m]["RL to RL"], dm[m]["supervised to supervised"], dm[m]["RL to supervised"]) for m in T2}
    fig, axes = plt.subplots(2, 1, figsize=(10, 9.5))
    for ax, rows, labels, title in [(axes[0], rows1, list(T1.values()), TASK1),
                                    (axes[1], rows2, list(T2.values()), task2_title(init))]:
        x = np.arange(len(labels))
        r = np.array(list(rows.values()))
        ax.axhline(1, color="0.45", ls="--", lw=1)
        ax.text(len(labels) - 0.45, 1.03, "RL to supervised (= 1)", ha="right", va="bottom", fontsize=8, color="0.35")
        ax.plot(x - 0.12, r[:, 0] / r[:, 2], "o", color=RL_C, ms=7, label="RL to RL")
        ax.plot(x + 0.12, r[:, 1] / r[:, 2], "s", color=SL_C, ms=6.5, label="supervised to supervised")
        ax.axvline(N_PERTURBED - 0.5, color="0.8", lw=0.8)
        ax.set_xticks(x, labels, fontsize=8)
        ax.set_xlim(-0.6, len(labels) - 0.4)
        ax.set_ylim(0, max(1.6, 1.08 * np.nanmax(r[:, :2] / r[:, 2:])))
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("median distance between two networks\n÷ median distance RL to supervised")
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8)
    fig.suptitle("Do networks of one learner sit closer to each other than to networks of the other learner?\n"
                 "Below 1: closer within the learner. Pairs from the same starting weights excluded"
                 + (PAPER_NOTE.replace("noise-trained supervised sets", "noise-trained sets (not shown here)")
                    if init == "paper" else ""), fontsize=10)
    fig.tight_layout()
    save(fig, f"tasks_within_between_{init}")
    plt.close(fig)


def main():
    style()
    for init in ("project", "paper"):
        t2 = task2_scores(init)
        (RES2 / f"percent_{init}.json").write_text(json.dumps(t2, indent=1, default=float))
        print(f"\n===== task 2, {init} starting weights (median check passed for {len(t2['median_check'])} entries)")
        for m in T2:
            line = [f"RL vs sup {t2['rl_vs_sl'][m]['correct']}/{t2['rl_vs_sl'][m]['n']} "
                    f"{t2['rl_vs_sl'][m]['pct']:.1f} [{t2['rl_vs_sl'][m]['ci95_pct'][0]:.0f}, "
                    f"{t2['rl_vs_sl'][m]['ci95_pct'][1]:.0f}]"]
            for lv in LEVELS:
                s = t2["noise_to_rl"][str(lv)][m]
                line.append(f"n{lv}->RL {s['correct']}/{s['n']} {s['pct']:.1f} [{s['ci95_pct'][0]:.0f}, "
                            f"{s['ci95_pct'][1]:.0f}]")
            print(f"{m:13s} " + " | ".join(line), flush=True)
        fig_rl_vs_sl(t2, init)
        fig_noise(t2, init)
        fig_within_between(t2, init)
    print("wrote", RES2 / "percent_project.json", RES2 / "percent_paper.json")


if __name__ == "__main__":
    main()
