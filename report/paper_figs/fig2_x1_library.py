"""Figure 2B right, variant: the library holds only the x1 networks (supervised x1 and RL x1, seeds 0-7).

Each heavier-arm network (trained and recorded on its own x1.5 or x2 arm, seeds 100-107) is assigned to the learner
of its nearest x1 network. Distances are the 48 x 48 matrices saved in results/motornet/exp53/body_vs_learner.json
(network order = its GROUPS order, 8 per group). Library and test seeds never overlap, so no pair is excluded.
    python report/paper_figs/fig2_x1_library.py -> fig2_x1_library.{png,pdf}, fig2_x1_library_numbers.json
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import fig2  # noqa: E402
import style  # noqa: E402

GN = ["SL x1", "RL x1", "SL x1.5", "RL x1.5", "SL x2", "RL x2"]   # order of the saved distance matrices
IDX = {g: np.arange(8 * i, 8 * i + 8) for i, g in enumerate(GN)}


def x1_library_counts(numbers):
    d = fig2.load(fig2.F_EXP53)["measures"]
    lib = np.concatenate([IDX["SL x1"], IDX["RL x1"]])
    out = {}
    for m in style.CORE:
        D = np.array(d[m]["distance_matrix"])
        for learner in ("sl", "rl"):
            for s in fig2.E53_SCALES:
                rows = IDX[f"{learner.upper()} x{s}"]
                nearest = lib[np.argmin(D[np.ix_(rows, lib)], axis=1)]
                k = int(np.isin(nearest, IDX[f"{learner.upper()} x1"]).sum())
                out[(m, learner, s)] = (k, len(rows))
                numbers.setdefault(m, {})[f"{learner} x{s}"] = fig2.entry(k, len(rows), fig2.F_EXP53)
    return out


def main():
    style.apply()
    numbers = {"rule": __doc__}
    counts = x1_library_counts(numbers)
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    fig2.panel_b_task2(ax, counts)
    ax.set_title("Each network trained and recorded on its own arm;\nlibrary = supervised ×1 and RL "
                 "×1 networks only", loc="left")
    ax.set_ylabel("Correct learner (%)")
    handles = [plt.Line2D([], [], marker=style.METRIC_MARKER[m], color=style.METRIC_COLOR[m], ls="",
                          label=style.LABEL[m]) for m in style.CORE]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.2))
    out = fig2.HERE / "fig2_x1_library"
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight", dpi=300)
    (fig2.HERE / "fig2_x1_library_numbers.json").write_text(json.dumps(numbers, indent=1))
    for m in style.CORE:
        print(m, {k: v["k"] for k, v in numbers[m].items()})
    print("wrote", f"{out}.png")


if __name__ == "__main__":
    main()
