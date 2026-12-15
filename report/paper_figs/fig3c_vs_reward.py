"""Fig 3C companion: DSA position of each learner at each saved checkpoint, plotted against that
checkpoint's test reward (median over 16 networks) instead of environment steps.
Question: do the four learners fall on one curve (DSA tracks how far the reward is optimised) or do they
stay apart at matched reward (learning rate has its own effect)? Data: exp50 positions_along_training.json."""
import json
import matplotlib.pyplot as plt
import numpy as np
from fig3 import C_JSON, C_LINES, ROOT  # same learners, colours and markers as Fig 3C

d = json.load(open(C_JSON))
ends = d["end_positions"]["DSA"]
lo, hi = ends["supervised"], ends["RL"]
rescale = lambda v: (np.asarray(v) - lo) / (hi - lo)

fig, ax = plt.subplots(figsize=(4.2, 3.2))
out = {}
for c in C_LINES:
    pts = d["learners"][c["cell"]]["points"]
    rew = np.array([np.median(p["reward"]["per_seed"]) for p in pts])
    pos = rescale([p["position"]["DSA"] for p in pts])
    ci = rescale([p["position_ci95"]["DSA"] for p in pts])
    ax.errorbar(rew, pos, yerr=[pos - ci[:, 0], ci[:, 1] - pos], color=c["color"], ls=c["ls"], marker=c["marker"],
                mfc=c["color"] if c["fill"] else "white", ms=5, lw=1.2, capsize=0, label=c["label"])
    ax.annotate("", xy=(rew[-1], pos[-1]), xytext=(rew[-2], pos[-2]),
                arrowprops=dict(arrowstyle="->", color=c["color"], lw=1.2))
    out[c["cell"]] = dict(reward_median=rew.tolist(), dsa_position=pos.tolist(),
                          env_steps=[p["env_steps"] for p in pts])
ax.axhline(0, color="#3a7fc1", lw=1, ls=":")
ax.axhline(1, color="#e07b39", lw=1, ls=":")
ax.text(-1.955, 0.02, "supervised set", color="#3a7fc1", fontsize=7, ha="right", va="bottom")
ax.text(-2.44, 1.02, "RL set", color="#e07b39", fontsize=7, ha="left", va="bottom")
ax.set_xlim(-2.45, -1.95)
ax.set_xlabel("test reward (median of 16 networks)")
ax.set_ylabel("DSA position\n(0 = supervised set, 1 = RL set)")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=6.5, frameon=False, loc="center left", bbox_to_anchor=(0, 0.72))
fig.tight_layout()
here = ROOT / "report/paper_figs"
fig.savefig(here / "fig3c_vs_reward.png", dpi=200)
fig.savefig(here / "fig3c_vs_reward.pdf")
json.dump(out, open(here / "fig3c_vs_reward_numbers.json", "w"), indent=1)
for k, v in out.items():
    print(k, [f"{r:.2f}:{p:.2f}" for r, p in zip(v["reward_median"], v["dsa_position"])])
