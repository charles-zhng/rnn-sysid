"""Figure 3: action noise versus learner, the series of six learners at matched noise 0.2, and the training-length
control. Plots only, from saved result files (no training, no new measurements). Task 2 (random reaches after
Codol et al.), project starting weights, GRU-64, 16 networks per model set.

Panels
  A  Position between learners on the four core measurements for supervised networks trained under constant
     action noise 0.2 / 0.4 / 0.7 and for RL (PPO) with action noise fixed at 0.2. The matched-noise pair
     (supervised 0.2, RL 0.2) is joined by a line.
  B  Six learners at matched noise 0.2, supervised (top) to PPO with clipping (bottom). Columns: slow modes during
     the hold (count), neural activity patterns, autonomous DSA, feedback filter.
  C  Autonomous DSA position along training for four learners trained to 48e9 environment steps: no critic,
     learned critic with whole-trial returns, and learned critic with short rollouts at lr 1e-3 and 3e-3
     (exp_46 + exp_50; all four read from results/motornet/exp50/positions_along_training.json).

Measurement keys in the result files (style key -> file key)
  filter   -> "fb_filter"     sensory-to-command feedback filter fit on force noise
  push     -> "push"          hand + command response to pushes
  activity -> "geometry"      activity patterns from undisturbed reaches (1 - linear CKA)
  dsa      -> "DSA"           autonomous DSA (DMD eigenvalue Wasserstein distance)
  slow modes                  per-run JSON key "hold_n_slow" (eigenvalues of dF/dh with modulus > 0.9 at the hold)

Position. The result files store pos = d_S / (d_S + d_R), where d_S and d_R are the median distances of a group's
networks to the 16 plain supervised networks (`codol-sl`) and to the 16 standard RL networks (`codol`), pairs from
the same starting weights excluded. On that raw scale the supervised set itself sits at about 0.16 to 0.39 and the
RL set at about 0.58 to 0.83, because networks within one set also differ. With RESCALE = True (default) every
position is mapped linearly so that the supervised set's own position is 0 and the RL set's own position is 1:
    p = (pos - pos_supervised_set) / (pos_RL_set - pos_supervised_set),
which is the 0-1 scale of style.position_axis. Intervals are transformed the same way. fig3_numbers.json keeps
both scales. With RESCALE = False the raw positions are drawn, with ticks at the two sets' own positions.

Intervals. Panels B and C: the saved 95 % bootstrap intervals (report/codol_ladder.py boot_position: the group's 16
networks resampled, 2000 draws, reference sets fixed). Panel A: the same bootstrap recomputed here from the saved
distance matrices (seeded), because the saved files hold no interval for noise 0.4 and 0.7. Slow modes: median and
interquartile range over the 16 networks.

To add a learner to panel B, append one entry to LEARNERS.

    python report/paper_figs/fig3.py      (run through SLURM; the venv Python hangs on the login node)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style  # noqa: E402

ROOT = HERE.parents[1]
RES = ROOT / "results/motornet/codol"
REL = lambda p: str(Path(p).relative_to(ROOT))  # noqa: E731

RESCALE = True
KEY = {"filter": "fb_filter", "push": "push", "activity": "geometry", "dsa": "DSA"}
SEEDS = list(range(16))
N_BOOT = 2000
SUP_STEPS = "15,000 updates of 256 trials (supervised, gradient through the arm)"

# ------------------------------------------------------------------------------------------------ panel A groups
# label, cell, key in compare_2x2_project.json["position"], (npz file, group name in it), training length
NOISE_GROUPS = [
    dict(id="sup0.2", label="supervised, noise 0.2", cell="codol-cn0.2-sl", pos_key="noise 0.2",
         npz="distances_project.npz", g="n0.2", noise=0.2, learner="supervised", train=SUP_STEPS),
    dict(id="sup0.4", label="supervised, noise 0.4", cell="codol-cn0.4-sl", pos_key="noise 0.4",
         npz="distances_project.npz", g="n0.4", noise=0.4, learner="supervised", train=SUP_STEPS),
    dict(id="sup0.7", label="supervised, noise 0.7", cell="codol-cn0.7-sl", pos_key="noise 0.7",
         npz="distances_project.npz", g="n0.7", noise=0.7, learner="supervised", train=SUP_STEPS),
    dict(id="rl0.2", label="RL, noise fixed at 0.2", cell="codol-fs0.2", pos_key="fs",
         npz="distances_2x2_project.npz", g="fs", noise=0.2, learner="RL", train="6.0e9 environment steps (PPO)"),
]
A_JSON = RES / "compare_2x2_project.json"

# ------------------------------------------------------------------------------------------------ panel B learners
# One entry per row, top to bottom. `json` holds position / position_ci95 / percent_nearest_rl under `key`;
# slow modes are read from the per-run JSONs of `cell`. `color`: None = style.NEUTRAL.
LEARNERS = [
    dict(label="supervised, no noise", cell="codol-sl", json=None, key=None, color=style.SL, reference=True,
         what="the plain supervised model set; position 0 by definition", train=SUP_STEPS),
    dict(label="+ action noise 0.2", cell="codol-cn0.2-sl", json="ladder_project.json", key="0", color=None,
         what="supervised loss, exact gradient through the arm", train=SUP_STEPS),
    dict(label="+ RL objective", cell="codol-cn0.2-disc-sl", json="ladder_project.json", key="1", color=None,
         what="discounted reward (gamma 0.99), still the exact gradient through the arm", train=SUP_STEPS),
    dict(label="+ sampled gradient", cell="codol-fs0.2-pglin", json="ladder_nocritic_project.json", key="2L",
         color=None, what="policy gradient from sampled whole 500-step trials; no learned critic (a linear baseline "
         "refit on every batch); one gradient step per batch; lr 1e-3", train="4.8e10 environment steps"),
    dict(label="+ critic, short rollouts", cell="codol-fs0.2-a2c", json="ladder_project.json", key="3", color=None,
         what="learned critic with GAE (lambda 0.95) on 64-step rollout windows; one gradient step per batch "
         "(1 epoch x 1 minibatch); lr 3e-3", train="6.0e9 environment steps"),
    dict(label="+ minibatch epochs\n(PPO, no clipping)", cell="codol-fs0.2-noclip", json="ladder_project.json",
         key="3b", color=None, what="each batch reused for 4 epochs x 16 minibatches, no clipping; lr 3e-4",
         train="6.0e9 environment steps"),
    dict(label="+ clipping (PPO)", cell="codol-fs0.2", json="clip_plateau_project.json",
         key="0.1", color=style.RL, what="PPO with ratio clipping 0.1, 6e9 steps like the RL set (panel A's RL 0.2)",
         train="6.0e9 environment steps"),
    # Seventh row, when its results exist, e.g.:
    # dict(label="+ critic as baseline,\nwhole-trial rollouts", cell="<cell>", json="<file>.json", key="<key>",
    #      color=None, what="...", train="..."),
]
B_COLS = list(style.CORE)   # filter, push, activity, DSA: the order of every other figure
B_TITLE = {"push": style.SHORT["push"], "activity": style.SHORT["activity"], "dsa": style.SHORT["dsa"],
           "filter": style.SHORT["filter"]}

# ------------------------------------------------------------------------------------------------ panel C
C_JSON = ROOT / "results/motornet/exp50/positions_along_training.json"
C_OLD_JSON = RES / "critic_long_project.json"   # exp_46 file; its two lines must match C_JSON exactly
# Greys only (blue/orange mean supervised/RL). Whole-trial learners dashed, short-rollout learners solid.
# `label` is drawn (wrapped) at the right of the axes; `dx` is a small horizontal dodge (billions of steps) so the
# interval bars at shared checkpoints do not sit on top of each other.
C_LINES = [
    dict(cell="codol-fs0.2-pglin", label="no critic", color="#98a1ad", marker="o", fill=False,
         ls=(0, (3, 2)), dx=-0.9),
    dict(cell="codol-fs0.2-pgcritic", label="learned critic, whole-trial returns", color="#6e7888", marker="s",
         fill=True, ls=(0, (3, 2)), dx=-0.3),
    dict(cell="codol-fs0.2-a2c-lam1-lr1e-3-48e9", label="learned critic, short rollouts, lr 1e-3", color="#454c58",
         marker="^", fill=False, ls="-", dx=0.3),
    dict(cell="codol-fs0.2-a2c-lam1-48e9", label="learned critic, short rollouts, lr 3e-3", color="#1c1f24",
         marker="o", fill=True, ls="-", dx=0.9),
]
C_WRAP = {"no critic": "no critic",
          "learned critic, whole-trial returns": "learned critic,\nwhole-trial\nreturns",
          "learned critic, short rollouts, lr 1e-3": "learned critic,\nshort rollouts,\nlr 1e-3",
          "learned critic, short rollouts, lr 3e-3": "learned critic,\nshort rollouts,\nlr 3e-3"}
C_SHIFT_IN = 0.6    # inches panels A and C move left (A keeps its size; the left margin had room)
C_LABEL_IN = 1.0    # inches kept free right of panel C for the line labels


# ------------------------------------------------------------------------------------------------ helpers
def load(path):
    return json.loads(Path(path).read_text())


def scale(p, ends):
    """Raw position -> plotted position (0 = supervised set, 1 = RL set when RESCALE)."""
    s, r = ends
    p = np.asarray(p, float)
    return (p - s) / (r - s) if RESCALE else p


def pair_matrices(npz, m, ga, gb):
    """16 x 16 matrix of distances (rows: networks of ga). distances_project.npz stores pair lists in
    codol_compare.distances order (report/codol_percent.matrices); the 2x2 file stores the matrices."""
    v = npz[f"{m}|{ga}|{gb}"]
    if v.ndim == 2:
        return v
    M, k = np.full((16, 16), np.nan), 0
    for i in SEEDS:
        for j in SEEDS:
            if i == j or (ga == gb and j <= i):
                continue
            M[i, j] = v[k]
            if ga == gb:
                M[j, i] = v[k]
            k += 1
    assert k == len(v), (m, ga, gb)
    return M


def position_from(Ms, Mr):
    s, r = np.nanmedian(Ms), np.nanmedian(Mr)
    return s / (s + r)


def boot_position(Ms, Mr, rng):
    """report/codol_ladder.py boot_position (rows = the group's networks resampled)."""
    out = []
    for _ in range(N_BOOT):
        rows = rng.integers(0, 16, 16)
        s, r = Ms[rows].ravel(), Mr[rows].ravel()
        s, r = np.median(s[np.isfinite(s)]), np.median(r[np.isfinite(r)])
        out.append(s / (s + r))
    return [float(x) for x in np.percentile(out, [2.5, 97.5])]


def per_run(cell, key):
    v = []
    for s in SEEDS:
        p = RES / f"2link_muscle_mn__gru64__{cell}__s{s}.json"
        v.append(load(p).get(key, np.nan))
    return np.array(v, float)


def iqr(v):
    q1, md, q3 = np.nanpercentile(v, [25, 50, 75])
    return dict(median=float(md), q25=float(q1), q75=float(q3), n=int(np.isfinite(v).sum()))


def pos_axis(ax, ends=None, axis="x"):
    if RESCALE:
        style.position_axis(ax, axis)
    else:  # raw scale: mark where the two sets themselves fall
        (ax.axvline if axis == "x" else ax.axhline)(ends[0], color=style.SL, lw=0.8, alpha=0.5, zorder=0)
        (ax.axvline if axis == "x" else ax.axhline)(ends[1], color=style.RL, lw=0.8, alpha=0.5, zorder=0)


# ------------------------------------------------------------------------------------------------ data
def data_A():
    comp = load(A_JSON)
    npzs = {f: np.load(RES / f) for f in {g["npz"] for g in NOISE_GROUPS}}
    ladder = load(RES / "ladder_project.json")
    out = {"source_positions": REL(A_JSON), "source_intervals": [REL(RES / f) for f in npzs],
           "ends": {"supervised": "codol-sl", "RL": "codol"}, "measures": {}}
    for k in style.CORE:
        m = KEY[k]
        pos = comp["position"][m]
        ends = (pos["sl"], pos["rl"])
        rec = {"file_key": m, "end_positions_raw": {"supervised": ends[0], "RL": ends[1]}, "groups": {}}
        for g in NOISE_GROUPS:
            z = npzs[g["npz"]]
            Ms, Mr = pair_matrices(z, m, g["g"], "sl"), pair_matrices(z, m, g["g"], "rl")
            raw = pos[g["pos_key"]]
            assert np.isclose(position_from(Ms, Mr), raw, rtol=1e-9), (k, g["id"])
            ci = boot_position(Ms, Mr, np.random.default_rng(0))
            pct = comp["percent_nearest_rl"][m][g["g"]]
            saved_ci = ladder["position_ci95"][m].get({"n0.2": "0", "fs": "4"}.get(g["g"], ""), None)
            rec["groups"][g["id"]] = dict(
                label=g["label"], cell=g["cell"], training=g["train"], n=16, position_raw=raw,
                ci95_raw=ci, position=float(scale(raw, ends)), ci95=[float(x) for x in scale(ci, ends)],
                nearest_rl=f"{pct['correct']} of {pct['n']}",
                saved_ci95_raw_ladder_project=saved_ci)
        assert np.isclose(pos["sl"], ladder["position"][m]["supervised"]) and np.isclose(pos["rl"], ladder["position"][m]["RL"])
        out["measures"][k] = rec
    return out


def data_B():
    files = {}
    out = {"ends": {"supervised": "codol-sl (16 networks, " + SUP_STEPS + ")",
                    "RL": "codol (16 networks, 6.0e9 environment steps, learned noise)"},
           "learners": [], "end_levels": {}}
    ref_ends = None
    for L in LEARNERS:
        if L.get("reference"):
            out["learners"].append(dict(label=L["label"], cell=L["cell"], adds=L["what"], training=L["train"], n=16,
                                        measures={k: dict(position=0.0, ci95=[0.0, 0.0]) for k in B_COLS}))
            continue
        d = files.setdefault(L["json"], load(RES / L["json"]))
        assert d.get("rungs", d.get("cells", {}))[L["key"]]["cell"] == L["cell"], L
        row = dict(label=L["label"].replace("\n", " "), cell=L["cell"], adds=L["what"], training=L["train"], n=16,
                   source=REL(RES / L["json"]), source_key=L["key"], measures={})
        for k in B_COLS:
            if k == "slow":
                v = per_run(L["cell"], "hold_n_slow")
                st = iqr(v)
                saved = d["features"]["hold_n_slow"][L["key"]]["median"]
                assert np.isclose(st["median"], saved), (L["cell"], st["median"], saved)
                row["measures"]["slow"] = dict(file_key="hold_n_slow", unit="count (median over 16 networks, IQR)",
                                               per_network=[float(x) for x in v],
                                               source=f"results/motornet/codol/2link_muscle_mn__gru64__{L['cell']}__s<seed>.json",
                                               **st)
                continue
            m = KEY[k]
            ends = (d["position"][m]["supervised"], d["position"][m]["RL"])
            if ref_ends is None:
                ref_ends = {}
            ref_ends.setdefault(k, ends)
            assert np.allclose(ref_ends[k], ends), (k, L["json"])
            raw, ci = d["position"][m][L["key"]], d["position_ci95"][m][L["key"]]
            pct = d["percent_nearest_rl"][m][L["key"]]
            row["measures"][k] = dict(file_key=m, position_raw=raw, ci95_raw=ci, position=float(scale(raw, ends)),
                                      ci95=[float(x) for x in scale(ci, ends)],
                                      nearest_rl=f"{pct['correct']} of {pct['n']}")
        out["learners"].append(row)
    for k, e in ref_ends.items():
        out["end_levels"][k] = {"supervised_raw": e[0], "RL_raw": e[1]}
    for g, cell in (("supervised", "codol-sl"), ("RL", "codol")):
        out["end_levels"].setdefault("slow", {})[g] = dict(cell=cell, **iqr(per_run(cell, "hold_n_slow")))
    return out


def data_C():
    d, old = load(C_JSON), load(C_OLD_JSON)
    ends = (d["end_positions"]["DSA"]["supervised"], d["end_positions"]["DSA"]["RL"])
    assert ends == (old["end_positions"]["DSA"]["supervised"], old["end_positions"]["DSA"]["RL"])
    out = {"source": REL(C_JSON), "file_key": "DSA", "end_positions_raw": {"supervised": ends[0], "RL": ends[1]},
           "lines": {}}
    for c in C_LINES:
        L = d["learners"][c["cell"]]
        if c["cell"] in old["learners"]:  # the exp_46 lines must be unchanged in the exp_50 file
            assert L["points"] == old["learners"][c["cell"]]["points"], c["cell"]
        pts = []
        for p in L["points"]:
            pts.append(dict(env_steps=p["env_steps"], position_raw=p["position"]["DSA"],
                            ci95_raw=p["position_ci95"]["DSA"], position=float(scale(p["position"]["DSA"], ends)),
                            ci95=[float(x) for x in scale(p["position_ci95"]["DSA"], ends)],
                            nearest_rl=f"{p['nearest_rl']['DSA']} of 16", reward_mean=p["reward"]["mean"],
                            run_tag=p["run_tag"]))
        out["lines"][c["cell"]] = dict(label=c["label"], n=16, training="4.8e10 environment steps", points=pts,
                                       source=REL(C_JSON),
                                       source_of_points=L.get("source", "exp_50 (" + REL(C_JSON) + ")"))
    return out


# ------------------------------------------------------------------------------------------------ drawing
SL_SHADES = ("#6baed6", "#0b6fae", "#08306b")   # supervised at noise 0.2, 0.4, 0.7: darker = more noise


def hbar(ax, x, lo, hi, y, color, marker="o", fill=True, ms=4.5, z=3):
    ax.plot([lo, hi], [y, y], color=color, lw=1.0, solid_capstyle="butt", zorder=z)
    ax.plot([x], [y], marker, color=color, mfc=color if fill else "white", mec=color, mew=1.0, ms=ms, zorder=z + 1)


def panel_A(ax, A):
    """One lane per group inside each measurement's row: supervised at noise 0.2, 0.4, 0.7 (blue, darker =
    more noise), then RL at 0.2."""
    ks = style.CORE
    ys = np.arange(len(ks))[::-1].astype(float)
    lanes = [("sup0.2", SL_SHADES[0], 0.27), ("sup0.4", SL_SHADES[1], 0.09), ("sup0.7", SL_SHADES[2], -0.09),
             ("rl0.2", style.RL, -0.27)]
    for y, k in zip(ys, ks):
        G = A["measures"][k]["groups"]
        ends = (A["measures"][k]["end_positions_raw"]["supervised"], A["measures"][k]["end_positions_raw"]["RL"])
        for gid, col, dy in lanes:
            g = G[gid]
            hbar(ax, g["position"], *g["ci95"], y + dy, col, "o", True, ms=4.5)
        if not RESCALE:
            ax.plot(ends, [y, y], "|", color="k", ms=6)
    ax.set_yticks(ys)
    ax.set_yticklabels([style.LABEL[k] for k in ks])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(ks) - 0.4)
    pos_axis(ax, None, "x")
    ax.set_xlim(-0.35, 1.35)
    ax.set_xlabel("Position between learners")
    h = [plt.Line2D([], [], marker="o", color=c, ls="", ms=4.5) for _, c, _ in lanes]
    lab = ["supervised, noise 0.2", "supervised, noise 0.4", "supervised, noise 0.7", "RL, noise 0.2"]
    ax.legend(h, lab, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, handletextpad=0.4, columnspacing=0.8,
              borderaxespad=0.2)


def panel_B(axes, B):
    rows = B["learners"]
    ys = np.arange(len(rows))[::-1].astype(float)
    cols = [LEARNERS[i]["color"] or style.NEUTRAL for i in range(len(rows))]
    for ax, k in zip(axes, B_COLS):
        xs = []
        for y, r, c in zip(ys, rows, cols):
            v = r["measures"][k]
            if k == "slow":
                x, lo, hi = v["median"], v["q25"], v["q75"]
            else:
                x, (lo, hi) = v["position"], v["ci95"]
            xs.append(x)
            hbar(ax, x, lo, hi, y, c)
        ax.plot(xs, ys, color=style.LIGHT, lw=0.8, zorder=0)
        ax.set_title(B_TITLE[k], fontsize=style.FONT)
        ax.tick_params(axis="y", length=0)
        if k == "slow":
            e = B["end_levels"]["slow"]
            ax.axvline(e["supervised"]["median"], color=style.SL, lw=0.8, alpha=0.5, zorder=0)
            ax.axvline(e["RL"]["median"], color=style.RL, lw=0.8, alpha=0.5, zorder=0)
            ax.set_xlim(0, 5.6)
            ax.set_xticks([0, 1, 2, 3, 4, 5])
            yb = ys[-1] - 0.48
            ax.text(e["supervised"]["median"] + 0.08, yb, "supervised", color=style.SL, fontsize=style.FONT - 1.5,
                    va="center")
            ax.text(e["RL"]["median"] + 0.08, ys[0] + 0.45, "RL", color=style.RL, fontsize=style.FONT - 1.5, va="center")
            ax.set_xlabel("count")
        else:
            pos_axis(ax, None, "x")
            ax.set_xlim(-0.3, 1.3)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([L["label"] for L in LEARNERS[:len(rows)]])
    for ax in axes[1:]:
        ax.tick_params(axis="y", labelleft=False)
    axes[0].set_ylim(ys[-1] - 0.6, ys[0] + 0.6)


def panel_C(ax, C):
    ylim, xlim = (-0.3, 1.3), (0, 50)
    line_h = 0.075  # label line height in y units (checked on the render)
    ends = []
    for c in C_LINES:
        pts = C["lines"][c["cell"]]["points"]
        x = np.array([p["env_steps"] for p in pts]) / 1e9 + c["dx"]
        y = np.array([p["position"] for p in pts])
        lo = np.array([p["ci95"][0] for p in pts])
        hi = np.array([p["ci95"][1] for p in pts])
        assert ylim[0] < lo.min() and hi.max() < ylim[1], (c["cell"], lo.min(), hi.max())
        col = c["color"]
        ax.vlines(x, lo, hi, color=col, lw=0.8, zorder=2)
        ax.plot(x, y, ls=c["ls"], color=col, lw=1.1, zorder=3)
        ax.plot(x, y, c["marker"], color=col, mfc=col if c["fill"] else "white", mec=col, mew=1.0,
                ms=4 if c["marker"] != "^" else 4.5, zorder=4)
        ends.append((y[-1], x[-1], c))
    # labels right of the axes, top to bottom in the order of the lines' last points, pushed apart if needed
    ends.sort(key=lambda e: -e[0])
    tr = matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData)
    prev = None
    for yend, xend, c in ends:
        text = C_WRAP[c["label"]]
        h = line_h * (text.count("\n") + 1)
        yl = yend if prev is None else min(yend, prev[0] - prev[1] / 2 - h / 2 - 0.04)
        prev = (yl, h)
        # leader: level with the last point until just past the axes, then a short bend to the label (kept outside
        # the plotting area so it crosses no data)
        x_end_ax = (xend - xlim[0]) / (xlim[1] - xlim[0])
        ax.plot([x_end_ax + 0.03, 1.02, 1.08], [yend, yend, yl], transform=tr, color=c["color"], lw=0.6,
                clip_on=False, zorder=1)
        ax.text(1.1, yl, text, transform=tr, ha="left", va="center", fontsize=style.FONT - 1.5, color=c["color"],
                linespacing=1.05)
    pos_axis(ax, None, "y")
    ax.set_ylim(*ylim)
    ax.set_xlim(*xlim)
    ax.set_xticks([0, 12, 24, 36, 48])
    ax.set_xlabel("Environment steps (billions)")
    ax.set_ylabel("Dynamical similarity analysis\n(DSA) position")


def main():
    style.apply()
    A, B, C = data_A(), data_B(), data_C()
    fig = plt.figure(figsize=(style.FULL_WIDTH, 6.1))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.15], hspace=0.5)
    top = outer[0].subgridspec(1, 2, width_ratios=[1.45, 1.0], wspace=0.55)
    axA = fig.add_subplot(top[0])
    axC = fig.add_subplot(top[1])
    bot = outer[1].subgridspec(1, len(B_COLS), wspace=0.18)
    axB = [fig.add_subplot(bot[0])]
    axB += [fig.add_subplot(bot[i], sharey=axB[0]) for i in range(1, len(B_COLS))]
    panel_A(axA, A)
    panel_B(axB, B)
    panel_C(axC, C)
    fig.subplots_adjust(left=0.27, right=0.985, top=0.93, bottom=0.08)
    # panel C needs room on its right for its line labels: move A (same size) and C left, and narrow C
    sh, room = C_SHIFT_IN / style.FULL_WIDTH, C_LABEL_IN / style.FULL_WIDTH
    bb = axA.get_position()
    axA.set_position([bb.x0 - sh, bb.y0, bb.width, bb.height])
    bb = axC.get_position()
    axC.set_position([bb.x0 - sh, bb.y0, bb.width + sh - room, bb.height])
    for ax, letter, x in ((axA, "A", 0.01), (axC, "C", None), (axB[0], "B", 0.01)):
        bb = ax.get_position()
        y = bb.y1 + (0.075 if ax is not axB[0] else 0.045)
        fig.text(bb.x0 - 0.09 if x is None else x, y, letter, fontsize=style.FONT + 2, fontweight="bold",
                 ha="left", va="bottom")
    out = style.save(fig, "fig3")
    numbers = {
        "figure": "fig3", "script": REL(__file__), "task": "task 2 (random reaches after Codol et al.), project "
        "starting weights, GRU-64, 16 networks per model set; pairs from the same starting weights excluded",
        "position_rule": "raw pos = d_S / (d_S + d_R), d_S and d_R the median distances of a group's networks to the 16 "
                         "plain supervised (codol-sl) and the 16 standard RL (codol) networks",
        "plotted_scale": ("rescaled: (pos - pos_supervised_set) / (pos_RL_set - pos_supervised_set), so the "
                          "supervised set is 0 and the RL set is 1") if RESCALE else "raw pos",
        "interval_rule": "95 % bootstrap over the group's 16 networks (2000 draws, reference sets fixed); slow modes: "
                         "median and interquartile range over 16 networks",
        "measure_keys": KEY | {"slow": "hold_n_slow"},
        "panel_A": A, "panel_B": B, "panel_C": C,
    }
    (HERE / "fig3_numbers.json").write_text(json.dumps(numbers, indent=1, default=float))
    print("wrote", out, HERE / "fig3_numbers.json")
    for k in style.CORE:
        G = A["measures"][k]["groups"]
        print(f"A {k:9s} " + " | ".join(f"{g}: {v['position']:.2f} [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}] "
                                         f"(raw {v.get('position_raw', float('nan')):.3f})" for g, v in G.items()))
    for r in B["learners"]:
        print(f"B {r['label'][:28]:28s} " + " | ".join(
            f"{k}: {v['median']:.2f}" if k == "slow" else f"{k}: {v['position']:.2f} (raw {v.get('position_raw', float('nan')):.3f})"
            for k, v in r["measures"].items()))
    for c, L in C["lines"].items():
        print("C", c, [(round(p["env_steps"] / 1e9, 1), round(p["position"], 2), round(p["position_raw"], 3))
                       for p in L["points"]])


if __name__ == "__main__":
    main()
