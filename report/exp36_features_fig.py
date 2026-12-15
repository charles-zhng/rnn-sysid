"""exp_36 stage 3a figure: one panel per feature, five sets of 16 networks, one dot per network, median bar, grey lines
joining the same seed between supervised fixed and RL fixed. Also prints, per feature, the numbers for the report
(median and range per set, median paired RL - supervised difference with sign count, where the noise set falls) and
writes them to results/motornet/exp36_features/summary.json.

Reads results/motornet/exp36_features/features.csv and weights_pairs.json (written by scripts/exp36_features.py);
writes report/exp36_figs/features.{png,pdf} (main panels) and features_all.{png,pdf} (every feature).
  python report/exp36_features_fig.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "motornet" / "exp36_features"
FIGS = ROOT / "report" / "exp36_figs"

SETS = [("base-sl", "sup.\nfixed", "#0072B2"), ("base-noise-sl", "sup. fixed\n+ noise", "#56B4E9"),
        ("base", "RL\nfixed", "#D55E00"), ("varbody-sl", "sup.\nvaried", "#009E73"),
        ("varbody-u300", "RL\nvaried", "#CC79A7")]   # varbody-u300 = the whole-episode RL varied-body set
# cosine of weight changes is a property of a pair of networks of the same seed: (pair key, label, colour)
COS_PAIRS = [("base|base-sl", "RL vs sup.\nfixed", "#D55E00"), ("varbody-u300|varbody-sl", "RL vs sup.\nvaried", "#CC79A7"),
             ("base|base-noise-sl", "RL vs sup.\n+ noise", "#56B4E9"),
             ("base-sl|base-noise-sl", "sup. vs sup.\n+ noise", "#0072B2")]

# key -> (plain title, y label with unit, log scale)
FEATURES = {
    "pr_move": ("Dimensionality of activity during the reach", "participation ratio (0-800 ms after go)", False),
    "pr_trial": ("Dimensionality of activity, whole trial", "participation ratio", False),
    "prep_ratio": ("Preparatory activity relative to reach activity", "largest change before go / during reach", False),
    "prep_size": ("Preparatory activity", "largest change of hidden state, target to go (a.u.)", False),
    "reach_size": ("Activity change during the reach", "largest change of hidden state, 0-800 ms (a.u.)", False),
    "mean_abs_h": ("Mean activity", "mean |hidden state| (a.u.)", False),
    "mean_abs_dh": ("Mean rate of change of activity", "mean |change per 10 ms step| (a.u.)", False),
    "final_rho": ("Slowest decay of the recurrence, final hold", "largest |eigenvalue| of dF/dh", False),
    "final_n_slow": ("Slow recurrent modes, final hold", "eigenvalues of dF/dh with modulus > 0.9", False),
    "final_slow_max_freq_hz": ("Fastest oscillation among slow modes, final hold", "frequency of complex modes > 0.9 (Hz)", False),
    "final_tau_slowest_s": ("Slowest time constant of the recurrence, final hold", "time constant (s)", True),
    "final_B_norm": ("Sensory input gain, final hold", "norm of dF/ds (inputs scaled to typical size)", False),
    "final_B_norm_proprio": ("Joint-angle and velocity input gain, final hold", "norm of dF/ds, joint columns", False),
    "final_B_norm_target": ("Target-minus-hand input gain, final hold", "norm of dF/ds, target columns", False),
    "visited_final_rho": ("Same at the visited state, final hold", "largest |eigenvalue| of dF/dh at 3 s", False),
    "visited_final_n_slow": ("Same at the visited state, final hold", "eigenvalues > 0.9 at 3 s", False),
    "visited_final_B_norm": ("Same at the visited state, final hold", "norm of scaled dF/ds at 3 s", False),
    "visited_prego_rho": ("Same at the visited state, before go", "largest |eigenvalue| of dF/dh at 1 s", False),
    "visited_prego_n_slow": ("Same at the visited state, before go", "eigenvalues > 0.9 at 1 s", False),
    "prego_rho": ("Slowest decay of the recurrence, before go", "largest |eigenvalue| of dF/dh", False),
    "prego_n_slow": ("Slow recurrent modes, before go", "eigenvalues of dF/dh with modulus > 0.9", False),
    "prego_slow_max_freq_hz": ("Fastest oscillation among slow modes, before go", "frequency of complex modes > 0.9 (Hz)", False),
    "prego_tau_slowest_s": ("Slowest time constant of the recurrence, before go", "time constant (s)", True),
    "prego_B_norm": ("Sensory input gain, before go", "norm of dF/ds (inputs scaled to typical size)", False),
    "replay_d_final_dist_cm": ("Reach error added by replayed feedback", "final distance, replay - live (cm)", False),
    "replay_reward_drop": ("Reward lost with replayed feedback", "episode reward, live - replay", False),
    "replay_final_dist_cm": ("Final distance with replayed feedback", "distance to target at 3 s (cm)", False),
    "push_pre_go_disp_cm": ("Push before go: hand displacement", "peak displacement (cm)", True),
    "push_pre_go_du": ("Push before go: command change", "peak |change of muscle command|", True),
    "push_hold_disp_cm": ("Push at final hold: hand displacement", "peak displacement (cm)", True),
    "push_hold_du": ("Push at final hold: command change", "peak |change of muscle command|", True),
    "w_change_input": ("Input weights moved from start", "Frobenius norm of change", False),
    "w_change_recurrent": ("Recurrent weights moved from start", "Frobenius norm of change", False),
    "w_change_output": ("Output weights moved from start", "Frobenius norm of change", False),
    "w_change_rel_recurrent": ("Recurrent weights moved, relative", "|change| / |starting weights|", False),
    "w_rec_change_eff_rank": ("Effective rank of the recurrent change", "participation ratio of singular values", False),
    "peak_speed_cm_s": ("Peak hand speed", "cm/s", False),
    "path_ratio": ("Path curvature", "path length / straight distance", False),
    "max_perp_dev_cm": ("Largest deviation from a straight path", "cm", False),
    "t_enter_ms": ("Time to enter the target", "ms after go", False),
    "reaction_time_ms": ("Reaction time", "ms after go (speed > 5 % of peak)", False),
    "final_dist_cm": ("Distance from target centre at 3 s", "cm", True),
    "episode_reward": ("Test reward", "episode reward", False),
    "effort": ("Total muscle effort", "sum of squared commands x time (s)", False),
    "u_pre_go": ("Mean muscle command before go", "mean command, last 0.5 s before go", False),
    "u_final": ("Mean muscle command at final hold", "mean command, last 0.5 s", False),
    "cocontraction_pre_go": ("Co-contraction before go", "sum over pairs of min(flexor, extensor)", False),
    "cocontraction_final": ("Co-contraction at final hold", "sum over pairs of min(flexor, extensor)", False),
    "endpoint_spread_noise_cm": ("Endpoint scatter under hand-force noise", "RMS spread at 3 s (cm)", True),
    "final_dist_noise_live_cm": ("Final distance under hand-force noise", "cm", True),
    "cos_rl_sl": ("Do two trainers move the weights the same way?", "cosine of weight changes, same seed", False),
}
MAIN = ["pr_move", "prep_ratio", "mean_abs_dh", "final_rho", "final_n_slow", "final_B_norm", "replay_d_final_dist_cm",
        "push_pre_go_disp_cm", "w_change_recurrent", "cos_rl_sl", "u_pre_go", "effort"]


def load():
    with open(RES / "features.csv") as f:
        rows = list(csv.DictReader(f))
    data = {}
    for r in rows:
        d = data.setdefault(r["regime"], {})
        d[int(float(r["seed"]))] = {k: float(v) for k, v in r.items() if k not in ("run", "regime")}
    wp = json.loads((RES / "weights_pairs.json").read_text())
    # cosine of weight changes, same seed: RL fixed vs sup fixed stored under all three fixed sets' x position? no:
    # it is a property of a pair, so it is drawn at the RL position of each body condition and at the noise position
    pairs = {"base": "base|base-sl", "varbody-u300": "varbody-u300|varbody-sl", "base-noise-sl": "base|base-noise-sl",
             "base-sl": "base-sl|base-noise-sl"}
    for reg, key in pairs.items():
        for s, v in wp["cosine"][key].items():
            if reg in data and int(s) in data[reg]:
                data[reg][int(s)]["cos_rl_sl"] = v["all"]
    return data, wp


def values(data, reg, key):
    d = data.get(reg, {})
    return {s: d[s].get(key, np.nan) for s in sorted(d)}


def stats(data, key):
    out = {}
    for reg, _, _ in SETS:
        v = np.array([x for x in values(data, reg, key).values() if np.isfinite(x)])
        out[reg] = dict(median=float(np.median(v)), min=float(v.min()), max=float(v.max()), n=int(len(v))) if len(v) \
            else None
    if key == "cos_rl_sl":          # a property of a pair of networks: no paired difference, no noise position
        return out
    for cond, rl, sl in (("fixed", "base", "base-sl"), ("varied", "varbody-u300", "varbody-sl")):
        a, b = values(data, rl, key), values(data, sl, key)
        diff = np.array([a[s] - b[s] for s in a if s in b and np.isfinite(a[s]) and np.isfinite(b[s])])
        if len(diff):
            md = float(np.median(diff))
            out[f"paired_{cond}"] = dict(median_diff=md, n=int(len(diff)),
                                         n_same_sign=int((np.sign(diff) == np.sign(md)).sum()) if md != 0 else 0)
    s_rl, s_sl, s_nz = out.get("base"), out.get("base-sl"), out.get("base-noise-sl")
    if s_rl and s_sl and s_nz:
        m, lo, hi = s_nz["median"], min(s_rl["median"], s_sl["median"]), max(s_rl["median"], s_sl["median"])
        gap = hi - lo
        if m < lo - 0.25 * gap or m > hi + 0.25 * gap:
            where = "outside both"
        elif abs(m - s_rl["median"]) <= 0.25 * gap:
            where = "with RL"
        elif abs(m - s_sl["median"]) <= 0.25 * gap:
            where = "with supervised"
        else:
            where = "between"
        out["noise_position"] = dict(where=where, frac_toward_rl=float((m - s_sl["median"]) / (s_rl["median"]
                                     - s_sl["median"])) if s_rl["median"] != s_sl["median"] else float("nan"))
    return out


def cos_panel(ax, wp):
    title, ylab, _ = FEATURES["cos_rl_sl"]
    rng = np.random.default_rng(0)
    for i, (pk, _, col) in enumerate(COS_PAIRS):
        v = np.array([d["all"] for d in wp["cosine"][pk].values()])
        ax.scatter(i + (rng.random(len(v)) - 0.5) * 0.25, v, s=12, color=col, alpha=0.85, lw=0, zorder=2)
        ax.plot([i - 0.3, i + 0.3], [np.median(v)] * 2, color="k", lw=1.8, zorder=3)
    ax.set_xticks(range(len(COS_PAIRS)))
    ax.set_xticklabels([lab for _, lab, _ in COS_PAIRS], fontsize=7)
    ax.set_xlim(-0.6, len(COS_PAIRS) - 0.4)
    ax.set_ylim(0, None)
    ax.set_title(title, fontsize=9)
    ax.set_ylabel(ylab, fontsize=8)
    ax.tick_params(axis="y", labelsize=7)


def panel(ax, data, key):
    title, ylab, logy = FEATURES[key]
    rng = np.random.default_rng(0)
    xs = {reg: i for i, (reg, _, _) in enumerate(SETS)}
    a, b = values(data, "base-sl", key), values(data, "base", key)
    for s in a:
        if s in b and np.isfinite(a[s]) and np.isfinite(b[s]):
            ax.plot([xs["base-sl"], xs["base"]], [a[s], b[s]], color="0.8", lw=0.6, zorder=1)
    for reg, _, col in SETS:
        v = np.array(list(values(data, reg, key).values()))
        v = v[np.isfinite(v)]
        if not len(v):
            continue
        jit = (rng.random(len(v)) - 0.5) * 0.25
        ax.scatter(xs[reg] + jit, v, s=12, color=col, alpha=0.85, lw=0, zorder=2)
        ax.plot([xs[reg] - 0.3, xs[reg] + 0.3], [np.median(v)] * 2, color="k", lw=1.8, zorder=3)
    ax.set_xticks(range(len(SETS)))
    ax.set_xticklabels([lab for _, lab, _ in SETS], fontsize=7)
    ax.set_xlim(-0.6, len(SETS) - 0.4)
    ax.axvline(2.5, color="0.85", lw=0.8)
    if logy:
        ax.set_yscale("log")
    ax.set_title(title, fontsize=9)
    ax.set_ylabel(ylab, fontsize=8)
    ax.tick_params(axis="y", labelsize=7)


def figure(data, wp, keys, path, ncol):
    nrow = int(np.ceil(len(keys) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 2.8 * nrow), squeeze=False)
    for ax, key in zip(axes.flat, keys):
        cos_panel(ax, wp) if key == "cos_rl_sl" else panel(ax, data, key)
    for ax in axes.flat[len(keys):]:
        ax.axis("off")
    fig.text(0.5, 1.0, "sup. = supervised; fixed / varied = trained on one body / on varied bodies; + noise = supervised "
             "with command noise. 16 networks per set, one dot each;\nblack bar = median; grey lines join the same "
             "seed (sup. fixed - RL fixed). All tests on the nominal body, 8 test reaches. Cosine panel: one dot per "
             "seed and pair of trainers.", ha="center", va="bottom", fontsize=8)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    for ax in axes.flat:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{path}.png", dpi=160, bbox_inches="tight")
    fig.savefig(f"{path}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}.png/.pdf")


def main():
    data, wp = load()
    keys = [k for k in FEATURES if any(np.isfinite(list(values(data, r, k).values())).any() for r, _, _ in SETS
                                       if values(data, r, k))]
    figure(data, wp, [k for k in MAIN if k in keys], FIGS / "features", 4)
    figure(data, wp, keys, FIGS / "features_all", 6)
    summary = {k: stats(data, k) for k in keys}
    summary["_init_max_abs_diff"] = wp["init_max_abs_diff"]
    (RES / "summary.json").write_text(json.dumps(summary, indent=1))
    f = lambda s: "-" if s is None else f"{s['median']:.4g} [{s['min']:.3g}, {s['max']:.3g}]"
    for k in keys:
        st = summary[k]
        line = " | ".join(f"{reg} {f(st[reg])}" for reg, _, _ in SETS)
        pf = st.get("paired_fixed", {}); pv = st.get("paired_varied", {})
        print(f"{k}: {line}\n    RL-sup fixed {pf.get('median_diff', np.nan):.4g} ({pf.get('n_same_sign')}/"
              f"{pf.get('n')}), varied {pv.get('median_diff', np.nan):.4g} ({pv.get('n_same_sign')}/{pv.get('n')}); "
              f"noise set: {st.get('noise_position')}")


if __name__ == "__main__":
    main()
