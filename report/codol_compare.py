"""Task 2 (Codol random reaches): distances between networks and per-network features, from the recordings of
scripts/codol_measure.py (results/motornet/codol/<run>.npz). Separately for each initialization (project, paper).
Exploratory, except that the noise-dose figure is the direct picture for hypothesis A of docs/rl_vs_sl_plan.md.

Sets (16 seeds each, same seed = same starting weights within an initialization):
  supervised (small held command noise), supervised noise 0.2 / 0.4 / 0.7 (pre-sigmoid noise SD per step, the kind
  PPO samples), RL (PPO).

Signatures (one per network; all windows end before the 800 ms hold ends the episode, step ~110):
  push         centre-out pulses (8 targets x 8 directions x 2 phases): hand displacement (cm) and command change
               relative to the unperturbed reach, RESP steps from onset; distance = normalized squared difference
               (exp5 d_euclid)
  fb_filter    sensory-to-command feedback filter fit on the force-noise recording 0 (hand position in cm and hand
               velocity in VEL_UNIT -> 6 commands, deviations from the unperturbed reach, steps W_HOLD): exp5's
               orthonormal-basis filter, plain least squares (the recording has no noise in the controller equation,
               so the instrument used in task 1 is not needed), first K_CTRL lags; d_euclid
  inputdsa_irf InputDSA (SubspaceDMDc, n4sid, 2 delays, rank 16) of hidden-state deviations driven by the same sensory
               deviations, steps W_ALL; neural response to sensory input = latent impulse response, compared by
               1 - CKA (exp5 d_kernel_neural)
  inputdsa_A   same fits, controllability similarity-transform distance (DSA package, joint)
  avg_reach    unperturbed centre-out reaches: hand displacement from the window start (cm) and commands, W_ALL; d_euclid
  geometry     unperturbed centre-out hidden states, W_ALL, 1 - linear CKA
  DSA          DMD (10 delays, rank 16) of the 8 condition-averaged (here: deterministic) trajectories, W_ALL;
               Wasserstein distance between eigenvalue sets (exp5 d_eig_wasserstein)
Pairs: different networks, same-seed pairs excluded, each unordered pair once. Retest (noise-based measures only): the
same network's signature from force-noise recording 1 (other draws) against recording 0.

Writes results/motornet/codol/compare_<init>.json, distances_<init>.npz, features_<init>.csv, sig/<run>.npz (cache);
figures report/exp36_figs/codol_{distances,noise_dose,features,features_all}_<init>.{png,pdf}.
    python report/codol_compare.py [--inits project,paper]
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "scripts"))
RES = ROOT / "results/motornet/codol"
SIG = RES / "sig"
FIGS = ROOT / "report/exp36_figs"
CKPT = ROOT / "checkpoints/motornet/2link_muscle_mn/codol_reach"

INITS = {"project": "", "paper": "-pinit"}
LEVELS = (0.2, 0.4, 0.7)
W_ALL, W_HOLD = (10, 100), (40, 100)       # steps; on the centre-out reaches the episode ends at step 102 at the earliest
VEL_UNIT = 0.1                      # hand velocity in units of 10 cm/s (positions in cm)
K_CTRL = 10
BASIS = dict(taps=4, n_lag=6, a=0.9)
DEVICE = "cpu"

MEASURES = {  # key -> (panel title, x label)
    "push": ("push response:\nhand movement + commands", "normalized squared difference"),
    "fb_filter": ("sensory-to-command feedback filter\n(fit on force noise)", "normalized squared difference"),
    "inputdsa_irf": ("neural response to sensory input\n(InputDSA, force noise)", "1 − CKA (input responses)"),
    "inputdsa_A": ("neural dynamics with sensory input\n(InputDSA, force noise)", "controllability distance"),
    "avg_reach": ("average reach:\nhand movement + commands", "normalized squared difference"),
    "geometry": ("neural activity patterns\n(linear CKA)", "1 − CKA"),
    "DSA": ("neural dynamics (DSA)\nunperturbed activity", "eigenvalue Wasserstein distance"),
}
NOISE_BASED = ("fb_filter", "inputdsa_irf", "inputdsa_A")
SET_LABEL = {"sl": "supervised", "n0.2": "supervised noise 0.2", "n0.4": "supervised noise 0.4",
             "n0.7": "supervised noise 0.7", "rl": "RL"}
SET_COLOR = {"sl": "#0072B2", "n0.2": "#9e9ac8", "n0.4": "#6a51a3", "n0.7": "#3f007d", "rl": "#D55E00"}


def cells(init):
    p = INITS[init]
    return {"sl": f"codol{p}-sl", "n0.2": f"codol-cn0.2{p}-sl", "n0.4": f"codol-cn0.4{p}-sl",
            "n0.7": f"codol-cn0.7{p}-sl", "rl": f"codol{p}"}


def run_name(cell, seed):
    return f"2link_muscle_mn__gru64__{cell}__s{seed}"


# ------------------------------------------------------------------------------------------------ signatures
def sensory(hand, vel):
    """[N, T_SAVE+1, 2] hand positions (index k = after k steps) and [N, T_SAVE, 2] velocities after k+1 steps ->
    s[k] = (hand position in cm, hand velocity in VEL_UNIT) of the state the network reads at step k."""
    v = np.concatenate([np.zeros_like(vel[:, :1]), vel[:, :-1]], 1)
    return np.concatenate([100 * hand[:, :-1], 100 * VEL_UNIT * v], -1)


def compute_signatures(z):
    from rnn_sysid import realistic as rl
    from rnn_sysid.estimators import dsa_adapter, dsa_tuning as dt
    import codol_measure as cm
    sig = {}
    # push response
    co_hand, co_u = z["co__hand"], z["co__u"]
    meta = [(ph, t, d) for ph in cm.PUSH_ON for t in range(8) for d in range(8)]
    parts = []
    for i, (ph, t, d) in enumerate(meta):
        on = cm.PUSH_ON[ph]
        dh = 100 * (z["co_push__hand"][i, on + 1:on + cm.RESP + 1] - co_hand[t, on + 1:on + cm.RESP + 1])
        du = z["co_push__u"][i, on:on + cm.RESP] - co_u[t, on:on + cm.RESP]
        parts += [dh.ravel(), du.ravel()]
    sig["push"] = np.concatenate(parts)
    # unperturbed centre-out
    w0, w1 = W_ALL
    sig["avg_reach"] = np.concatenate([(100 * (co_hand[:, w0:w1] - co_hand[:, w0:w0 + 1])).ravel(),
                                       co_u[:, w0:w1].ravel()])
    h = z["co__h"].astype(np.float64)
    sig["geometry"] = h[:, w0 + 1:w1 + 1].reshape(-1, h.shape[-1])
    Y = h[:, w0:w1] - h[:, w0:w1].mean((0, 1))
    sig["DSA"] = dsa_adapter.fit_dmd(Y, n_delays=10, rank=16, device=DEVICE)["A_v"]
    # force-noise recordings
    ref = np.repeat(np.arange(8), cm.K_NOISE)
    s0 = sensory(z["co__hand"], z["co__hand_vel"])
    phi = rl.basis_irfs(**BASIS, L=cm.T_SAVE)
    for r in (0, 1):
        k = f"co_noise{r}"
        ds = sensory(z[f"{k}__hand"], z[f"{k}__hand_vel"]) - s0[ref]
        du = (z[f"{k}__u"] - co_u[ref]).astype(np.float64)
        dy = (z[f"{k}__h"] - z["co__h"][ref]).astype(np.float64)
        du1 = np.concatenate([np.zeros_like(du[:, :1]), du], 1)          # du1[k+1] = du[k] responds to s[k]
        sig[f"fb_filter|{r}"] = rl.obf_fit(du1, ds, W_HOLD[0], W_HOLD[1], phi, "ols", None, None, 1e-3)[:K_CTRL]
        md = dt.fit(dy[:, w0:w1 + 1], ds[:, w0:w1], 2, 16, 1e-4, "n4sid", device=DEVICE)
        sig[f"inputdsa_A|{r}"], sig[f"inputdsa_B|{r}"] = md["A"], md["B"]
        sig[f"inputdsa_irf|{r}"] = dt.latent_irf(md, K_CTRL)
    return sig


def load_signatures(run):
    src = RES / f"{run}.npz"
    dst = SIG / f"{run}.npz"
    if dst.exists() and dst.stat().st_mtime > src.stat().st_mtime:
        return dict(np.load(dst))
    sig = compute_signatures(np.load(src))
    SIG.mkdir(parents=True, exist_ok=True)
    np.savez(dst, **sig)
    return sig


_CD = None


def distance(m, a, b, ra=0, rb=0):
    import exp5_discrimination as e5
    global _CD
    if m in ("push", "avg_reach"):
        return e5.d_euclid(a[m], b[m])
    if m == "fb_filter":
        return e5.d_euclid(a[f"{m}|{ra}"], b[f"{m}|{rb}"])
    if m == "geometry":
        return e5.d_cka(a[m], b[m])
    if m == "DSA":
        return e5.d_eig_wasserstein(a[m], b[m])
    if m == "inputdsa_irf":
        return e5.d_kernel_neural(a[f"{m}|{ra}"], b[f"{m}|{rb}"])
    if m == "inputdsa_A":
        if _CD is None:
            from DSA.simdist_controllability import ControllabilitySimilarityTransformDist
            _CD = ControllabilitySimilarityTransformDist(score_method="euclidean", compare="joint")
        return float(_CD.fit_score(a[f"inputdsa_A|{ra}"], b[f"inputdsa_A|{rb}"], a[f"inputdsa_B|{ra}"],
                                   b[f"inputdsa_B|{rb}"]))
    raise KeyError(m)


# ------------------------------------------------------------------------------------------------ pair sets
def pair_sets(groups):
    """label -> list of (group a, group b); only sets whose groups exist."""
    want = [("RL to RL", [("rl", "rl")]), ("supervised to supervised", [("sl", "sl")]),
            ("RL to supervised", [("rl", "sl")])]
    for lv in LEVELS:
        want += [(f"noise {lv} to RL", [(f"n{lv}", "rl")]), (f"noise {lv} to supervised", [(f"n{lv}", "sl")])]
    return [(lab, ps) for lab, ps in want if all(groups.get(a) and groups.get(b) for a, b in ps)]


def distances(groups, sigs, sets):
    """{measure: {(ga, gb): array of distances over pairs}} (same-seed pairs excluded; within a group i < j)."""
    D = {}
    needed = sorted({p for _, ps in sets for p in ps})
    for m in MEASURES:
        D[m] = {}
        t0 = time.time()
        for ga, gb in needed:
            vals = []
            for i, sa in enumerate(groups[ga]):
                for j, sb in enumerate(groups[gb]):
                    if sa == sb or (ga == gb and j <= i):
                        continue
                    vals.append(distance(m, sigs[(ga, sa)], sigs[(gb, sb)]))
            D[m][(ga, gb)] = np.array(vals)
        print(f"  {m}: {time.time() - t0:.1f} s", flush=True)
    return D


def retest(groups, sigs):
    """Same network, force-noise recording 1 against recording 0 (noise-based measures)."""
    return {m: np.array([distance(m, sigs[(g, s)], sigs[(g, s)], 0, 1) for g in groups for s in groups[g]])
            for m in NOISE_BASED}


def pooled(Dm, ps):
    v = np.concatenate([Dm[p] for p in ps])
    return v[np.isfinite(v)]


# ------------------------------------------------------------------------------------------------ figures
def style():
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                                "pdf.fonttype": 42})


def row_color(label):
    if label.startswith("noise"):
        return SET_COLOR["n" + label.split()[1]]
    return {"RL to RL": SET_COLOR["rl"], "supervised to supervised": SET_COLOR["sl"],
            "RL to supervised": "0.45"}[label]


def fig_distances(D, sets, rt, init, path, note):
    import matplotlib.pyplot as plt
    style()
    labels = [lab for lab, _ in sets]
    fig, axes = plt.subplots(2, 4, figsize=(10.5, max(4.5, 1.2 + 0.66 * len(labels) + 1.6)), sharey=True)
    rng = np.random.default_rng(0)
    for ax, m in zip(axes.flat, MEASURES):
        for y, (lab, ps) in enumerate(sets[::-1]):
            v = pooled(D[m], ps)
            if not len(v):
                continue
            ax.scatter(v, y + rng.uniform(-0.18, 0.18, len(v)), s=2, color=row_color(lab), alpha=0.3, lw=0)
            q1, md, q3 = np.percentile(v, [25, 50, 75])
            ax.plot([q1, q3], [y, y], color="k", lw=1.6, solid_capstyle="butt")
            ax.plot([md], [y], "o", color="w", mec="k", ms=4, mew=1)
        ref = dict(sets).get("RL to RL")
        if ref is not None and len(pooled(D[m], ref)):
            ax.axvline(np.median(pooled(D[m], ref)), color=SET_COLOR["rl"], ls=":", lw=0.8)
        if m in rt:
            ax.axvline(np.median(rt[m]), color="0.3", ls="--", lw=0.8)
        ax.set_title(MEASURES[m][0], fontsize=7.5)
        ax.set_xlabel(MEASURES[m][1], fontsize=7)
        ax.set_xlim(left=0)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", color="0.92", lw=0.6)
    for r in range(2):
        axes[r, 0].set_yticks(range(len(labels)), labels[::-1])
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0, 0.5, "dots: network pairs (same seed excluded)\nbar: middle 50 %; circle: median\n"
                       "dotted red line: median RL to RL\ndashed grey line: median distance of a\nnetwork to itself "
                       "(second force-noise\nrecording; noise-based measures only)\n\nnoise X = supervised training "
                       "with\nper-step noise of SD X added before\nthe sigmoid (the kind PPO samples)",
                       fontsize=7, va="center")
    fig.suptitle(f"Task 2 (random reaches), {init} initialization: distances between networks" + note, fontsize=8.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", f"{path}.png")


def fig_dose(D, groups, rl_noise, init, path, ref):
    """x = noise SD in supervised training, y = median distance to the reference group (RL) with quartiles."""
    import matplotlib.pyplot as plt
    style()
    fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.2))
    xs = [0.0] + list(LEVELS)
    gs = ["sl"] + [f"n{lv}" for lv in LEVELS]
    for ax, m in zip(axes.flat, MEASURES):
        for x, g in zip(xs, gs):
            if not groups.get(g):
                continue
            key = (g, ref) if (g, ref) in D[m] else (ref, g)
            if key not in D[m]:
                continue
            v = D[m][key]
            v = v[np.isfinite(v)]
            if not len(v):
                continue
            q1, md, q3 = np.percentile(v, [25, 50, 75])
            ax.plot([x, x], [q1, q3], color="k", lw=1.2)
            ax.plot([x], [md], "o", color=SET_COLOR[g], mec="k", ms=6, mew=0.8, zorder=3)
        if (ref, ref) in D[m] and len(D[m][(ref, ref)]):
            ax.axhline(np.median(D[m][(ref, ref)]), color=SET_COLOR[ref], ls=":", lw=1)
        if ref == "rl" and ("rl", "sl") in D[m] and len(D[m][("rl", "sl")]):
            ax.axhline(np.median(D[m][("rl", "sl")]), color="0.45", ls="--", lw=1)
        if rl_noise is not None:
            ax.axvspan(rl_noise[0], rl_noise[2], color=SET_COLOR["rl"], alpha=0.08, lw=0)
            ax.axvline(rl_noise[1], color=SET_COLOR["rl"], lw=0.8, alpha=0.5)
        ax.set_xticks(xs, ["small", "0.2", "0.4", "0.7"])
        ax.set_xlim(-0.08, max(0.85, rl_noise[2] + 0.1) if rl_noise else 0.85)
        ax.set_ylim(bottom=0)
        ax.set_title(MEASURES[m][0], fontsize=7.5)
        ax.set_xlabel("noise SD in supervised training", fontsize=7)
        ax.set_ylabel(MEASURES[m][1], fontsize=7)
    axes.flat[-1].axis("off")
    if ref == "rl":
        txt = ("y: distance of each supervised set to the RL\nnetworks (circle: median over pairs; line:\nmiddle 50 %)."
               "\n\ndotted red line: median RL to RL\ndashed grey line: median RL to supervised\n\nshaded red band: "
               "the RL networks' own\nexploration noise SD at the end of training\n(middle 50 % over networks; line: "
               "median),\nsame units (added before the sigmoid)\n\nsmall = the paper's held command noise\n"
               "(variance 6.7e-4 on the command)")
        title = f"Task 2, {init} initialization: does supervised training under noise move networks toward RL?"
    else:
        txt = ("RENDERING TEST ONLY: no final RL set\nexists for this initialization yet.\ny: distance to the "
               "supervised (small-\nnoise) networks instead of RL.\ndotted line: median supervised to\nsupervised.\n\n"
               "Not a result.")
        title = f"Task 2, {init} initialization: RENDERING TEST (reference = supervised, not RL)"
    axes.flat[-1].text(0, 0.5, txt, fontsize=7, va="center")
    fig.suptitle(title, fontsize=8.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", f"{path}.png")


# key -> (title, y label, log scale)
FEATURES = {
    "t_enter_ms": ("Time to enter the target", "ms after the go cue", False),
    "peak_speed_cm_s": ("Peak hand speed", "cm/s", False),
    "path_ratio": ("Path curvature", "path length / straight distance", False),
    "final_dist_cm": ("Distance from target centre at trial end", "cm", True),
    "episode_reward": ("Test reward", "episode reward (sum over 5 s)", False),
    "effort": ("Total muscle effort", "sum of squared commands x time (s)", False),
    "u_hold": ("Mean muscle command, target hold", "mean command, last 0.5 s", False),
    "cocontraction_hold": ("Co-contraction, target hold", "sum over pairs of min(flexor, extensor)", False),
    "u_pre_go": ("Mean muscle command before go", "mean command, 100-200 ms", False),
    "cocontraction_pre_go": ("Co-contraction before go", "sum over pairs of min(flexor, extensor)", False),
    "push_start_disp_cm": ("Push in the start hold: hand displacement", "peak displacement (cm)", True),
    "push_start_du": ("Push in the start hold: command change", "peak |change of a muscle command|", True),
    "push_hold_disp_cm": ("Push in the target hold: hand displacement", "peak displacement (cm)", True),
    "push_hold_du": ("Push in the target hold: command change", "peak |change of a muscle command|", True),
    "noise_hand_rms_cm": ("Hand wobble under force noise, target hold", "RMS deviation (cm)", True),
    "noise_du_rms": ("Command wobble under force noise, target hold", "RMS command deviation", True),
    "pr_move": ("Dimensionality of activity during the reach", "participation ratio (0-400 ms after go)", False),
    "pr_trial": ("Dimensionality of activity, whole trial", "participation ratio", False),
    "mean_abs_h": ("Mean activity", "mean |hidden state| (a.u.)", False),
    "mean_abs_dh": ("Mean rate of change of activity", "mean |change per 10 ms step| (a.u.)", False),
    "hold_rho": ("Slowest decay of the recurrence, target hold", "largest |eigenvalue| of dF/dh", False),
    "hold_n_slow": ("Slow recurrent modes, target hold", "eigenvalues of dF/dh with modulus > 0.9", False),
    "hold_slow_max_freq_hz": ("Fastest oscillation among slow modes", "frequency of complex modes > 0.9 (Hz)", False),
    "hold_tau_slowest_s": ("Slowest time constant, target hold", "time constant (s), median over trials", True),
    "hold_B_norm": ("Sensory input gain, target hold", "norm of dF/ds (inputs scaled to typical size)", False),
    "hold_B_norm_arm": ("Arm-state input gain, target hold", "norm of dF/d(joint angles, velocities)", False),
    "hold_B_norm_target": ("Target-position input gain, target hold", "norm of dF/d(target), per cm", False),
    "w_change_input": ("Input weights moved from start", "Frobenius norm of change", False),
    "w_change_recurrent": ("Recurrent weights moved from start", "Frobenius norm of change", False),
    "w_change_output": ("Output weights moved from start", "Frobenius norm of change", False),
    "w_change_rel_recurrent": ("Recurrent weights moved, relative", "|change| / |starting weights|", False),
    "w_rec_change_eff_rank": ("Effective rank of the recurrent change", "participation ratio of singular values", False),
}
MAIN = ["t_enter_ms", "peak_speed_cm_s", "final_dist_cm", "effort", "cocontraction_hold", "push_hold_disp_cm",
        "push_hold_du", "noise_hand_rms_cm", "pr_move", "hold_n_slow", "hold_B_norm", "w_change_recurrent"]


def fig_features(feats, keys, init, path, ncol, note):
    import matplotlib.pyplot as plt
    style()
    order = ["sl", "n0.2", "n0.4", "n0.7", "rl"]
    xt = ["sup.", "sup.\n0.2", "sup.\n0.4", "sup.\n0.7", "RL"]
    nrow = int(np.ceil(len(keys) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.9 * ncol, 2.5 * nrow), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, key in zip(axes.flat, keys):
        title, ylab, logy = FEATURES[key]
        sl, rl_ = feats.get("sl", {}), feats.get("rl", {})
        for s in sl:
            if s in rl_:
                ax.plot([0, 4], [sl[s][key], rl_[s][key]], color="0.85", lw=0.5, zorder=1)
        for x, g in enumerate(order):
            v = np.array([r[key] for r in feats.get(g, {}).values()], float)
            v = v[np.isfinite(v)]
            if not len(v):
                continue
            ax.scatter(x + (rng.random(len(v)) - 0.5) * 0.3, v, s=9, color=SET_COLOR[g], alpha=0.85, lw=0, zorder=2)
            ax.plot([x - 0.3, x + 0.3], [np.median(v)] * 2, color="k", lw=1.6, zorder=3)
        ax.set_xticks(range(5), xt, fontsize=6.5)
        ax.set_xlim(-0.6, 4.6)
        if logy:
            ax.set_yscale("log")
        ax.set_title(title, fontsize=8)
        ax.set_ylabel(ylab, fontsize=7)
        ax.tick_params(axis="y", labelsize=6.5)
    for ax in axes.flat[len(keys):]:
        ax.axis("off")
    fig.text(0.5, 1.0, f"Task 2 (random reaches), {init} initialization. One dot per network (16 per set), black bar = "
             "median; grey lines join the same seed (supervised - RL). Deterministic policy, nominal arm, 256 test "
             "reaches;\npushes: 10 N for 50 ms; force noise: 2 N SD per axis per 10 ms. sup. = supervised (small held command "
             "noise); sup. X = supervised training with per-step noise of SD X added before the sigmoid." + note, ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("wrote", f"{path}.png")


# ------------------------------------------------------------------------------------------------ weights check
def init_check(init, seeds):
    """Max |difference| of the saved starting policy weights between cells of the same seed (shared start?)."""
    import exp36_features as f36
    out = {}
    for s in seeds:
        flats = {}
        for g, c in cells(init).items():
            p = CKPT / run_name(c, s) / "params_init.pkl"
            if (RES / f"{run_name(c, s)}.npz").exists() and p.exists():
                flats[g] = f36.flat_params(pickle.load(open(p, "rb"))[1])
        if len(flats) < 2:
            continue
        ref = next(iter(flats.values()))
        out[s] = {g: float(max(np.abs(f[k] - ref[k]).max() for k in ref if k in f and f[k].shape == ref[k].shape))
                  for g, f in flats.items()}
    return out


# ------------------------------------------------------------------------------------------------ main
def rl_noise_sd(group_runs):
    v = []
    for run in group_runs:
        p = CKPT / run / "codol_eval.json"
        if p.exists():
            v.append(json.loads(p.read_text())["std_after_go"])
    return np.percentile(v, [25, 50, 75]).tolist() if v else None


def main_init(init):
    print(f"\n===== {init} initialization", flush=True)
    groups, sigs, feats, runs = {}, {}, {}, {}
    for g, c in cells(init).items():
        for s in range(16):
            run = run_name(c, s)
            if not (RES / f"{run}.npz").exists():
                continue
            groups.setdefault(g, []).append(s)
            runs.setdefault(g, []).append(run)
            t0 = time.time()
            sigs[(g, s)] = load_signatures(run)
            feats.setdefault(g, {})[s] = json.loads((RES / f"{run}.json").read_text())
            print(f"  signatures {run}: {time.time() - t0:.1f} s", flush=True)
    print("networks per set:", {g: len(v) for g, v in groups.items()}, flush=True)
    if not groups:
        return
    sets = pair_sets(groups)
    D = distances(groups, sigs, sets)
    rt = retest(groups, sigs)
    has_rl = bool(groups.get("rl"))
    note = "" if has_rl else "\nRENDERING TEST: no final RL set for this initialization yet; no RL comparison exists."
    tag = init
    FIGS.mkdir(parents=True, exist_ok=True)
    if sets:
        fig_distances(D, sets, rt, init, FIGS / f"codol_distances_{tag}", note)
        ref = "rl" if has_rl else "sl"
        if has_rl or any(groups.get(f"n{lv}") for lv in LEVELS):
            fig_dose(D, groups, rl_noise_sd(runs.get("rl", [])) if has_rl else None, init,
                     FIGS / f"codol_noise_dose_{tag}", ref)
    keys = [k for k in FEATURES if any(np.isfinite(r.get(k, np.nan)) for g in feats for r in feats[g].values())]
    fig_features(feats, [k for k in MAIN if k in keys], init, FIGS / f"codol_features_{tag}", 4, note)
    fig_features(feats, keys, init, FIGS / f"codol_features_all_{tag}", 6, note)

    # tables for the record
    scalar = sorted({k for g in feats for r in feats[g].values() for k, v in r.items()
                     if isinstance(v, (int, float)) and not isinstance(v, bool)})
    with open(RES / f"features_{tag}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "set"] + scalar)
        for g in feats:
            for s, r in feats[g].items():
                w.writerow([r["run"], g] + [r.get(k, "") for k in scalar])
    summ = {m: {lab: dict(zip(["q25", "median", "q75"], np.percentile(pooled(D[m], ps), [25, 50, 75]).tolist()),
                          n_pairs=int(pooled(D[m], ps).size)) for lab, ps in sets if pooled(D[m], ps).size} for m in MEASURES}
    for m in rt:
        summ[m]["same network, other noise draw"] = dict(zip(["q25", "median", "q75"],
                                                             np.percentile(rt[m], [25, 50, 75]).tolist()),
                                                         n=int(rt[m].size))
    res = {"init": init, "cells": cells(init), "networks": {g: v for g, v in groups.items()},
           "rl_exploration_sd_q25_med_q75": rl_noise_sd(runs.get("rl", [])), "summary": summ,
           "starting_weights_max_abs_diff_across_cells": init_check(init, range(16)),
           "settings": dict(W_ALL=W_ALL, W_HOLD=W_HOLD, VEL_UNIT=VEL_UNIT, K_CTRL=K_CTRL, BASIS=BASIS)}
    (RES / f"compare_{tag}.json").write_text(json.dumps(res, indent=1))
    np.savez(RES / f"distances_{tag}.npz", **{f"{m}|{a}|{b}": v for m in D for (a, b), v in D[m].items()},
             **{f"retest|{m}": v for m, v in rt.items()})
    print(f"starting weights, max |difference| across cells per seed: "
          f"{ {s: max(v.values()) for s, v in res['starting_weights_max_abs_diff_across_cells'].items()} }")
    for m in MEASURES:
        print(f"{m:13s} " + " | ".join(f"{lab}: {summ[m][lab]['median']:.4g}" for lab in summ[m]), flush=True)


def main():
    global RES, SIG, FIGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--inits", default="project,paper")
    ap.add_argument("--res", default=str(RES), help="recordings folder (tests: a scratch folder)")
    ap.add_argument("--figs", default=str(FIGS))
    a = ap.parse_args()
    RES, FIGS = Path(a.res), Path(a.figs)
    SIG = RES / "sig"
    import platform
    print(json.dumps(dict(stage="codol_compare", inits=a.inits, W_ALL=W_ALL, W_HOLD=W_HOLD, VEL_UNIT=VEL_UNIT,
                          K_CTRL=K_CTRL, BASIS=BASIS, device=DEVICE, host=platform.node(),
                          python=platform.python_version())), flush=True)
    for init in a.inits.split(","):
        main_init(init)


if __name__ == "__main__":
    main()
