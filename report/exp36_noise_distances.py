"""Exp 36 follow-up: where do supervised networks trained under command noise sit relative to the RL and plain
supervised groups? Full distance values instead of only the nearest candidate.

Uses analyze_exp36's loading and distance functions and its convention: test network = second recording on the
same arm (or the altered arm), candidate = first nominal recording; same-seed pairs excluded. Five sets per measure:
  noise-trained to RL            test sl:base-noise -> cand rl:base
  noise-trained to supervised    test sl:base-noise -> cand sl:base
  RL to RL                       test rl:base       -> cand rl:base
  supervised to supervised       test sl:base       -> cand sl:base
  RL to supervised               test rl:base -> cand sl:base, pooled with test sl:base -> cand rl:base
Checks that the nearest candidate implied by the noise rows reproduces results/motornet/exp36/noise_rl_or_sl.json.
Writes results/motornet/exp36/noise_distances.{json,npz} and report/exp36_figs/noise_distances.{pdf,png}.
  sbatch jobs/py_cpu.sbatch report/exp36_noise_distances.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_exp36 as a36  # noqa: E402

BODIES = ["same", "inertia x2"]
SETS = {  # label -> list of (test group, candidate group); pairs pooled
    "noise-trained to RL": [("noise", "rl")],
    "noise-trained to supervised": [("noise", "sl")],
    "RL to RL": [("rl", "rl")],
    "supervised to supervised": [("sl", "sl")],
    "RL to supervised": [("rl", "sl"), ("sl", "rl")],
}
COLORS = {"noise-trained to RL": "#8e44ad", "noise-trained to supervised": "#8e44ad",
          "RL to RL": "#c0392b", "supervised to supervised": "#1f4e79", "RL to supervised": "0.45"}
FIG_MEAS = ["kinematic + EMG perturbation response", "feedback kernel (IV)", "InputDSA input response, with pushes",
            "trial-averaged kinematics and EMG", "representational geometry", "DSA"]
ND = "normalized squared difference"  # exp5 d_euclid: |a-b|^2 / (|a|^2 + |b|^2)
UNITS = {"pert_behavior": ND, "ctrl_emg_iv": ND, "behavior": ND, "ctrl_emg_ols": ND,
         "InputDSA_irf": "1 \u2212 CKA (input kernels)", "geometry": "1 − CKA", "pert_neural": "1 − CKA",
         "DSA": "eigenvalue Wasserstein", "InputDSA_A": "controllability distance"}


def unit_of(m):
    name = a36.MEAS[m][1]
    return "|hand wobble difference| (mm)" if name is None else UNITS[name.split("/")[0]]


def matrices(groups, data):
    """D[body][measure][(test group, cand group)] = (n_test x n_cand) distances, same-seed pairs NaN."""
    D = {}
    for body in BODIES:
        bkey = a36.BODIES[body][2]
        D[body] = {}
        for m, (cond, name, _) in a36.MEAS.items():
            D[body][m] = {}
            for tg, cg in {p for ps in SETS.values() for p in ps}:
                M = np.full((len(groups[tg]), len(groups[cg])), np.nan)
                for i, t in enumerate(groups[tg]):
                    for j, c in enumerate(groups[cg]):
                        if t.seed == c.seed:
                            continue
                        (sa, ma), (sb, mb) = data[(t, body)], data[(c, "same")]
                        M[i, j] = a36.posture_distance(ma, mb, bkey) if name is None else a36.distance(sa, sb, bkey, cond, name)
                D[body][m][(tg, cg)] = M
            print(f"{body:12s} {m}", flush=True)
    return D


def pooled(Dm, label):
    v = np.concatenate([Dm[p].ravel() for p in SETS[label]])
    return v[np.isfinite(v)]


def check_nearest(D, groups):
    """Nearest-candidate counts (noise test -> RL vs supervised) against the saved noise_rl_or_sl.json."""
    ref = json.loads((a36.OUT / "noise_rl_or_sl.json").read_text())["scores"]
    seeds_t = [n.seed for n in groups["noise"]]
    seeds_c = [n.seed for n in groups["rl"] + groups["sl"]]
    lab_c = np.array(["rl"] * len(groups["rl"]) + ["sl"] * len(groups["sl"]))
    out, ok = {}, True
    for body in BODIES:
        for m in a36.MEAS:
            Dc = np.concatenate([D[body][m][("noise", "rl")], D[body][m][("noise", "sl")]], 1)
            j = a36.nearest(Dc, seeds_t, seeds_c)
            k = int((lab_c[j[j >= 0]] == "rl").sum())
            same = k == ref[body][m]["correct"]
            ok &= same
            out[f"{body} | {m}"] = {"n_nearest_rl": k, "saved": ref[body][m]["correct"], "match": same}
            print(f"check {body:12s} {m:40s} {k:2d} vs saved {ref[body][m]['correct']:2d} {'ok' if same else 'MISMATCH'}")
    print(f"nearest-candidate check: {'all match' if ok else 'MISMATCH'}")
    return ok, out


def plot(D, path):
    import matplotlib
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                                "pdf.fonttype": 42})
    labels = list(SETS)
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharey=True)
    rng = np.random.default_rng(0)
    for ax, m in zip(axes.ravel(), FIG_MEAS):
        Dm = D["same"][m]
        for y, lab in enumerate(labels[::-1]):
            v = pooled(Dm, lab)
            ax.scatter(v, y + rng.uniform(-0.18, 0.18, len(v)), s=2, color=COLORS[lab], alpha=0.25, lw=0)
            q1, md, q3 = np.percentile(v, [25, 50, 75])
            ax.plot([q1, q3], [y, y], color="k", lw=1.6, solid_capstyle="butt")
            ax.plot([md], [y], "o", color="w", mec="k", ms=4, mew=1)
        rr = np.median(pooled(Dm, "RL to RL"))
        ax.axvline(rr, color="#c0392b", ls=":", lw=0.8)
        ax.set_title(a36.MEAS[m][2].replace(" (fit using pushes)", "\n(fit using pushes)")
                     .replace(" (InputDSA), pushes", "\n(InputDSA), pushes").replace(": ", ":\n"), fontsize=7.5)
        ax.set_xlabel(unit_of(m), fontsize=7)
        ax.set_xlim(left=0)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", color="0.92", lw=0.6)
    axes[0, 0].set_yticks(range(len(labels)), labels[::-1])
    axes[1, 0].set_yticks(range(len(labels)), labels[::-1])
    fig.suptitle("Distances between networks, same arm (test = second recording, candidate = first recording; "
                 "same-seed pairs excluded)\ndots: network pairs; bar: middle 50 %; circle: median; "
                 "dotted line: median RL to RL", fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200)
    plt.close(fig)


def main():
    groups = {"rl": a36.parse_spec("rl:base:0-15"), "sl": a36.parse_spec("sl:base:0-15"),
              "noise": a36.parse_spec("sl:base-noise:0-15")}
    nets = [n for g in groups.values() for n in g]
    missing = a36.missing_files(nets, nets)
    if missing:
        sys.exit(f"missing signature files: {missing}")
    data = {(n, b): a36.load(n, b) for n in nets for b in ["same", "inertia x2"]}
    D = matrices(groups, data)
    ok, chk = check_nearest(D, groups)
    summ = {body: {m: {"unit": unit_of(m), "label": a36.MEAS[m][2], **{
        lab: dict(zip(["q25", "median", "q75"], np.percentile(pooled(D[body][m], lab), [25, 50, 75]).tolist()),
                  n_pairs=int(pooled(D[body][m], lab).size)) for lab in SETS}} for m in a36.MEAS} for body in BODIES}
    res = {"sets": {k: [f"test {t} -> candidate {c}" for t, c in v] for k, v in SETS.items()},
           "groups": {g: [n.tag for n in v] for g, v in groups.items()},
           "rule": "test = second recording (same arm) or altered arm recording 0; candidate = nominal recording 1; "
                   "same-seed pairs excluded; RL to supervised pools both directions",
           "nearest_check_all_match": ok, "nearest_check": chk, "summary": summ}
    (a36.OUT / "noise_distances.json").write_text(json.dumps(res, indent=1))
    np.savez(a36.OUT / "noise_distances.npz",
             **{f"{body}|{m}|{tg}->{cg}": M for body in D for m in D[body] for (tg, cg), M in D[body][m].items()})
    plot(D, a36.FIGS / "noise_distances")
    for body in BODIES:
        print(f"\n== {body} (medians)")
        for m in a36.MEAS:
            print(f"{a36.MEAS[m][2][:55]:55s} " + "  ".join(f"{summ[body][m][lab]['median']:.4g}" for lab in SETS))
    print("wrote", a36.OUT / "noise_distances.json", a36.FIGS / "noise_distances.png")


if __name__ == "__main__":
    main()
