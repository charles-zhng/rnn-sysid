"""Experiment 55, round r5_newnd: compare the feedback filter by its frequency response instead of lag by lag.

Question: does the frequency response rescue the 30 ms result of the delay-aligned filter? The magnitude |G(w)| of a
filter is unchanged by a pure delay (G(w) e^{-iwd}), so if the 30 ms networks differ from the no-delay networks only by
a delay (phase), magnitude-only comparison should assign them to their own learner.

Kernel. Same fit as report/codol_compare.compute_signatures ("fb_filter|0": force-noise recording 0, deviations from
the unperturbed reach, steps W_HOLD, rl.obf_fit OLS on the orthonormal basis), recomputed from each recording without
the truncation to K_CTRL = 10 lags, i.e. all T_SAVE = 150 lags (1.5 s) of the fitted kernel G[lag, 6 commands,
4 sensory channels]. Its first 10 lags equal the saved signature (asserted).

Variants (distance = exp5 d_euclid, sum|a-b|^2 / (sum|a|^2 + sum|b|^2), on the arrays below; all 6 x 4 channels):
  mag_full     |FFT| of the 150-lag kernel per channel pair, zero-padded to NFFT = 512, two-sided (all bins)
  mag_k10      |FFT| of the saved 10-lag kernel, n = 10, two-sided (the literal "FFT of the stored kernel"; the
               10-lag window cuts off the last d lags of a delayed network's response, so this is not delay-invariant)
  cplx_full_delay_removed   FFT of the 150-lag kernel x e^{+iwd} (the network's own delay d removed); by Parseval
               this equals d_euclid of the time-domain kernels shifted back by d on the full window (checked)
  cplx_full    FFT of the 150-lag kernel, no delay removed (= unshifted full-window kernel; reference)
Existing time-domain distances, recomputed here for the same tests: filter (unshifted, 10 lags; exp55 "filter") and
filter_aligned (shifted back by the delay, common window 10 - max(d_a, d_b); exp55 "filter_aligned"); both must equal
the distance matrices in summary_r5_d10u60k_30_vs_new_nodelay.json (asserted).

Tests (same seed = same starting weights, excluded as nearest neighbour):
  A        each SL 10 / 30 ms network, candidates SL 0 + RL 0 + RL 10 + RL 30; correct if nearest is SL 0
  mirror   each RL 10 / 30 ms network, candidates RL 0 + SL 0 + SL 10 + SL 30; correct if nearest is RL 0
  nodelay  each delayed network, candidates SL 0 + RL 0 only; correct if nearest has the same learner
  test1    leave-one-out within one delay (SL d + RL d), correct if same learner (sanity: does the variant separate
           the learners at all)
Writes results/motornet/exp55/r2/freqresp_r5_newnd.json.
    python scripts/exp55_freqresp.py
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for sub in ("scripts", "report", "experiments"):
    sys.path.insert(0, str(ROOT / sub))
import exp55_delay as x55  # noqa: E402

ROUND = "r5_newnd"
NFFT = 512
OUT_NAME = "freqresp_r5_newnd.json"
VARIANTS = ("filter", "filter_aligned", "mag_full", "mag_k10", "cplx_full_delay_removed", "cplx_full")


def full_kernel(z):
    """The fb_filter|0 fit of codol_compare.compute_signatures, all T_SAVE lags."""
    from rnn_sysid import realistic as rl
    import codol_compare as cc
    import codol_measure as cm
    ref = np.repeat(np.arange(8), cm.K_NOISE)
    co_u = z["co__u"]
    s0 = cc.sensory(z["co__hand"], z["co__hand_vel"])
    phi = rl.basis_irfs(**cc.BASIS, L=cm.T_SAVE)
    k = "co_noise0"
    ds = cc.sensory(z[f"{k}__hand"], z[f"{k}__hand_vel"]) - s0[ref]
    du = (z[f"{k}__u"] - co_u[ref]).astype(np.float64)
    du1 = np.concatenate([np.zeros_like(du[:, :1]), du], 1)
    return rl.obf_fit(du1, ds, cc.W_HOLD[0], cc.W_HOLD[1], phi, "ols", None, None, 1e-3)


def recording_path(folder, d, run):
    if folder == x55.LIB_SIG:
        raise ValueError("round r5_newnd uses no library networks")
    return x55.delay_dir(d) / f"{run}.npz"


def main():
    import codol_compare as cc
    import exp5_discrimination as e5
    import analyze_exp36 as a36
    x55.configure(ROUND)
    print(json.dumps(dict(stage="exp55 freqresp", round=ROUND, host=platform.node(), nfft=NFFT)), flush=True)
    nets = [(g, lr, d, x55.run_name(cell, s), s, folder) for g, lr, d, cell, seeds, folder in x55.GROUPS for s in seeds]
    N = len(nets)
    lab = np.array([n[0] for n in nets])
    lrn = np.array([n[1] for n in nets])
    dl = np.array([n[2] for n in nets])
    seed = np.array([n[4] for n in nets])
    mask = seed[:, None] != seed[None, :]
    idx = {g: np.where(lab == g)[0] for g in x55.GN}
    t0 = time.time()
    sigs, G = [], []
    for g, lr, d, run, s, folder in nets:
        sig = x55.signature(folder, d, run)
        Gf = full_kernel(np.load(recording_path(folder, d, run)))
        assert np.allclose(Gf[:cc.K_CTRL], sig["fb_filter|0"], rtol=1e-6, atol=1e-10), run
        sigs.append(sig)
        G.append(Gf)
    G = np.stack(G)                                                    # [N, 150, 6, 4]
    L = G.shape[1]
    print(f"kernels {G.shape} in {time.time() - t0:.0f} s; first {cc.K_CTRL} lags equal the saved signatures", flush=True)
    w = 2 * np.pi * np.fft.fftfreq(NFFT)                               # rad / step
    F = np.fft.fft(G, NFFT, axis=1)                                    # [N, NFFT, 6, 4]
    F10 = np.fft.fft(np.stack([s["fb_filter|0"] for s in sigs]), axis=1)
    Fdr = F * np.exp(1j * w[None, :, None, None] * dl[:, None, None, None])
    feats = {"mag_full": np.abs(F), "mag_k10": np.abs(F10), "cplx_full_delay_removed": Fdr, "cplx_full": F}

    def deu(a, b):   # exp5 d_euclid for real or complex arrays
        a, b = np.ravel(a), np.ravel(b)
        return float(np.sum(np.abs(a - b) ** 2) / (np.sum(np.abs(a) ** 2) + np.sum(np.abs(b) ** 2)))

    D = {}
    for v in VARIANTS:
        M = np.full((N, N), np.nan)
        for i in range(N):
            for j in range(i + 1, N):
                if v == "filter":
                    x = cc.distance("fb_filter", sigs[i], sigs[j], 0, 0)
                elif v == "filter_aligned":
                    x = x55.aligned_distance("filter_aligned", sigs[i], sigs[j], int(dl[i]), int(dl[j]))
                else:
                    x = deu(feats[v][i], feats[v][j])
                M[i, j] = M[j, i] = x
        D[v] = M
    # checks: existing matrices reproduced; Parseval equivalence of the delay-removed spectrum with shifted kernels
    summ = json.loads((x55.OUT / x55.CFG["summary"]).read_text())
    for v in ("filter", "filter_aligned"):
        S = np.array(summ["measures"][v]["distance_matrix"], float)
        off = ~np.eye(N, dtype=bool)
        assert np.allclose(D[v][off], S[off], rtol=1e-9), v
    tail = [float(np.sum(G[i, :dl[i]] ** 2) / np.sum(G[i] ** 2)) for i in range(N)]
    # e^{+iwd} wraps lags 0..d-1 to the end of the NFFT window instead of dropping them; compare with that kept
    wrapped = np.zeros((N, NFFT, 6, 4))
    for i in range(N):
        wrapped[i] = np.roll(np.concatenate([G[i], np.zeros((NFFT - L, 6, 4))]), -dl[i], axis=0)
    par = max(abs(deu(wrapped[i], wrapped[j]) - D["cplx_full_delay_removed"][i, j])
              for i in range(N) for j in range(i + 1, N))
    assert par < 1e-9, par
    print(f"Parseval check max |diff| {par:.1e}; energy of lags < d (wrapped by e^(iwd)) max "
          f"{max(tail):.3f} of the kernel's energy", flush=True)

    def cp(k, n):
        return [100 * x for x in a36.clopper_pearson(k, n)]

    def test(M, tests, cands, correct):
        out = {}
        cidx = np.concatenate([idx[g] for g in cands])
        for tg in tests:
            per = []
            for i in idx[tg]:
                j = x55.nearest_idx(M, i, cidx, mask)
                per.append({"run": nets[i][3], "nearest": nets[j][3], "nearest_group": str(lab[j]),
                            "nearest_dist": float(M[i, j]), "correct": bool(correct(i, j))})
            k = sum(p["correct"] for p in per)
            out[tg] = {"correct": k, "n": len(per), "pct": 100 * k / len(per), "ci95_pct": cp(k, len(per)),
                       "nearest_group_counts": {g: sum(p["nearest_group"] == g for p in per) for g in cands},
                       "group_level_pooled_pair_median": {
                           g: float(np.median([M[i, x] for i in idx[tg] for x in idx[g] if mask[i, x]]))
                           for g in cands},
                       "per_network": per}
        return out

    SLt = [x55.gname("sl", d) for d in x55.DELAYS]
    RLt = [x55.gname("rl", d) for d in x55.DELAYS]
    res = {"rule": __doc__, "round": ROUND, "nfft": NFFT, "kernel_lags": L, "groups": {g: [nets[i][3] for i in idx[g]]
                                                                                     for g in x55.GN},
           "checks": {"first_10_lags_equal_saved_signature": True,
                      "filter_and_filter_aligned_equal_summary_matrices": True,
                      "parseval_delay_removed_vs_shifted_kernel_max_abs_diff": par,
                      "energy_fraction_lags_below_delay_max": max(tail),
                      "energy_fraction_lags_below_delay_per_group": {
                          g: float(np.median([tail[i] for i in idx[g]])) for g in x55.GN}},
           "variants": {}}
    for v in VARIANTS:
        M = D[v]
        r = {"distance_matrix": M.tolist(),
             "A": test(M, SLt, ["SL 0 ms", "RL 0 ms"] + RLt, lambda i, j: lab[j] == "SL 0 ms"),
             "mirror": test(M, RLt, ["RL 0 ms", "SL 0 ms"] + SLt, lambda i, j: lab[j] == "RL 0 ms"),
             "nodelay": test(M, SLt + RLt, ["SL 0 ms", "RL 0 ms"], lambda i, j: lrn[j] == lrn[i])}
        if v not in ("filter_aligned", "cplx_full_delay_removed"):   # within-delay test needs no alignment
            r["test1"] = {}
            for d in (0,) + x55.DELAYS:
                gs = [x55.gname("sl", d), x55.gname("rl", d)]
                r["test1"][f"{10 * d} ms"] = test(M, gs, gs, lambda i, j: lrn[j] == lrn[i])
        res["variants"][v] = r
        print(f"\n=== {v}", flush=True)
        for t in ("A", "mirror", "nodelay") + (("test1",) if "test1" in r else ()):
            items = r[t].items() if t != "test1" else [(f"{k} {g}", x) for k, tt in r[t].items() for g, x in tt.items()]
            for g, x in items:
                print(f"{t:7s} {g:16s} {x['correct']}/{x['n']} nearest {x['nearest_group_counts']}", flush=True)
    out = x55.OUT / OUT_NAME
    out.write_text(json.dumps(res, indent=1, default=float))
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
