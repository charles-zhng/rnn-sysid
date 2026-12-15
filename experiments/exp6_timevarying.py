"""Experiment 6: identification when the controller's dynamics change during the movement (arm reach).

A trained GRU controller performs center-out reaches (8 targets; go cue at step 100, movement
~110-210 ms) with perturbations, persistent upstream drive and private neural noise. The controller's
local dynamics depend on the operating point: they change along the movement (time from the go cue)
and between targets. Truth: the time-varying sensory-to-neural kernel per target,
    dh[t+1] = sum_k G[t, k] ds[t-k],   G[t, k] = A_t ... A_{t-k+1} B_{t-k}
(mean controller Jacobians over the visited states of each target and time), scored over the first
K = 10 lags (100 ms) at every response time.

All units are recorded without recording noise, so the comparison isolates time variation; the
controller runs with and without upstream drive + private neural noise (clean / noisy). State-space
regression in the probe-excited subspace V (z = V'dh): z[t+1] = A z[t] + B ds[t], OLS or IV
(perturbation-history instruments), fitted
  global     once over the whole trial, all targets pooled (how DSA / InputDSA / DMDc are applied);
  phase      per movement phase (pre-go hold, reach, post-reach hold), targets pooled;
  phasedir   per phase and target (simple alternative);
  tv         time-varying: A(t, g), B(t, g) at every time step and target from the trial ensemble
             (trials aligned to the go cue, samples pooled over t +- 20 ms);
  tvadapt    tv with the pooling window (+-2..20 steps) chosen at every (target, time) by held-out
             one-step error on separate trials (principled alternative).
InputDSA (global, per phase) is the standard latent-model baseline. Two perturbation sets: sensory
probes on all channels (ideal) and cursor jitter + hand-force noise (feasible in vivo).

Writes results/exp6_timevarying/gru{size}_{regime}_s{seed}.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from rnn_sysid import arm, armexp
from rnn_sysid import realistic as rl
from rnn_sysid.estimators import dsa_tuning as dt
from rnn_sysid.linear import ar1_drive

OUT = Path(__file__).resolve().parents[1] / "results" / "exp6_timevarying"
T = 260
PHASES = {"pre": (70, 100), "reach": (100, 140), "post": (160, 259)}
WINDOWS = list(PHASES.values()) + [(140, 160)]     # the reach-to-hold gap gets its own window
K = 10                                             # scored kernel length (100 ms)
TS = np.arange(75, 255)                            # response times scored
SIGMA_Q, TAU_Q, EPS = 0.02, 0.2, 0.005
NOISE = {"clean": (0.0, 0.0), "noisy": (SIGMA_Q, EPS)}   # (upstream drive sigma, private neural noise)
PERTS = {"probe6": {"probe": 0.05}, "cursor+force": {"cursor": 0.002, "force": 3.0}}
PERTS_STRONG = {"cursor+force_x3": {"cursor": 0.005, "force": 10.0}}
RIDGE = 1e-6
SV_REL = 1e-4
W_TV = 2
W_ADAPT = (2, 5, 10, 20)
RIDGE_TV = 1e-3


def gen(sys_, N, key, pert, seed, sigma_q, eps_sd):
    n = sys_.n
    kp, kc, kf, kq, ke, kg = jax.random.split(key, 6)
    dirs = jnp.arange(N, dtype=jnp.int32) % 8
    p = pert.get("probe", 0.0) * jnp.asarray(arm.PROBE_SCALE) * jax.random.normal(kp, (N, T, arm.M_SENS))
    c = pert.get("cursor", 0.0) * jax.random.normal(kc, (N, T, 2))
    f = pert.get("force", 0.0) * jax.random.normal(kf, (N, T, 2))
    q = jnp.asarray(ar1_drive(kq, N, T, 1, TAU_Q, sigma_q), jnp.float32)
    G = np.random.default_rng(seed).normal(size=(n, 1)); G /= np.linalg.norm(G)
    eps = eps_sd * jax.random.normal(ke, (N, T, n))
    spec = armexp.broadcast_spec(sys_, T, N, angle_index=dirs, p=p, cursor=c, force=f, q=q, eps=eps,
                                 G=jnp.broadcast_to(jnp.asarray(G, jnp.float32), (N, n, 1)))
    o = armexp.run_batches(sys_, T, spec, jax.random.split(kg, N))
    cols = [np.asarray(x) for x, k in ((p, "probe"), (c, "cursor"), (f, "force")) if pert.get(k)]
    return np.asarray(dirs), np.concatenate(cols, -1), o


def tv_truth(sys_, o, dirs, n_per=16):
    """Mean Jacobians per (target, time) over n_per trials: A [8, T, n, n], B [8, T, n, m]."""
    obs_in = o["obs"].copy()
    obs_in[..., arm.SENS] = o["s"]
    f = jax.jit(jax.vmap(jax.vmap(lambda hh, oo: arm.controller_jacobians(sys_.ctrl, hh, oo))))
    A_all, B_all = [], []
    for g in range(8):
        sel = np.where(dirs == g)[0][:n_per]
        As, Bs = [], []
        for t0 in range(0, T, 20):
            A, B = f(jnp.asarray(o["h"][sel, t0:t0 + 20]), jnp.asarray(obs_in[sel, t0:t0 + 20]))
            As.append(np.asarray(A.mean(0), np.float64)); Bs.append(np.asarray(B.mean(0), np.float64))
        A_all.append(np.concatenate(As)); B_all.append(np.concatenate(Bs))
    return np.stack(A_all), np.stack(B_all)


def response_subspace(dh, Z, rel=SV_REL):
    """Neural directions reached by the perturbations at any lag: left singular vectors of the
    first-stage coefficients (instrument history -> dh, instruments standardized) with singular value
    above rel x the largest. Unlike a variance threshold, the small immediate (one-step) response
    directions are kept alongside the large slow ones."""
    D = dh.reshape(-1, dh.shape[-1]); Zf = Z.reshape(-1, Z.shape[-1])
    Zf = Zf / Zf.std(0)
    Gz = np.linalg.lstsq(Zf, D, rcond=None)[0].T            # [n, dz*L]
    U, sv, _ = np.linalg.svd(Gz, full_matrices=False)
    return U[:, sv > rel * sv[0]]


def center_cond(x, dirs):
    x = np.asarray(x, np.float64)
    mu = np.stack([x[dirs == g].mean(0) for g in range(8)])
    return x - mu[dirs]


def errs_vs_time(G_est, G_true):
    """Relative kernel error per response time, pooled over targets."""
    num = np.sum((G_est - G_true) ** 2, axis=(0, 2, 3, 4))
    den = np.sum(G_true ** 2, axis=(0, 2, 3, 4))
    return np.sqrt(num / den)


def kernels_from_operators(Ag, Bg, V):
    """Ag [8, T, k, k], Bg [8, T, k, m] fitted operators along time -> kernels [8, nTS, K, n, m]."""
    return np.stack([rl.tv_kernel_truth(Ag[g], Bg[g], V, TS, K) for g in range(len(Ag))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--regime", default="base")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n-trials", type=int, default=2000)
    ap.add_argument("--strong", action="store_true", help="only the 3x cursor + force condition, with input & noise")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"gru{a.size}_{a.regime}_s{a.seed}"
    t_start = time.time()
    log = lambda msg: print(f"[{time.time()-t_start:6.0f}s] {msg}", flush=True)
    sys_ = armexp.ArmSystem.load(a.size, a.regime, a.seed)
    n = sys_.n
    summ = {"size": a.size, "regime": a.regime, "seed": a.seed, "n": n, "phases": PHASES, "K": K, "ts": TS.tolist(),
            "n_trials": a.n_trials, "results": {}}
    psi_const = np.ones((8, T, 1))
    noise_set, pert_set = (({"noisy": NOISE["noisy"]}, PERTS_STRONG) if a.strong else (NOISE, PERTS))
    if a.strong:
        tag += "_strong"
    for (nname, (sq, es)), (pname, pert) in itertools.product(noise_set.items(), pert_set.items()):
        dirs, zp, o = gen(sys_, a.n_trials, jax.random.PRNGKey(5), pert, a.seed, sq, es)
        pname = f"{nname}/{pname}"
        A_t, B_t = tv_truth(sys_, o, dirs)
        fn = o["finger"]
        cond_mean_finger = np.stack([fn[dirs == g].mean(0) for g in range(8)])
        summ.setdefault("hand_speed_mps", (np.linalg.norm(np.diff(cond_mean_finger, axis=1), axis=-1).mean(0) / 0.01).tolist())
        dh, ds = center_cond(o["h"], dirs), center_cond(o["s"], dirs)
        Gt = np.stack([rl.tv_kernel_truth(A_t[g], B_t[g], np.eye(n), TS, K) for g in range(8)])
        G_hold = Gt[:, (TS >= 200) & (TS < 255)].mean(1, keepdims=True)
        G_pool = Gt.mean(0, keepdims=True)
        L0 = int(np.ceil((n + arm.M_SENS) / zp.shape[-1])) + 4          # enough history to reach all n units
        V = response_subspace(dh[:, 71:260], rl.lagged(zp, 0, T, range(L0))[:, 70:259])
        k = V.shape[1]
        L = int(np.ceil((k + arm.M_SENS) / zp.shape[-1])) + 4          # instruments >= regressors
        Zl = rl.lagged(zp, 0, T, range(L))                                # [N, T, dz*L]
        zt = dh @ V
        X = np.concatenate([zt[:, :T], ds], -1)                           # X[t] = [z[t], ds[t]]
        Y = zt[:, 1:T + 1]                                                # Y[t] = z[t+1]
        res = {"k": int(k), "instrument_lags": L,
               "truth_change_vs_hold": errs_vs_time(G_hold, Gt).tolist(),
               "truth_target_spread": errs_vs_time(G_pool, Gt).tolist(),
               "subspace_floor": errs_vs_time(np.einsum("ij,gtkjm->gtkim", V @ V.T, Gt), Gt).tolist()}
        log(f"{pname}: k={k} L={L}; truth vs hold kernel: " + _phase_mean(np.array(res["truth_change_vs_hold"])))
        curves = {}

        def operators(fits):
            """fits: list of (t0, t1, target or None, Theta [k, k+m, Q], psi) -> Ag, Bg [8, T, ...]."""
            Ag = np.zeros((8, T, k, k)); Bg = np.zeros((8, T, k, arm.M_SENS))
            for t0, t1, gsel, Th, psi in fits:
                for g in (range(8) if gsel is None else [gsel]):
                    M = np.einsum("ipq,tq->tip", Th, psi[g, t0:t1])
                    Ag[g, t0:t1], Bg[g, t0:t1] = M[..., :k], M[..., k:]
            for g in range(8):          # times before the first window keep its operators
                Ag[g, :70], Bg[g, :70] = Ag[g, 70], Bg[g, 70]
            return Ag, Bg

        for method in ("iv", "ols"):
            reg = lambda sel, t0, t1, psi: rl.lpv_regress(X[sel], Y[sel], Zl[sel], dirs[sel], psi, t0, t1, method, RIDGE)
            allt = np.ones(len(dirs), bool)
            fits = [(70, 259, None, reg(allt, 70, 259, psi_const), psi_const)]
            curves[f"global_{method}"] = errs_vs_time(kernels_from_operators(*operators(fits), V), Gt)
            fits = [(t0, t1, None, reg(allt, t0, t1, psi_const), psi_const) for t0, t1 in WINDOWS]
            curves[f"phase_{method}"] = errs_vs_time(kernels_from_operators(*operators(fits), V), Gt)
            fits = [(t0, t1, g, reg(dirs == g, t0, t1, psi_const), psi_const) for t0, t1 in WINDOWS for g in range(8)]
            curves[f"phasedir_{method}"] = errs_vs_time(kernels_from_operators(*operators(fits), V), Gt)
            # time-varying: per target and time step, trials pooled over [t - W, t + W]
            reg_tv = lambda sel, t0, t1: rl.lpv_regress(X[sel], Y[sel], Zl[sel], dirs[sel], psi_const, t0, t1, method, RIDGE_TV)
            fits = [(t, t + 1, g, reg_tv(dirs == g, t - W_TV, t + W_TV + 1), psi_const)
                    for g in range(8) for t in range(70, 259)]
            curves[f"tv_{method}"] = errs_vs_time(kernels_from_operators(*operators(fits), V), Gt)
            # adaptive: per (target, time) the pooling window is chosen by held-out one-step error
            fits, chosen_w = [], np.zeros((8, T))
            fit_tr = (np.arange(len(dirs)) // 8) % 5 != 0                 # 80 / 20 trial split
            for g in range(8):
                tr, va = (dirs == g) & fit_tr, (dirs == g) & ~fit_tr
                for t in range(70, 259):
                    best = None
                    for w in W_ADAPT:
                        t0, t1 = max(70, t - w), min(259, t + w + 1)
                        Th = reg_tv(tr, t0, t1)
                        M = Th[..., 0]
                        r = Y[va, t] - X[va, t] @ M.T
                        e = float(np.sum(r ** 2))
                        if best is None or e < best[0]:
                            best = (e, w, t0, t1)
                    chosen_w[g, t] = best[1]
                    fits.append((t, t + 1, g, reg_tv(dirs == g, best[2], best[3]), psi_const))
            curves[f"tvadapt_{method}"] = errs_vs_time(kernels_from_operators(*operators(fits), V), Gt)
            res[f"adaptive_window_{method}"] = chosen_w.mean(0).tolist()
            log(f"{pname}/{method}: " + " ".join(f"{kk}={_phase_mean(v)}" for kk, v in curves.items() if kk.endswith(method)))
        # InputDSA on all recorded units (latent order 2k, 2 delays), global and per phase
        try:
            for scope, wins in (("global", [(70, 259)]), ("phase", WINDOWS)):
                Gd = np.zeros_like(Gt)
                for t0, t1 in wins:
                    md = dt.fit(dh[:, t0:t1 + 1], ds[:, t0:t1], 2, min(2 * k, 2 * n), 1e-4, "n4sid")
                    Gd[:, (TS >= t0) & (TS < t1)] = dt.latent_irf(md, K)
                curves[f"{scope}_InputDSA"] = errs_vs_time(Gd, Gt)
        except Exception as e:  # noqa: BLE001
            res["InputDSA_error"] = repr(e)[:300]
        res["curves"] = {kk: v.tolist() for kk, v in curves.items()}
        res["phase_means"] = {kk: {ph: float(np.mean(v[(TS >= t0) & (TS < t1)])) for ph, (t0, t1) in PHASES.items()}
                              for kk, v in curves.items()}
        summ["results"][pname] = res
        log(f"{pname}: InputDSA " + " ".join(f"{kk}={_phase_mean(v)}" for kk, v in curves.items() if "InputDSA" in kk))
        (OUT / f"{tag}.json").write_text(json.dumps(summ, indent=1, default=float))
    summ["runtime_s"] = time.time() - t_start
    (OUT / f"{tag}.json").write_text(json.dumps(summ, indent=1, default=float))
    log("done")


def _phase_mean(v):
    return "/".join(f"{np.mean(v[(TS >= t0) & (TS < t1)]):.3f}" for t0, t1 in PHASES.values())


if __name__ == "__main__":
    main()
