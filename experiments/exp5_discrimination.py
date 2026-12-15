"""Experiment 5: can a method tell which computational model a recording came from?

18 trained GRU arm controllers in 6 classes (size 64 / 256 x training regime base / lowfb / highfb,
3 seeds each). Each controller in turn plays the "animal": a simulated recording of center-out
reaches + holds (8 targets, 1000 trials) from 32 randomly chosen units with additive noise (noise
ratio 1 per 10 ms bin), with kinematics and muscle commands (EMG), under upstream drive and private
neural noise. Experimental options:
  natural   no perturbation;
  cursor    visual cursor jitter (2 mm white);
  force     hand-force noise through a manipulandum (3 N white);
  stim      white input into 10 % of units (opto / microstimulation);
  all       cursor + force + stim.
The animal is recorded on its own body or on an altered one (segment inertia x 1.5), while the model
library is always simulated on the nominal body with a fresh recording (new units, noise, trials).

--stage sim      one controller: simulate every recording and compute its signatures (per phase:
                 pre-go hold 0.7-1.0 s, reach 1.0-1.4 s, post-reach hold 1.6-2.6 s).
--stage compare  all controllers: distances between animal and library recordings per signature,
                 1-nearest-neighbour class identification with the animal's own network excluded.

Writes results/motornet/exp5_discrimination/sig/gru{size}_{regime}_s{seed}.npz and .../compare.json (the arm is the
JAX MotorNet port; the MuJoCo-era results stay in results/exp5_discrimination/).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from rnn_sysid import arm, armexp
from rnn_sysid import realistic as rl
from rnn_sysid.linear import ar1_drive

OUT = Path(__file__).resolve().parents[1] / "results" / "motornet" / "exp5_discrimination"
T = 260
PHASES = {"pre": (70, 100), "reach": (100, 140), "post": (160, 259)}
N_TRIALS, N_REC, NOISE = 1000, 32, 1.0
SIGMA_Q, TAU_Q, EPS = 0.02, 0.2, 0.005
CURSOR, FORCE, STIM, STIM_FRAC = 0.002, 3.0, 0.02, 0.1
MOTOR_ADD, MOTOR_MULT = 0.0, 0.0   # motor noise (exp20): additive SD and signal-dependent SD per unit command
MOTOR_TAU, MOTOR_RHO = 0.0, 0.0    # exp21: motor-noise AR(1) time constant (s) and correlation shared across muscles
MEAS_EMG, MEAS_ANGLE, MEAS_HAND = 0.0, 0.0, 0.0   # exp21 measurement noise: EMG (x each muscle's SD), joint angle
                                                   # (rad; velocity gets its difference / 10 ms), hand position (m)
FB_GAIN = 1.0      # exp22: controller receives nominal obs + FB_GAIN * (actual - nominal); 0 = open loop
REPLAY = None      # [8, T, obs] noise-free nominal observations per target, set by run_sim when FB_GAIN != 1
REFLEX = 0.0     # spinal stretch-reflex gain (exp18); when > 0 the recorded EMG is controller command + reflex
CONDS = {"natural": {}, "cursor": {"cursor": 1}, "force": {"force": 1}, "stim": {"stim": 1},
         "all": {"cursor": 1, "force": 1, "stim": 1}}
BODIES = {"nominal": {}, "altered": {"inertia_scale": 1.5}}
CONTROLLERS = [(s, r, sd) for s, seeds in ((64, (0, 1, 2)), (256, (20, 21, 22))) for r in ("base", "lowfb", "highfb")
               for sd in seeds]
K_FIR, K_CTRL = 20, 10
SLOW_FAMILIES, SLOW_CONDS = (), ()     # all distances are fast enough for every condition
BASIS = dict(taps=4, n_lag=6, a=0.9)


def tag_of(size, regime, seed):
    return f"gru{size}_{regime}_s{seed}"


# ---------------------------------------------------------------------------
# simulation
# ---------------------------------------------------------------------------

def simulate(sys_, cond, key, stim_idx, drive_dir):
    n, N = sys_.n, N_TRIALS
    kc, kf, ks, kq, ke, kg = jax.random.split(key, 6)
    dirs = jnp.arange(N, dtype=jnp.int32) % 8
    c = cond.get("cursor", 0) * CURSOR * jax.random.normal(kc, (N, T, 2))
    f = cond.get("force", 0) * FORCE * jax.random.normal(kf, (N, T, 2))
    stim = cond.get("stim", 0) * STIM * jax.random.normal(ks, (N, T, len(stim_idx)))
    eps = (EPS * jax.random.normal(ke, (N, T, n))).at[:, :, stim_idx].add(stim)
    q = jnp.asarray(ar1_drive(kq, N, T, 1, TAU_Q, SIGMA_Q), jnp.float32)
    spec = armexp.broadcast_spec(sys_, T, N, angle_index=dirs, cursor=c, force=f, eps=eps, q=q,
                                 G=jnp.broadcast_to(jnp.asarray(drive_dir, jnp.float32), (N, n, 1)),
                                 reflex_gain=jnp.full((N,), REFLEX, jnp.float32),
                                 motor=motor_noise(jax.random.fold_in(key, 99), N),
                                 motor_add=jnp.full((N,), MOTOR_ADD, jnp.float32),
                                 motor_mult=jnp.full((N,), MOTOR_MULT, jnp.float32),
                                 **({} if FB_GAIN == 1.0 else dict(
                                     replay_obs=jnp.asarray(REPLAY, jnp.float32)[dirs], use_replay_s=jnp.ones((N,), bool),
                                     fb_gain=jnp.full((N,), FB_GAIN, jnp.float32))))
    o = armexp.run_batches(sys_, T, spec, jax.random.split(kg, N))
    pert = {"cursor": np.asarray(c), "force": np.asarray(f), "stim": np.asarray(stim)}
    return np.asarray(dirs), o, pert


def motor_noise(key, N):
    """Unit-variance motor noise [N, T, 6]: white, or AR(1) with time constant MOTOR_TAU and a share MOTOR_RHO of
    variance common to all muscles."""
    m = np.asarray(jax.random.normal(key, (N, T, 6)))      # same draws as exp20 when white and independent
    k2 = jax.random.fold_in(key, 1)
    if MOTOR_RHO:
        m = np.sqrt(1 - MOTOR_RHO) * m + np.sqrt(MOTOR_RHO) * np.asarray(jax.random.normal(k2, (N, T, 1)))
    if MOTOR_TAU:
        a = np.exp(-0.01 / MOTOR_TAU)
        for t in range(1, T):
            m[:, t] = a * m[:, t - 1] + np.sqrt(1 - a * a) * m[:, t]
    return jnp.asarray(m, jnp.float32)


def measure(s, u, seed):
    """Recorded kinematics and EMG with measurement noise (exp21); unchanged when the MEAS_* settings are 0."""
    if not (MEAS_EMG or MEAS_ANGLE or MEAS_HAND):
        return s, u
    r = np.random.default_rng(seed)
    s, u = np.array(s, np.float64), np.array(u, np.float64)
    ang = MEAS_ANGLE * r.normal(size=s[..., :2].shape)
    s[..., :2] += ang
    s[..., 2:4] += np.diff(ang, axis=1, prepend=0.0) / 0.01
    s[..., 4:6] += MEAS_HAND * r.normal(size=s[..., 4:6].shape)
    u += MEAS_EMG * u.reshape(-1, u.shape[-1]).std(0) * r.normal(size=u.shape)
    return s, u


def center_cond(x, dirs):
    x = np.asarray(x, np.float64)
    mu = np.stack([x[dirs == g].mean(0) for g in range(8)])
    return x - mu[dirs], mu


# ---------------------------------------------------------------------------
# signatures of one recording
# ---------------------------------------------------------------------------

def fir_ols(Y, Xin, t0, t1, K):
    """Y[t+1] on input history Xin[t..t-K+1] over [t0, t1): returns [K, dy, dx]."""
    X = rl.lagged(Xin, t0, t1, range(K))
    Th = rl.ols(X, Y[:, t0 + 1:t1 + 1], 1e-4)
    dx = Xin.shape[-1]
    return np.stack([Th[:, k * dx:(k + 1) * dx] for k in range(K)])


def signatures(y, s, u, finger, dirs, pert, cond, log):
    """Dict of signature arrays (keys '<name>/<phase>')."""
    from rnn_sysid.estimators import dsa_adapter, dsa_tuning as dt
    sig = {}
    # behaviour and neural geometry: condition means (time-resolved, so no phase fits needed)
    _, mu_f = center_cond(finger, dirs)
    _, mu_u = center_cond(u, dirs)
    dy, mu_y = center_cond(y, dirs)
    ds, _ = center_cond(s, dirs)
    du, _ = center_cond(u, dirs)
    dfin, _ = center_cond(finger, dirs)
    sig["behavior/all"] = np.concatenate([100 * (mu_f[:, 70:] - mu_f[:, 70:71]).ravel(), mu_u[:, 70:].ravel()])
    for ph, (t0, t1) in PHASES.items():
        sig[f"geometry/{ph}"] = mu_y[:, t0:t1].reshape(-1, mu_y.shape[-1])
    sig["geometry/all"] = mu_y[:, 70:259].reshape(-1, mu_y.shape[-1])
    # DSA: DMD on condition-averaged trajectories (delay embedding), whole trial and per phase
    for ph, (t0, t1), nd in [("all", (70, 259), 10)] + [(p, w, 4) for p, w in PHASES.items()]:
        Y = mu_y[:, t0:t1] - mu_y[:, t0:t1].mean((0, 1))
        try:
            d = dsa_adapter.fit_dmd(Y, n_delays=nd, rank=16)
            sig[f"DSA/{ph}"] = d["A_v"]
        except Exception as e:  # noqa: BLE001
            log(f"DSA {ph} failed: {e!r}")
    # InputDSA: latent model with the sensory input, single-trial deviations
    for ph, (t0, t1) in [("all", (70, 259))] + list(PHASES.items()):
        try:
            md = dt.fit(dy[:, t0:t1 + 1], ds[:, t0:t1], 2, 16, 1e-4, "n4sid")
            sig[f"InputDSA_A/{ph}"], sig[f"InputDSA_B/{ph}"] = md["A"], md["B"]
            sig[f"InputDSA_irf/{ph}"] = dt.latent_irf(md, K_CTRL)          # [K, ny, m]
        except Exception as e:  # noqa: BLE001
            log(f"InputDSA {ph} failed: {e!r}")
    # controller kernels (sensory -> EMG, sensory -> neural): OLS always; IV with the perturbations
    phi = rl.basis_irfs(**BASIS, L=T)
    phi_z = rl.basis_irfs(**rl.INST_BASIS, L=T)
    z = np.concatenate([pert[k] for k in ("cursor", "force", "stim") if cond.get(k)], -1) if cond else None
    # u[t] = H(h[t+1]) responds to s[t]: regress u[t] on the history of s up to t (shift u by one)
    du1 = np.concatenate([np.zeros_like(du[:, :1]), du], 1)                 # du1[t+1] = du[t]
    for ph, (t0, t1) in [("all", (70, 259))] + list(PHASES.items()):
        for meth in ("ols", "iv") if z is not None else ("ols",):
            try:
                sig[f"ctrl_emg_{meth}/{ph}"] = rl.obf_fit(du1, ds, t0, t1, phi, meth, z, phi_z, 1e-3)[:K_CTRL]
                sig[f"ctrl_neural_{meth}/{ph}"] = rl.obf_fit(dy, ds, t0, t1, phi, meth, z, phi_z, 1e-3)[:K_CTRL]
            except Exception as e:  # noqa: BLE001
                log(f"ctrl {meth} {ph} failed: {e!r}")
    # loop-level perturbation responses (model free): hand + EMG, and neural, on the perturbation history
    if z is not None:
        beh = np.concatenate([100 * dfin[:, :T], du], -1)                    # [N, T, 8]
        beh1 = np.concatenate([np.zeros_like(beh[:, :1]), beh], 1)
        for ph, (t0, t1) in [("all", (70, 259))] + list(PHASES.items()):
            cols = {}
            for k in ("cursor", "force", "stim"):
                if cond.get(k):
                    zk = pert[k]
                    Hb = fir_ols(beh1, zk, t0, t1, K_FIR)                    # [K, 8, dz]
                    Hn = fir_ols(dy, zk, t0, t1, K_FIR)                      # [K, ny, dz]
                    if k == "stim":   # stimulated units differ across networks: compare covariances
                        Hb = np.einsum("kad,kbd->kab", Hb, Hb) / zk.shape[-1]
                    cols[k] = (Hb, Hn)
            sig[f"pert_behavior/{ph}"] = np.concatenate([cols[k][0].ravel() for k in sorted(cols)])
            phys = [cols[k][1].transpose(0, 2, 1).reshape(-1, cols[k][1].shape[1]) for k in sorted(cols) if k != "stim"]
            if phys:          # neural responses to physical perturbations (shared input coordinates)
                sig[f"pert_neural/{ph}"] = np.concatenate(phys, 0)
    return sig


def run_sim(a, log):
    size, regime, seed = a.size, a.regime, a.seed
    sys0 = armexp.ArmSystem.load(size, regime, seed)
    n = sys0.n
    rng = np.random.default_rng(1000 + 7 * seed + size)
    stim_idx = np.sort(rng.choice(n, max(1, int(STIM_FRAC * n)), replace=False))
    drive_dir = rng.normal(size=(n, 1)); drive_dir /= np.linalg.norm(drive_dir)
    if regime.startswith("ol-"):   # open-loop twin: pure replay of its training context (exp 22)
        globals().update(FB_GAIN=0.0, REPLAY=np.load(armexp.openloop_path(size, regime[3:], seed))["blind"])
    elif FB_GAIN != 1.0:     # nominal observations: noise-free closed-loop reach to each target on the trained body
        g, saved = FB_GAIN, (N_TRIALS, EPS, SIGMA_Q)
        globals().update(FB_GAIN=1.0, N_TRIALS=8, EPS=0.0, SIGMA_Q=0.0)
        _, o0, _ = simulate(sys0, {}, jax.random.PRNGKey(0), stim_idx, drive_dir)
        globals()["REPLAY"] = np.asarray(o0["obs"])
        globals().update(FB_GAIN=g, N_TRIALS=saved[0], EPS=saved[1], SIGMA_Q=saved[2])
    out, meta = {}, {}
    for bname, bkw in BODIES.items():
        sysb = sys0 if not bkw else sys0.with_body(**bkw)
        for cname, cond in CONDS.items():
            for rec in ((0, 1) if bname == "nominal" else (0,)):
                key = jax.random.PRNGKey(17 * list(BODIES).index(bname) + 5 * list(CONDS).index(cname) + rec)
                dirs, o, pert = simulate(sysb, cond, key, stim_idx, drive_dir)
                h = o["h"].astype(np.float64)
                unit_std = h[:, 70:].reshape(-1, n).std(0)
                idx = rl.choose_units(n, N_REC, 10_000 * rec + 100 * list(CONDS).index(cname) + 7 * list(BODIES).index(bname) + seed)
                y = rl.observe(h, idx, NOISE, unit_std, 31 * rec + list(CONDS).index(cname))
                s_rec, u_rec = measure(o["s_body"] if FB_GAIN != 1.0 else o["s"], o["u_body"] if (REFLEX or MOTOR_ADD or MOTOR_MULT) else o["u"],
                                       97 * rec + 13 * list(CONDS).index(cname) + seed)
                sig = signatures(y, s_rec, u_rec, o["finger"], dirs, pert, cond, log)
                rid = f"{bname}|{cname}|{rec}"
                for k, v in sig.items():
                    out[f"{rid}|{k}"] = v
                # behavioural cost of the perturbation and reach quality
                fin = o["finger"]
                mu = np.stack([fin[dirs == g].mean(0) for g in range(8)])
                meta[rid] = {"hand_dev_rms_mm": float(1000 * np.sqrt(np.mean(np.sum((fin[:, 70:] - mu[dirs][:, 70:]) ** 2, -1)))),
                             "endpoint_spread_mm": float(1000 * np.sqrt(np.mean(np.sum((fin[:, -1] - mu[dirs][:, -1]) ** 2, -1))))}
                log(f"{rid}: {len(sig)} signatures, hand dev {meta[rid]['hand_dev_rms_mm']:.2f} mm")
    (OUT / "sig").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "sig" / f"{tag_of(size, regime, seed)}.npz", **out)
    (OUT / "sig" / f"{tag_of(size, regime, seed)}_meta.json").write_text(json.dumps(meta, indent=1))


# ---------------------------------------------------------------------------
# comparison
# ---------------------------------------------------------------------------

def d_euclid(a, b):
    a, b = np.ravel(a), np.ravel(b)
    return float(np.sum((a - b) ** 2) / (np.sum(a ** 2) + np.sum(b ** 2)))


def d_cka(X, Y):
    """1 - linear CKA between two sample-aligned matrices (rows = shared conditions / inputs)."""
    X = X - X.mean(0); Y = Y - Y.mean(0)
    hsic = np.linalg.norm(X.T @ Y) ** 2
    return float(1 - hsic / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))


def d_eig_wasserstein(A1, A2):
    """DSA's default score: Wasserstein-1 distance between the eigenvalue sets of two operators
    (equal sizes, uniform weights -> exact optimal assignment; the package uses an iterative solver)."""
    from scipy.optimize import linear_sum_assignment
    e1, e2 = np.linalg.eigvals(A1), np.linalg.eigvals(A2)
    C = np.abs(e1[:, None] - e2[None, :])
    r, c = linear_sum_assignment(C)
    return float(C[r, c].mean())


def d_kernel_neural(G1, G2):
    """Neural kernels [K, ny, m] from different units: CKA over (lag, input channel) samples."""
    return d_cka(G1.transpose(0, 2, 1).reshape(-1, G1.shape[1]), G2.transpose(0, 2, 1).reshape(-1, G2.shape[1]))


def run_compare(log, suffix=""):
    from DSA.simdist_controllability import ControllabilitySimilarityTransformDist
    ctrl_list = [(sz, r + suffix, sd) for sz, r, sd in CONTROLLERS]
    sigs = {c: dict(np.load(OUT / "sig" / f"{tag_of(*c)}.npz")) for c in ctrl_list if (OUT / "sig" / f"{tag_of(*c)}.npz").exists()}
    ctrls = list(sigs)
    log(f"{len(ctrls)} controllers")
    cls = {c: (c[0], c[1]) for c in ctrls}   # regime names carry the same suffix, so classes are unchanged
    cd = ControllabilitySimilarityTransformDist(score_method="euclidean", compare="joint")

    def dist(name, a, b, key_a, key_b):
        """Distance for signature family `name` between recordings key_a (animal) and key_b (library)."""
        fam = name.split("/")[0]
        A, B = sigs[a].get(key_a), sigs[b].get(key_b)
        if A is None or B is None:
            return np.nan
        if fam in ("behavior", "pert_behavior") or fam.startswith("ctrl_emg"):
            return d_euclid(A, B)
        if fam in ("geometry", "pert_neural"):
            return d_cka(A, B)
        if fam.startswith("ctrl_neural") or fam == "InputDSA_irf":
            return d_kernel_neural(A, B)
        if fam == "DSA":
            return d_eig_wasserstein(A, B)
        if fam == "InputDSA_A":
            ph = name.split("/")[1]
            return float(cd.fit_score(A, B, sigs[a][key_a.replace("InputDSA_A", "InputDSA_B")],
                                      sigs[b][key_b.replace("InputDSA_A", "InputDSA_B")]))
        raise KeyError(fam)

    names = sorted({k.split("|", 3)[3] for k in sigs[ctrls[0]]} - {f"InputDSA_B/{p}" for p in list(PHASES) + ["all"]})
    results = {}
    for body in BODIES:
        for cname in CONDS:
            for name in names:
                fam, ph = name.split("/")
                ka = f"{body}|{cname}|0|{name}"
                if ka not in sigs[ctrls[0]] or (fam in SLOW_FAMILIES and cname not in SLOW_CONDS):
                    continue
                D = np.full((len(ctrls), len(ctrls)), np.nan)
                for i, a in enumerate(ctrls):
                    for j, b in enumerate(ctrls):
                        D[i, j] = dist(name, a, b, ka, f"nominal|{cname}|1|{name}")
                results[f"{body}|{cname}|{name}"] = D
                log(f"{body}|{cname}|{name}: {summarize(D, ctrls, cls)}")
    # phase-split signatures: average of the per-phase distances (each normalized by its median)
    for key in list(results):
        body, cname, name = key.split("|")
        fam, ph = name.split("/")
        if ph == "pre":
            Ds = [results.get(f"{body}|{cname}|{fam}/{p}") for p in PHASES]
            if all(d is not None for d in Ds):
                results[f"{body}|{cname}|{fam}/phases"] = np.mean([d / np.nanmedian(d) for d in Ds], 0)
    summary = {k: summarize(D, ctrls, cls) for k, D in results.items()}
    (OUT / f"compare{suffix}.json").write_text(json.dumps({"controllers": [tag_of(*c) for c in ctrls], "summary": summary,
                                                  "D": {k: v.tolist() for k, v in results.items()}}, indent=1))


def summarize(D, ctrls, cls):
    """1-NN identification with the animal's own network excluded; chance 1/6, 1/2 (size), 1/3 (regime).
    Also the same-network test-retest rank (how many other networks are closer than its own re-recording)."""
    hits = {"class": [], "size": [], "regime": []}
    ranks = []
    for i, a in enumerate(ctrls):
        d = D[i].copy()
        own = d[i]
        d[i] = np.inf
        if not np.isfinite(d).any():
            continue
        j = int(np.nanargmin(d))
        hits["class"].append(cls[ctrls[j]] == cls[a])
        hits["size"].append(ctrls[j][0] == a[0])
        hits["regime"].append(ctrls[j][1] == a[1])
        ranks.append(int(np.sum(d < own)))
    if not ranks:
        return {}
    return {k: float(np.mean(v)) for k, v in hits.items()} | {"own_rank_median": float(np.median(ranks)), "n": len(ranks)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("sim", "compare"), required=True)
    ap.add_argument("--size", type=int)
    ap.add_argument("--regime")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--suffix", default="", help="regime suffix for the compare stage, e.g. -d5 (delayed controllers)")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda m: print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.quick:
        global N_TRIALS
        N_TRIALS = 200
    if a.stage == "sim":
        run_sim(a, log)
    else:
        run_compare(log, a.suffix)
    log("done")


if __name__ == "__main__":
    main()
