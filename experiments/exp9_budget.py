"""Experiment 9: how many trials and recorded units does model identification need?

For both model libraries (Exp 5: classes differ in size and feedback use, 18 networks; Exp 8: classes
differ only in an added population that never reaches the muscles, 6 base networks x 3 classes),
each network is recorded twice (animal / library) with hand-force noise (3 N), 2000 trials. The
measures recommended in the paper are recomputed on subsamples:
  trials  125 / 250 / 500 / 1000 / 2000 at 32 units;
  units   8 / 16 / 32 / 64 / 128 at 1000 trials;
under two recording models: Gaussian noise (std = each unit's own std per 10 ms bin) and Poisson
spike counts (log-rate linear in the unit's standardized activity: 20 Hz baseline, gain 0.5 per SD).
Measures: behavioural perturbation response (hand + EMG on the force history), neural geometry in the
reach (condition means, CKA), sensory->EMG kernel (IV), and the pair behaviour response + geometry.

--stage sim (per network) / --stage compare. Writes results/exp9_budget/.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import exp5_discrimination as e5
import exp8_outputnull as e8
import jax
import numpy as np

from rnn_sysid import armexp
from rnn_sysid import realistic as rl

OUT = Path(__file__).resolve().parents[1] / "results" / "exp9_budget"
N_MAX = 2000
TRIALS = (125, 250, 500, 1000, 2000)
UNITS = (8, 16, 32, 64, 128)
REACH = e5.PHASES["reach"]


def spikes(h, idx, seed, base_hz=20.0, gain=0.5):
    x = h[..., idx]
    z = (x - x.mean((0, 1))) / (x.std((0, 1)) + 1e-9)
    rate = base_hz * np.exp(np.clip(gain * z, -5, 5)) * 0.01
    return np.random.default_rng(seed).poisson(rate).astype(np.float64)


def measures(y, s, u, finger, force, dirs):
    """Signatures needed for the budget curves on one (sub)recording."""
    dy, mu_y = e5.center_cond(y, dirs)
    ds, _ = e5.center_cond(s, dirs)
    du, _ = e5.center_cond(u, dirs)
    dfin, _ = e5.center_cond(finger, dirs)
    t0, t1 = REACH
    out = {"geometry": mu_y[:, t0:t1].reshape(-1, mu_y.shape[-1])}
    beh = np.concatenate([100 * dfin[:, :s.shape[1]], du], -1)
    beh1 = np.concatenate([np.zeros_like(beh[:, :1]), beh], 1)
    out["pert_behavior"] = e5.fir_ols(beh1, force, 70, 259, e5.K_FIR).ravel()
    phi, phi_z = rl.basis_irfs(**e5.BASIS, L=s.shape[1]), rl.basis_irfs(**rl.INST_BASIS, L=s.shape[1])
    du1 = np.concatenate([np.zeros_like(du[:, :1]), du], 1)
    out["ctrl_emg_iv"] = rl.obf_fit(du1, ds, 70, 259, phi, "iv", force, phi_z, 1e-3)[:e5.K_CTRL]
    return out


def subsample_trials(N, n, rng):
    """n trials balanced over the 8 targets (trial i has target i % 8)."""
    per = n // 8
    return np.sort(np.concatenate([np.arange(g, N, 8)[:per] for g in range(8)]))


def run_sim(a, log):
    size, regime, seed = a.size, a.regime, a.seed
    e5.N_TRIALS = N_MAX
    sys0 = armexp.ArmSystem.load(size, regime, seed)
    n = sys0.n
    rng = np.random.default_rng(1000 + 7 * seed + size)
    stim_idx = np.sort(rng.choice(n, max(1, int(e5.STIM_FRAC * n)), replace=False))
    drive_dir = rng.normal(size=(n, 1)); drive_dir /= np.linalg.norm(drive_dir)
    variants = [("fb", None)] + ([("in", c) for c in e8.CLASSES] if regime == "base" else [])
    out = {}
    for rec in (0, 1):
        dirs, o, pert = e5.simulate(sys0, {"force": 1}, jax.random.PRNGKey(900 + rec), stim_idx, drive_dir)
        h = o["h"].astype(np.float64)
        for lib, cls in variants:
            ha = h if cls is None else e8.augment(h, o["s"].astype(np.float64), cls, n // 4, 10_000 + seed + size,
                                                  77 * rec + e8.CLASSES.index(cls))
            na = ha.shape[-1]
            unit_std = ha[:, 70:].reshape(-1, na).std(0)
            order = np.random.default_rng(30_000 * rec + seed + size).permutation(na)
            tag = f"{lib}|{cls or 'fb'}|{rec}"
            for model in ("gauss", "spikes"):
                def record(units, trials):
                    idx = order[:min(units, na)]
                    if model == "gauss":
                        y = rl.observe(ha[trials], idx, e5.NOISE, unit_std, 31 * rec + units)
                    else:
                        y = spikes(ha[trials], idx, 41 * rec + units)
                    return y
                for nt in TRIALS:
                    tr = subsample_trials(N_MAX, nt, rng)
                    m = measures(record(32, tr), o["s"][tr], o["u"][tr], o["finger"][tr], pert["force"][tr], dirs[tr])
                    for k, v in m.items():
                        out[f"{tag}|{model}|T{nt}|U32|{k}"] = v
                tr = subsample_trials(N_MAX, 1000, rng)
                for nu in UNITS:
                    y = record(nu, tr)
                    dy, mu = e5.center_cond(y, dirs[tr])
                    out[f"{tag}|{model}|T1000|U{nu}|geometry"] = mu[:, REACH[0]:REACH[1]].reshape(-1, mu.shape[-1])
            log(f"{tag} done")
    (OUT / "sig").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "sig" / f"{e5.tag_of(size, regime, seed)}.npz", **out)


def run_compare(log):
    from analyze_helpers import evaluate_groups
    nets = [c for c in e5.CONTROLLERS if (OUT / "sig" / f"{e5.tag_of(*c)}.npz").exists()]
    sigs = {c: dict(np.load(OUT / "sig" / f"{e5.tag_of(*c)}.npz")) for c in nets}
    rng = np.random.default_rng(0)
    budgets = [(f"T{t}", "U32") for t in TRIALS] + [("T1000", f"U{u}") for u in UNITS]
    res = {}
    for lib in ("fb", "in"):
        if lib == "fb":
            animals = [(c, "fb") for c in nets]
            label = lambda c, cls: f"{c[0]}_{c[1]}"
        else:
            animals = [(c, cls) for c in nets if c[1] == "base" for cls in e8.CLASSES]
            label = lambda c, cls: cls
        labels = [label(c, cls) for c, cls in animals]
        for model, (bt, bu) in itertools.product(("gauss", "spikes"), budgets):
            mats = {}
            for meas in ("pert_behavior", "geometry", "ctrl_emg_iv"):
                key = lambda c, cls, rec: f"{lib}|{cls}|{rec}|{model}|{bt}|{bu}|{meas}"
                if key(*animals[0], 0) not in sigs[animals[0][0]]:
                    continue
                D = np.full((len(animals), len(animals)), np.nan)
                for i, (a, ca) in enumerate(animals):
                    for j, (b, cb) in enumerate(animals):
                        if a == b:
                            continue
                        A, B = sigs[a][key(a, ca, 0)], sigs[b][key(b, cb, 1)]
                        D[i, j] = e5.d_cka(A, B) if meas == "geometry" else e5.d_euclid(A, B)
                mats[meas] = D
            if "pert_behavior" in mats and "geometry" in mats:
                mats["pair"] = 0.5 * (mats["pert_behavior"] / np.nanmedian(mats["pert_behavior"]) + mats["geometry"] / np.nanmedian(mats["geometry"]))
            for meas, D in mats.items():
                r = evaluate_groups(D, labels, rng)
                res[f"{lib}|{model}|{bt}|{bu}|{meas}"] = {k: v for k, v in r.items() if not k.startswith("per_")}
            log(f"{lib} {model} {bt} {bu}: " + " ".join(f"{m}={res[f'{lib}|{model}|{bt}|{bu}|{m}']['auc']:.2f}" for m in mats))
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("sim", "compare"), required=True)
    ap.add_argument("--size", type=int)
    ap.add_argument("--regime", default="base")
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    t0 = time.time()
    log = lambda m: print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    run_sim(a, log) if a.stage == "sim" else run_compare(log)
    log("done")


if __name__ == "__main__":
    main()
