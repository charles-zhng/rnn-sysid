"""Experiment 8: can recordings tell apart models that differ only in internal dynamics the muscles
never see (output-null dynamics)?

Each baseline GRU arm controller (GRU-64 s0-2, GRU-256 s20-22) is extended into three model classes:
  none   the network itself, plus an extra population of n/4 units with no recurrence (it relays a
         sensory-driven signal);
  slow   the extra population integrates sensory input with a 300 ms time constant;
  osc    the extra population oscillates (5 Hz, 200 ms decay) when driven by sensory input.
The extra population r[t+1] = Lambda r[t] + W (s[t] - s_ref) + noise never reaches the muscles, so
behaviour and EMG are identical across the three classes by construction. Recorded "units" are a fixed
random rotation of [h; r] (output-null dynamics mixed into every unit, as in motor cortex), 32 of
them, with recording noise (ratio 1). The r drive W is scaled so that r carries half as much variance
as the network's own deviations.

Animals and library: every (network, class) pair; the animal's own base network is excluded from its
library, so identification must generalize across networks. Classes: 3 (chance 1/3).
Signatures and distances as in Exp 5 (natural and force-noise recordings, nominal body).

--stage sim (per base network) / --stage compare. Writes results/exp8_outputnull/.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import exp5_discrimination as e5
import jax
import numpy as np

from rnn_sysid import armexp
from rnn_sysid import realistic as rl

OUT = Path(__file__).resolve().parents[1] / "results" / "exp8_outputnull"
NETS = [(64, "base", s) for s in (0, 1, 2)] + [(256, "base", s) for s in (20, 21, 22)]
CLASSES = ("none", "slow", "osc")
CONDS = {"natural": {}, "force": {"force": 1}}
SIG = "sig"
DT = 0.01


def null_dynamics(cls, k, rng):
    if cls == "none":
        lam = np.zeros((k, k))
    elif cls == "slow":
        lam = np.exp(-DT / 0.3) * np.eye(k)
    else:
        a, w = np.exp(-DT / 0.2), 2 * np.pi * 5 * DT
        blk = a * np.array([[np.cos(w), -np.sin(w)], [np.sin(w), np.cos(w)]])
        lam = np.kron(np.eye(k // 2), blk)
        Qr = np.linalg.qr(rng.normal(size=(k, k)))[0]
        lam = Qr @ lam @ Qr.T
    return lam


def augment(h, s, cls, k, net_seed, rec_seed):
    """Extra population r driven by the sensory deviation; returns the rotated [h; r] [N, T+1, n+k]."""
    rng = np.random.default_rng(net_seed)                 # network-level constants (shared by recordings)
    W = rng.normal(size=(k, s.shape[-1]))
    lam = null_dynamics(cls, k, np.random.default_rng(net_seed + 1))
    Q = np.linalg.qr(rng.normal(size=(h.shape[-1] + k, h.shape[-1] + k)))[0]
    s_ref = s[:, :70].reshape(-1, s.shape[-1]).mean(0)
    ds = (s - s_ref) / (s[:, 70:].reshape(-1, s.shape[-1]).std(0) + 1e-9)
    noise = np.random.default_rng(rec_seed).normal(size=(h.shape[0], h.shape[1], k)) * 0.05
    r = np.zeros((h.shape[0], h.shape[1], k))
    for t in range(s.shape[1]):
        r[:, t + 1] = r[:, t] @ lam.T + ds[:, t] @ W.T + noise[:, t]
    dh = h - h.mean((0, 1))
    r *= np.sqrt(0.5 * np.sum(dh[:, 70:] ** 2) / max(np.sum((r[:, 70:] - r[:, 70:].mean((0, 1))) ** 2), 1e-12))
    return np.concatenate([h, r], -1) @ Q.T


def run_sim(a, log):
    size, regime, seed = a.size, a.regime, a.seed
    sys0 = armexp.ArmSystem.load(size, regime, seed)
    n = sys0.n
    k = n // 4
    rng = np.random.default_rng(1000 + 7 * seed + size)
    stim_idx = np.sort(rng.choice(n, max(1, int(e5.STIM_FRAC * n)), replace=False))
    drive_dir = rng.normal(size=(n, 1)); drive_dir /= np.linalg.norm(drive_dir)
    out = {}
    for cname, cond in CONDS.items():
        for rec in (0, 1):
            key = jax.random.PRNGKey(500 + 5 * list(CONDS).index(cname) + rec)
            dirs, o, pert = e5.simulate(sys0, cond, key, stim_idx, drive_dir)
            for ci, cls in enumerate(CLASSES):
                ha = augment(o["h"].astype(np.float64), o["s"].astype(np.float64), cls, k, 10_000 + seed + size, 77 * rec + ci)
                na = ha.shape[-1]
                unit_std = ha[:, 70:].reshape(-1, na).std(0)
                idx = rl.choose_units(na, e5.N_REC, 20_000 * rec + 100 * ci + seed)
                y = rl.observe(ha, idx, e5.NOISE, unit_std, 31 * rec + ci)
                sig = e5.signatures(y, o["s"], o["u"], o["finger"], dirs, pert, cond, log)
                for kk, v in sig.items():
                    out[f"{cls}|{cname}|{rec}|{kk}"] = v
                log(f"{cls}|{cname}|{rec}: {len(sig)} signatures")
    (OUT / SIG).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / SIG / f"{e5.tag_of(size, regime, seed)}.npz", **out)


def run_compare(log):
    from DSA.simdist_controllability import ControllabilitySimilarityTransformDist
    from analyze_helpers import evaluate_groups
    sigs = {c: dict(np.load(OUT / SIG / f"{e5.tag_of(*c)}.npz")) for c in NETS if (OUT / SIG / f"{e5.tag_of(*c)}.npz").exists()}
    nets = list(sigs)
    animals = [(c, cls) for c in nets for cls in CLASSES]
    cd = ControllabilitySimilarityTransformDist(score_method="euclidean", compare="joint")
    names = sorted({k.split("|", 3)[3] for k in sigs[nets[0]]} - {f"InputDSA_B/{p}" for p in list(e5.PHASES) + ["all"]})
    res, Dout = {}, {}
    for cname in CONDS:
        for name in names:
            fam = name.split("/")[0]
            if f"none|{cname}|0|{name}" not in sigs[nets[0]]:
                continue
            D = np.full((len(animals), len(animals)), np.nan)
            for i, (a, ca) in enumerate(animals):
                for j, (b, cb) in enumerate(animals):
                    if a == b:
                        continue                                  # own base network excluded
                    A, B = sigs[a][f"{ca}|{cname}|0|{name}"], sigs[b][f"{cb}|{cname}|1|{name}"]
                    if fam in ("behavior", "pert_behavior") or fam.startswith("ctrl_emg"):
                        D[i, j] = e5.d_euclid(A, B)
                    elif fam in ("geometry", "pert_neural"):
                        D[i, j] = e5.d_cka(A, B)
                    elif fam.startswith("ctrl_neural") or fam == "InputDSA_irf":
                        D[i, j] = e5.d_kernel_neural(A, B)
                    elif fam == "DSA":
                        D[i, j] = e5.d_eig_wasserstein(A, B)
                    elif fam == "InputDSA_A":
                        D[i, j] = float(cd.fit_score(A, B, sigs[a][f"{ca}|{cname}|0|{name.replace('InputDSA_A', 'InputDSA_B')}"],
                                                     sigs[b][f"{cb}|{cname}|1|{name.replace('InputDSA_A', 'InputDSA_B')}"]))
            labels = [cls for _, cls in animals]
            res[f"{cname}|{name}"] = evaluate_groups(D, labels, np.random.default_rng(0))
            Dout[f"{cname}|{name}"] = D.tolist()
            log(f"{cname}|{name}: AUC {res[f'{cname}|{name}']['auc']:.2f} acc {res[f'{cname}|{name}']['acc']:.2f}")
    (OUT / ("summary.json" if SIG == "sig" else f"summary_{SIG}.json")).write_text(json.dumps({"animals": [[e5.tag_of(*c), cls] for c, cls in animals], "scores": res,
                                                  "D": Dout}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("sim", "compare"), required=True)
    ap.add_argument("--size", type=int)
    ap.add_argument("--regime", default="base")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--klags", type=int, default=10, help="kernel lags kept in the signatures (10 = 100 ms)")
    a = ap.parse_args()
    global SIG
    e5.K_CTRL = a.klags
    SIG = "sig" if a.klags == 10 else f"sig_k{a.klags}"
    t0 = time.time()
    log = lambda m: print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    run_sim(a, log) if a.stage == "sim" else run_compare(log)
    log("done")


if __name__ == "__main__":
    main()
