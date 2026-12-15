"""Exp 25: the comparison protocol on hand-designed controllers from outside the training pipeline.

Point mass with LQR + state-observer controllers. Two classes differ only in observer speed (estimation-error time
constant 30 ms vs 120 ms), so their noise-free reaches are identical by construction while their correction of noise
differs. 12 instances per class vary the LQR cost weights and the embedding of the 4-d controller state into 64
units. Same nearest-network rule as the network libraries. Writes results/exp25_observer.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from rnn_sysid import linear as lin

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "exp25_observer.json"
T, NTR, NU, NREC = 150, 50, 64, 32
HOLD = slice(80, 150)
TAUS = {"fast": 0.03, "slow": 0.12}
N_INST = 12
SIG_U, SIG_POS, SIG_VEL, SIG_H = 0.02, 0.001, 0.01, 1e-4
FORCE = 3.0
# Exp 31: slow input from unrecorded areas, an AR(1) process added to the controller state each step
# (time constant 200 ms; stationary SD per state channel = DRIVE_SCALE * DRIVE_SD). 0 = off (Exp 25).
DRIVE_TAU, DRIVE_SD = 0.2, np.array([0.002, 0.002, 0.02, 0.02])
DRIVE_SCALE = 0.0
NEURAL = False   # Exp 35: also record neural perturbation measures (units' response to the force; units-on-senses kernel)


def make_controllers(rng):
    P, Q, Qf = lin.plant_matrices()
    ctrls = []
    for cls, tau in TAUS.items():
        for i in range(N_INST):
            wz, wu = np.exp(rng.uniform(np.log(0.5), np.log(2), 2))
            K = lin.dlqr(P, Q, np.diag([100.0 * wz, 100.0 * wz, 5.0, 5.0]), np.eye(2) * 2.0 * wu)
            L = lin.observer_gain(P, np.eye(4), tau)
            W = rng.standard_normal((NU, 4)) / np.array([0.05, 0.05, 0.2, 0.2])   # state scale -> unit SD ~1
            ctrls.append({"cls": cls, "i": i, "K": K, "L": L, "W": W, "Pc": P, "Qc": Q})
    return ctrls, (P, Q, Qf)


def simulate(c, plant, force, rng):
    """Returns positions [8*NTR, T, 2], commands u, sensed s [.., T, 4], units h@W.T [.., T, NU], forces."""
    P, Q, Qf = plant
    z0 = np.repeat(lin.reach_starts(), NTR, 0)
    N = len(z0)
    z, h = z0.copy(), z0.copy()
    f = FORCE * rng.standard_normal((N, T, 2)) if force else np.zeros((N, T, 2))
    Z, U, S, H = (np.zeros((N, T, k)) for k in (4, 2, 4, 4))
    sig_s = np.array([SIG_POS, SIG_POS, SIG_VEL, SIG_VEL])
    a = np.exp(-lin.DT / DRIVE_TAU) if hasattr(lin, "DT") else np.exp(-0.01 / DRIVE_TAU)
    q = DRIVE_SCALE * DRIVE_SD * rng.standard_normal((N, 4))
    for t in range(T):
        s = z + sig_s * rng.standard_normal((N, 4))
        u = -h @ c["K"].T
        U[:, t], S[:, t], H[:, t], Z[:, t] = u, s, h, z
        h = h @ c["Pc"].T + u @ c["Qc"].T + (s - h) @ c["L"].T + SIG_H * rng.standard_normal((N, 4)) + q * (1 - a)
        q = a * q + np.sqrt(1 - a ** 2) * DRIVE_SCALE * DRIVE_SD * rng.standard_normal((N, 4))
        z = z @ P.T + (u + SIG_U * rng.standard_normal((N, 2))) @ Q.T + f[:, t] @ Qf.T
    return {"pos": Z[..., :2], "u": U, "s": S, "units": H @ c["W"].T, "f": f}


def dev(x):
    """Deviation from the condition mean (8 conditions of NTR trials)."""
    y = x.reshape(8, NTR, *x.shape[1:])
    return (y - y.mean(1, keepdims=True)).reshape(x.shape)


def lagged(x, L):
    """x [N, T, k] -> [N, T, L*k] with lags 0..L-1 (zero padded)."""
    N, T_, k = x.shape
    out = np.zeros((N, T_, L * k))
    for l in range(L):
        out[:, l:, l * k:(l + 1) * k] = x[:, :T_ - l]
    return out


def fir(y, x, L, inst=None, Lz=None):
    """Regress y on lagged x over the hold window; IV with lagged instruments if given. Returns kernel [L, ny, nx]."""
    X = lagged(x, L)[:, HOLD].reshape(-1, L * x.shape[-1])
    Y = y[:, HOLD].reshape(-1, y.shape[-1])
    if inst is not None:
        Zm = lagged(inst, Lz)[:, HOLD].reshape(-1, Lz * inst.shape[-1])
        X = Zm @ np.linalg.lstsq(Zm, X, rcond=None)[0]
    B = np.linalg.lstsq(X, Y, rcond=None)[0]                     # [L*nx, ny]
    return B.reshape(L, x.shape[-1], y.shape[-1]).transpose(0, 2, 1)


def d_euclid(a, b):
    a, b = np.ravel(a), np.ravel(b)
    return float(np.sum((a - b) ** 2) / (np.sum(a ** 2) + np.sum(b ** 2)))


def d_cka(X, Y):
    X, Y = X - X.mean(0), Y - Y.mean(0)
    return 1 - np.linalg.norm(X.T @ Y) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y))


def dmd_eigs(Y, D=10, r=8):
    """Delay-embedded DMD on condition means Y [8, T, n]; eigenvalues of the rank-r operator."""
    Tn = Y.shape[1]
    H = np.concatenate([Y[:, D - 1 - k:Tn - k] for k in range(D)], -1)
    _, _, Vt = np.linalg.svd(H.reshape(-1, H.shape[-1]), full_matrices=False)
    Zr = H @ Vt[:r].T
    A = np.linalg.lstsq(Zr[:, :-1].reshape(-1, r), Zr[:, 1:].reshape(-1, r), rcond=None)[0].T
    return np.linalg.eigvals(A)


def d_eig(e1, e2):
    C = np.abs(e1[:, None] - e2[None, :])
    i, j = linear_sum_assignment(C)
    return float(C[i, j].mean())


def true_kernel(c, L=10):
    """u[t] response to s[t-l]: 0 at l=0, -K M^(l-1) L for l>=1, M = Pc - Qc K - L. Shape [L, 2, 4]."""
    M = c["Pc"] - c["Qc"] @ c["K"] - c["L"]
    ks, Ml = [np.zeros((2, 4))], np.eye(4)
    for _ in range(1, L):
        ks.append(-c["K"] @ Ml @ c["L"]); Ml = M @ Ml
    return np.stack(ks)


def signature(c, plant, rng):
    nat, frc = simulate(c, plant, False, rng), simulate(c, plant, True, rng)
    idx = rng.choice(NU, NREC, replace=False)
    unit_sd = nat["units"][..., idx].reshape(-1, NREC).std(0)
    rec = lambda d: d["units"][..., idx] + unit_sd * rng.standard_normal(d["units"][..., idx].shape)
    cm = lambda x: x.reshape(8, NTR, *x.shape[1:]).mean(1)
    r_nat = cm(rec(nat))
    r_frc = dev(rec(frc)) if NEURAL else None   # one recording-noise draw for both neural measures
    return {
        "natural behavior": np.concatenate([cm(nat["pos"]).ravel() / 0.1, cm(nat["u"]).ravel()]),
        "hold variability": float(np.sqrt((dev(nat["pos"])[:, HOLD] ** 2).sum(-1).mean()) * 1000),
        "hand response": fir(dev(frc["pos"]), frc["f"], 20),
        "command kernel (IV)": fir(dev(frc["u"]), dev(frc["s"]), 10, inst=frc["f"], Lz=20),
        "command kernel (least squares, not pre-registered)": fir(dev(frc["u"]), dev(frc["s"]), 10),
        "neural geometry": r_nat.reshape(-1, NREC),
        "DSA": dmd_eigs(r_nat - r_nat.mean((0, 1))),
        **({"neural response": fir(r_frc, frc["f"], 20), "neural kernel (least squares)": fir(r_frc, dev(frc["s"]), 10)} if NEURAL else {}),
        "_hand_dev_force_mm": float(np.sqrt((dev(frc["pos"])[:, HOLD] ** 2).sum(-1).mean()) * 1000),
        "_hold_var_nat_mm": float(np.sqrt((dev(nat["pos"])[:, HOLD] ** 2).sum(-1).mean()) * 1000),
    }


DIST = {"natural behavior": d_euclid, "hold variability": lambda a, b: abs(a - b), "hand response": d_euclid,
        "command kernel (IV)": d_euclid, "command kernel (least squares, not pre-registered)": d_euclid, "neural geometry": d_cka, "DSA": d_eig}
# neural kernels [L, NREC, nx] live in each controller's own unit coordinates: CKA over (lag, input) samples
d_nk = lambda a, b: d_cka(a.transpose(0, 2, 1).reshape(-1, a.shape[1]), b.transpose(0, 2, 1).reshape(-1, b.shape[1]))


def main():
    import argparse
    from scipy.stats import binomtest
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--drive", type=float, default=0.0)
    ap.add_argument("--pilot", action="store_true"); ap.add_argument("--neural", action="store_true"); args = ap.parse_args()
    global OUT, DRIVE_SCALE, NEURAL
    NEURAL = args.neural
    if NEURAL:
        DIST.update({"neural response": d_nk, "neural kernel (least squares)": d_nk})
    DRIVE_SCALE = args.drive
    if args.seed:
        OUT = OUT.with_name(f"exp25_observer_s{args.seed}.json")
    if args.drive:
        OUT = OUT.with_name(f"exp31_observer_drive{args.drive:g}_s{args.seed}.json")
    if NEURAL:
        OUT = ROOT / "results" / f"exp35_observer_neural_s{args.seed}.json"
    rng = np.random.default_rng(args.seed)
    ctrls, plant = make_controllers(rng)
    P, Q, Qf = plant
    altered = lin.plant_matrices(mass=lin.MASS * 1.5)
    if args.pilot:
        for c in ctrls[:2] + ctrls[12:14]:
            sg = signature(c, plant, rng); tk = true_kernel(c)
            err = lambda k: float(np.linalg.norm(k - tk) / np.linalg.norm(tk))
            print(c["cls"], "hold var nat mm", round(sg["_hold_var_nat_mm"], 2), "force mm", round(sg["_hand_dev_force_mm"], 2),
                  "LS err", round(err(sg["command kernel (least squares, not pre-registered)"]), 3), "IV err", round(err(sg["command kernel (IV)"]), 3), flush=True)
        return
    lib = [signature(c, plant, rng) for c in ctrls]
    anim = {"nominal": [signature(c, plant, rng) for c in ctrls], "altered": [signature(c, altered, rng) for c in ctrls]}
    tk = [true_kernel(c) for c in ctrls]
    kerr = lambda key, sg: float(np.median([np.linalg.norm(x[key] - t) / np.linalg.norm(t) for x, t in zip(sg, tk)]))
    out = {"kernel_error_median": {b: {"least squares": kerr("command kernel (least squares, not pre-registered)", sg), "IV": kerr("command kernel (IV)", sg)}
                                   for b, sg in (("library", lib), ("nominal", anim["nominal"]))},
           "hold_var_nat_mm": float(np.median([x["_hold_var_nat_mm"] for x in lib])),
           "hold_variability_mm": {k: float(np.median([lib[i]["hold variability"] for i, c in enumerate(ctrls) if c["cls"] == k])) for k in TAUS},
           "hand_dev_force_mm": float(np.median([s["_hand_dev_force_mm"] for s in lib]))}
    for body, sigs in anim.items():
        for m, d in DIST.items():
            hits = []
            for i, a in enumerate(ctrls):
                j = min((j for j in range(len(ctrls)) if j != i), key=lambda j: d(sigs[i][m], lib[j][m]))
                hits.append(int(ctrls[j]["cls"] == a["cls"]))
            out[f"{body}|{m}"] = {"hits": sum(hits), "n": len(hits),
                                  "p_one_sided": binomtest(sum(hits), len(hits), 0.5, alternative="greater").pvalue}
            print(body, m, sum(hits), "of", len(hits), flush=True)
    out["P1_behavior_le15"] = out["nominal|natural behavior"]["hits"] <= 15
    out["P2_kernel_ge18"] = all(out[f"{b}|command kernel (IV)"]["hits"] >= 18 for b in anim)
    out["P3_hand_ge18"] = out["nominal|hand response"]["hits"] >= 18
    if NEURAL:
        hit = {}
        for body, sigs in anim.items():
            for m, d in DIST.items():
                hit[(body, m)] = np.array([int(ctrls[min((j for j in range(len(ctrls)) if j != i), key=lambda j: d(sigs[i][m], lib[j][m]))]["cls"] == a["cls"]) for i, a in enumerate(ctrls)])
            for x, y in (("command kernel (least squares, not pre-registered)", "neural kernel (least squares)"), ("hand response", "neural response"),
                         ("neural response", "natural behavior"), ("neural kernel (least squares)", "natural behavior")):
                a1, b1 = hit[(body, x)], hit[(body, y)]; n10, n01 = int((a1 & ~b1.astype(bool)).sum()), int((~a1.astype(bool) & b1.astype(bool)).sum())
                out[f"paired|{body}|{x} vs {y}"] = {"x_only": n10, "y_only": n01, "p": float(binomtest(n10, n10 + n01, 0.5).pvalue) if n10 + n01 else 1.0}
                print("paired", body, x, "vs", y, n10, n01, flush=True)
    print({k: v for k, v in out.items() if not isinstance(v, dict) or "hits" not in v})
    OUT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
