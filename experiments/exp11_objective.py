"""Experiment 11: model classes that differ in their objective (activity penalty 0.001 / 0.01 / 0.1),
i.e. in learned internal dynamics, rather than in a training environment that sets feedback gain.

--stage gain     one network: behaviour summary and feedback reliance (cursor-correction gain for a
                 1 cm, 100 ms mid-reach cursor jump, as in Exp 1; peak hand deviation for a 15 N pulse),
                 plus internal-dynamics summaries (participation ratio and slowest autonomous timescale
                 of the hold Jacobian).
--stage compare  all 9 networks (GRU-64, 3 seeds per class): Exp 5 signatures (natural and force-noise
                 recordings, nominal and altered body), 1-NN class identification with the animal's own
                 network excluded (chance 1/3) and same-class AUC.
Writes results/exp11_objective/.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import exp1_arm as e1
import exp5_discrimination as e5
import jax
import jax.numpy as jnp
import numpy as np

from rnn_sysid import arm, armexp
from rnn_sysid import evaluate as ev

OUT = Path(__file__).resolve().parents[1] / "results" / "exp11_objective"
CLASSES = {"base-ac0.001": "activity penalty 0.001", "base": "activity penalty 0.01", "base-ac0.1": "activity penalty 0.1"}
NETS = [(64, r, s) for r in CLASSES for s in (0, 1, 2)]


def run_gain(a, log):
    sys_ = armexp.ArmSystem.load(64, a.regime, a.seed)
    T = e1.T
    dirs = jnp.arange(8, dtype=jnp.int32)
    keys = jax.random.split(jax.random.PRNGKey(0), 8)
    nom = armexp.run_batches(sys_, T, armexp.broadcast_spec(sys_, T, 8, angle_index=dirs), keys)
    ang = np.arange(8) * np.pi / 4
    perp = np.stack([-np.sin(ang), np.cos(ang)], 1)
    cur = np.zeros((8, T, 2)); cur[:, e1.CURSOR_ON:e1.CURSOR_ON + e1.CURSOR_LEN] = 0.01 * perp[:, None]
    cu = armexp.run_batches(sys_, T, armexp.broadcast_spec(sys_, T, 8, angle_index=dirs, cursor=jnp.asarray(cur)), keys)
    frc = np.zeros((8, T, 2)); frc[:, e1.PULSE_ON:e1.PULSE_ON + e1.PULSE_LEN] = 15.0 * perp[:, None]
    fp = armexp.run_batches(sys_, T, armexp.broadcast_spec(sys_, T, 8, angle_index=dirs, force=jnp.asarray(frc)), keys)
    lat = lambda o: np.einsum("ntk,nk->nt", o["finger"] - nom["finger"], perp)
    cu_lat, fp_lat = lat(cu), lat(fp)
    nq_nv = int(sys_.env._mj_model.nq + sys_.env._mj_model.nv)
    beh = e1.behavior(nom, nq_nv)
    h = np.asarray(nom["h"][:, 100:200]).reshape(-1, sys_.n)
    ev_ = np.linalg.eigvalsh(np.cov(h.T))
    pr = float(ev_.sum() ** 2 / (ev_ ** 2).sum())
    # hold Jacobian timescale
    y0 = np.concatenate([np.asarray(nom["h"][0, -1]), np.asarray(nom["x"][0, -1])])
    y_eq, resid, _ = armexp.solve_equilibrium(sys_, y0)
    ops = armexp.local_operators(sys_, y_eq)
    res = {"regime": a.regime, "seed": a.seed,
           "cursor_correction_gain": float(np.mean(-cu_lat[:, e1.CURSOR_ON:e1.CURSOR_ON + 40].min(1) / 0.01)),
           "pulse_peak_dev_cm": float(100 * fp_lat[:, e1.PULSE_ON:].max(1).mean()),
           "movement_time_s": float(np.mean(beh["movement_time_s"])), "endpoint_err_mm": float(1000 * np.mean(beh["endpoint_err_m"])),
           "effort": beh["effort"], "participation_ratio_reach": pr,
           "hold_tau_s": ev.dominant_timescale(ops["A"], 0.01), "hold_rho": float(np.abs(np.linalg.eigvals(ops["A"])).max()),
           "eq_resid": resid}
    (OUT / "gain").mkdir(parents=True, exist_ok=True)
    (OUT / "gain" / f"gru64_{a.regime}_s{a.seed}.json").write_text(json.dumps(res, indent=1, default=float))
    log(json.dumps(res))


def run_compare(log, classes=None, seeds=(0, 1, 2), out_name="summary"):
    global NETS
    if classes:
        NETS = [(64, r, sd) for r in classes for sd in seeds]
    from analyze_helpers import evaluate_groups
    from DSA.simdist_controllability import ControllabilitySimilarityTransformDist
    sigs = {c: dict(np.load(e5.OUT / "sig" / f"{e5.tag_of(*c)}.npz")) for c in NETS if (e5.OUT / "sig" / f"{e5.tag_of(*c)}.npz").exists()}
    nets = list(sigs)
    labels = [c[1] for c in nets]
    cd = ControllabilitySimilarityTransformDist(score_method="euclidean", compare="joint")
    names = sorted({k.split("|", 3)[3] for k in sigs[nets[0]]} - {f"InputDSA_B/{p}" for p in list(e5.PHASES) + ["all"]})
    rng = np.random.default_rng(0)
    res = {}
    for body in e5.BODIES:
        for cname in e5.CONDS:
            for name in names:
                fam = name.split("/")[0]
                ka = f"{body}|{cname}|0|{name}"
                if ka not in sigs[nets[0]]:
                    continue
                D = np.full((len(nets), len(nets)), np.nan)
                for i, a in enumerate(nets):
                    for j, b in enumerate(nets):
                        if i == j:
                            continue
                        A, B = sigs[a][ka], sigs[b][f"nominal|{cname}|1|{name}"]
                        if fam in ("behavior", "pert_behavior") or fam.startswith("ctrl_emg"):
                            D[i, j] = e5.d_euclid(A, B)
                        elif fam in ("geometry", "pert_neural"):
                            D[i, j] = e5.d_cka(A, B)
                        elif fam.startswith("ctrl_neural") or fam == "InputDSA_irf":
                            D[i, j] = e5.d_kernel_neural(A, B)
                        elif fam == "DSA":
                            D[i, j] = e5.d_eig_wasserstein(A, B)
                        elif fam == "InputDSA_A":
                            D[i, j] = float(cd.fit_score(A, B, sigs[a][ka.replace("InputDSA_A", "InputDSA_B")],
                                                         sigs[b][f"nominal|{cname}|1|{name.replace('InputDSA_A', 'InputDSA_B')}"]))
                r = evaluate_groups(D, labels, rng)
                res[f"{body}|{cname}|{name}"] = {k: v for k, v in r.items() if not k.startswith("per_")}
                rs = evaluate_groups(D, [c[2] for c in nets], rng)      # same seed, different objective
                res[f"{body}|{cname}|{name}"]["seed_auc"] = rs["auc"]
                res[f"{body}|{cname}|{name}"]["seed_acc"] = rs["acc"]
                res[f"{body}|{cname}|{name}"]["seed_auc_ci"] = rs["auc_ci"]
                if name.endswith("/all") or name.endswith("/reach"):
                    log(f"{body}|{cname}|{name}: objective AUC {r['auc']:.2f} acc {r['acc']:.2f} | seed AUC {rs['auc']:.2f} acc {rs['acc']:.2f}")
    gains = [json.loads(f.read_text()) for f in sorted((OUT / "gain").glob("*.json"))
             if any(f.name == f"gru64_{c[1]}_s{c[2]}.json" for c in nets)]
    (OUT / f"{out_name}.json").write_text(json.dumps({"nets": [e5.tag_of(*c) for c in nets], "scores": res, "gains": gains}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("gain", "compare"), required=True)
    ap.add_argument("--regime")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--classes", default="", help="comma-separated regimes for compare (default: activity-penalty classes)")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--name", default="summary")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda m: print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == "gain":
        run_gain(a, log)
    else:
        run_compare(log, [c for c in a.classes.split(",") if c], tuple(int(x) for x in a.seeds.split(",")), a.name)
    log("done")


if __name__ == "__main__":
    main()
