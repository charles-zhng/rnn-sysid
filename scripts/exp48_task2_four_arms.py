"""Experiment 48: task 2 networks (Codol random reaches; `codol` = 16 RL, `codol-sl` = 16 supervised, trained on one
fixed arm) recorded on the four arms of experiment 36 and scored on the five core measurements. Exploratory.

The arms. Experiment 36 changed the arm with `arm.with_mechanics(env, inertia_scale=s)`, which multiplies both link
masses (m1, m2) and both link rotational inertias (i1, i2) by s; muscles and damping are unchanged. Arms:
s = 0.75, 1 (training arm), 1.5, 2. Here the same four fields of `mn_codol.CODOL_ARM` are multiplied by s and the
arm is passed to `mn_env.load_checkpoint(arm=...)`.

Stages (thin wrapper: the recording, signature and scoring code is imported unchanged):
  measure --scale S   `scripts/codol_measure.py::network` for the 32 networks on arm S (GPU)
                      -> results/motornet/exp48/scale<S>/<run>.{npz,json}
  analyze             `report/codol_compare.py::compute_signatures` on every recording (cached in scale<S>/sig/),
                      then on each arm: test = the 32 networks recorded on arm S, candidates = the same 32 recorded on
                      the training arm (existing results/motornet/codol/sig/, read only), nearest candidate with the
                      test network's seed excluded, `analyze_exp36.score` (95 % Clopper-Pearson)
                      -> results/motornet/exp48/scores.json
Noise-based measures (feedback filter, InputDSA input response) use force-noise recording 0 on both sides, as
`report/codol_percent.py` does on the training arm; `scores.json` also holds the variant with test recording 1
(other force draws) under "test_noise_recording_1".

    python scripts/exp48_task2_four_arms.py measure --scale 1.5
    python scripts/exp48_task2_four_arms.py analyze
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for sub in ("scripts", "report", "experiments"):
    sys.path.insert(0, str(ROOT / sub))
OUT = ROOT / "results/motornet/exp48"
NOMINAL_SIG = ROOT / "results/motornet/codol/sig"
SCALES = (0.75, 1.0, 1.5, 2.0)
CELLS = {"rl": "codol", "sl": "codol-sl"}
SEEDS = list(range(16))
# figure key -> codol_compare signature key (the five core measurements, in display order)
CORE = {"filter": "fb_filter", "inputdsa": "inputdsa_irf", "push": "push", "activity": "geometry", "dsa": "DSA"}
NOISE_BASED = ("fb_filter", "inputdsa_irf")


def scale_dir(s):
    return OUT / f"scale{s:g}"


def scaled_arm(s):
    from rnn_sysid import mn_codol
    a = mn_codol.CODOL_ARM
    return a if s == 1.0 else a._replace(m1=a.m1 * s, m2=a.m2 * s, i1=a.i1 * s, i2=a.i2 * s)


def measure(s):
    import jax
    import codol_measure as cm
    from rnn_sysid import mn_env
    arm = scaled_arm(s)
    orig = mn_env.load_checkpoint
    mn_env.load_checkpoint = lambda run_dir, **kw: orig(run_dir, arm=arm, **kw)
    out = scale_dir(s)
    out.mkdir(parents=True, exist_ok=True)
    print(json.dumps(dict(stage="exp48 measure", scale=s, arm=dict(m1=arm.m1, m2=arm.m2, i1=arm.i1, i2=arm.i2),
                          out=str(out), jax=jax.__version__, devices=[str(d) for d in jax.devices()],
                          matmul_precision=str(jax.config.jax_default_matmul_precision),
                          host=platform.node(), slurm_job=os.environ.get("SLURM_JOB_ID"))), flush=True)
    forces, base, _ = cm.build_trials()
    runners, t0 = {}, time.time()
    for g, cell in CELLS.items():
        for seed in SEEDS:
            r = cm.network(cell, seed, runners, forces, base, out)
            r.update(arm_scale=s, arm_m1=arm.m1, arm_m2=arm.m2, arm_i1=arm.i1, arm_i2=arm.i2)
            (out / f"{r['run']}.json").write_text(json.dumps(r, indent=1))
            print(f"[s={s:g}] {r['run']}: {r['time_s']:.1f} s | ended {r['ended']:.3f} reward {r['episode_reward']:.4f}"
                  f" (training arm eval {r['eval_episode_reward']:.4f}) | push start {r['push_start_disp_cm']:.3f} cm"
                  f" hold {r['push_hold_disp_cm']:.3f} cm | co ended {r['co_ended']:.2f}", flush=True)
    print(f"[s={s:g}] done in {time.time() - t0:.0f} s", flush=True)


def test_signature(s, run):
    import codol_compare as cc
    src, dst = scale_dir(s) / f"{run}.npz", scale_dir(s) / "sig" / f"{run}.npz"
    if dst.exists() and dst.stat().st_mtime > src.stat().st_mtime:
        return dict(np.load(dst))
    sig = cc.compute_signatures(np.load(src))
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dst, **sig)
    return sig


def analyze():
    import codol_compare as cc
    import analyze_exp36 as a36
    nets = [(g, s) for g in CELLS for s in SEEDS]
    runs = [cc.run_name(CELLS[g], s) for g, s in nets]
    labels, seeds = [g for g, _ in nets], [s for _, s in nets]
    cand = {r: dict(np.load(NOMINAL_SIG / f"{r}.npz")) for r in runs}
    res = {"rule": "test = network recorded on arm s; candidates = the 32 networks on the training arm (existing "
                   "results/motornet/codol/sig); nearest candidate, same seed excluded; noise-based measures: force-"
                   "noise recording 0 on both sides (as report/codol_percent.py)",
           "core_keys": CORE, "networks": runs, "arms": {}, "test_noise_recording_1": {}, "per_network": {}}
    for s in SCALES:
        t0 = time.time()
        tst = {r: test_signature(s, r) for r in runs}
        print(f"[s={s:g}] signatures {time.time() - t0:.0f} s", flush=True)
        res["arms"][f"{s:g}"], res["test_noise_recording_1"][f"{s:g}"] = {}, {}
        for fig_key, m in CORE.items():
            for ra, store in ((0, res["arms"]), (1, res["test_noise_recording_1"])):
                if ra == 1 and m not in NOISE_BASED:
                    continue
                D = np.full((32, 32), np.nan)
                for i, ri in enumerate(runs):
                    for j, rj in enumerate(runs):
                        if seeds[i] != seeds[j]:
                            D[i, j] = cc.distance(m, tst[ri], cand[rj], ra, 0)
                sc = a36.score(D, labels, labels, seeds, seeds)
                j = sc["nearest"]
                sc["nearest"] = [runs[k] if k >= 0 else None for k in j]
                sc["nearest_label"] = [labels[k] if k >= 0 else None for k in j]
                # 2 x 2 confusion: rows = true learner of the test network, columns = learner assigned
                sc["confusion"] = {f"{t}->{a}": int(sum(1 for i in range(32) if labels[i] == t and j[i] >= 0
                                                        and labels[j[i]] == a)) for t in CELLS for a in CELLS}
                d_rl = np.nanmin(np.where(np.array(labels)[None] == "rl", D, np.nan), 1)
                d_sl = np.nanmin(np.where(np.array(labels)[None] == "sl", D, np.nan), 1)
                sc["nearest_rl_distance"], sc["nearest_sl_distance"] = d_rl.tolist(), d_sl.tolist()
                store[f"{s:g}"][fig_key] = sc
                print(f"[s={s:g}] {fig_key:9s} ({m}, test noise rec {ra}) {sc['correct']}/{sc['n']} {sc['pct']:.1f} % "
                      f"CI [{sc['ci95_pct'][0]:.0f}, {sc['ci95_pct'][1]:.0f}] confusion {sc['confusion']}", flush=True)
        feats = {r: json.loads((scale_dir(s) / f"{r}.json").read_text()) for r in runs}
        keep = ("ended", "episode_reward", "t_enter_ms", "final_dist_cm", "push_start_disp_cm", "push_hold_disp_cm",
                "push_start_du", "push_hold_du", "co_ended", "cocontraction_pre_go", "cocontraction_hold")
        res["per_network"][f"{s:g}"] = {r: {k: feats[r][k] for k in keep} for r in runs}
        # size of the push-response signature (hand displacement in cm + command change), per network
        for r in runs:
            res["per_network"][f"{s:g}"][r]["push_sig_norm"] = float(np.linalg.norm(tst[r]["push"]))
    # sanity check against the saved task 2 numbers on the training arm
    saved = json.loads((ROOT / "results/motornet/codol/percent_project.json").read_text())["rl_vs_sl"]
    res["sanity_training_arm"] = {k: {"saved": [saved[m]["correct"], saved[m]["n"]],
                                      "exp48_rerecorded": [res["arms"]["1"][k]["correct"], res["arms"]["1"][k]["n"]]}
                                  for k, m in CORE.items()}
    for r in runs:      # is the s = 1 re-recording identical to the saved one?
        a, b = np.load(scale_dir(1.0) / f"{r}.npz"), np.load(ROOT / "results/motornet/codol" / f"{r}.npz")
        res.setdefault("rerecording_max_abs_diff", {})[r] = float(max(
            np.abs(a[k].astype(np.float64) - b[k].astype(np.float64)).max() for k in b.files
            if k != "features_json" and np.issubdtype(b[k].dtype, np.number)))
    print("sanity (saved vs re-recorded, training arm):", res["sanity_training_arm"], flush=True)
    print("re-recording max |diff| over networks:", max(res["rerecording_max_abs_diff"].values()), flush=True)
    (OUT / "scores.json").write_text(json.dumps(res, indent=1, default=float))
    print("wrote", OUT / "scores.json", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("measure", "analyze"))
    ap.add_argument("--scale", type=float)
    a = ap.parse_args()
    if a.stage == "measure":
        assert a.scale in SCALES, a.scale
        measure(a.scale)
    else:
        analyze()


if __name__ == "__main__":
    main()
