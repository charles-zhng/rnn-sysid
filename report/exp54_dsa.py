"""exp_54 (PRELIMINARY, 2 seeds per cell): position of the final networks of the equal-settings learner ladder between
the supervised set `codol-sl` (0) and the RL set `codol` (1), with the rules of report/exp50_51_summary.py:
  per-network position  pos_i = median_j d(i, sup_j) / (median_j d(i, sup_j) + median_j d(i, RL_j)), j != i
  set-level position    medians over all pairs (codol_ladder.py's rule); no bootstrap (2 networks)
  rescaled              (pos - median pos of the supervised set) / (median pos of the RL set - that), so the supervised
                        set's networks are at 0 and the RL set's at 1 (as the exp_50 summary table)
Measures: DSA (autonomous), geometry (neural activity patterns), fb_filter (feedback filter). Signatures of the pilot
networks are computed from results/motornet/exp54/measure/<run>.npz (codol_measure.py output) and cached in
results/motornet/exp54/measure/sig; the reference signatures are read from results/motornet/codol/sig.
Also: test reward, fraction ended, plateau from <run>/codol_eval.json and the reward curve from codol_ckpt_curve.json.

    python report/exp54_dsa.py   -> results/motornet/exp54/summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "report"))
import exp50_51_summary as es  # noqa: E402

cl, cc, c2, cp = es.cl, es.cc, es.c2, es.cp
OUT = ROOT / "results/motornet/exp54"
MEAS = OUT / "measure"
PILOT_SEEDS = (0, 1)
CELLS = {  # cell -> (rung, label, env steps per checkpoint unit)
    "codol-fs0.2-pglin-eq48e9": (1, "whole trials, no critic (linear baseline)", 524_000),
    "codol-fs0.2-pgcritic-eq48e9": (2, "+ learned critic as baseline, whole trials", 524_000),
    "codol-fs0.2-a2c-eq48e9": (3, "+ 64-step rollouts bootstrapped from the critic, 1 x 1", 1),
    "codol-fs0.2-noclip-eq48e9": (4, "+ 4 epochs x 16 minibatches, no clipping", 1),
    "codol-fs0.2-eq48e9": (5, "+ clipping 0.1 (codol-fs0.2 recipe)", 1),
}
MEASURES = ("DSA", "geometry", "fb_filter")


def pilot_signatures(cell):
    """16-long list (cl.SEEDS) with the pilot seeds' signatures and None elsewhere (c2.cross skips None)."""
    res, sig = cc.RES, cc.SIG
    cc.RES, cc.SIG = MEAS, MEAS / "sig"
    try:
        return [cc.load_signatures(cc.run_name(cell, s)) if s in PILOT_SEEDS else None for s in cl.SEEDS]
    finally:
        cc.RES, cc.SIG = res, sig


def training_status(cell, seed, unit):
    d = cl.CK / cc.run_name(cell, seed)
    ev = json.loads((d / "codol_eval.json").read_text())
    curve = json.loads((d / "codol_ckpt_curve.json").read_text()) if (d / "codol_ckpt_curve.json").exists() else []
    return dict(episode_reward=ev["episode_reward"], ended=ev["ended"], ckpt80_file=ev.get("ckpt80_file"),
                ckpt80_episode_reward=ev.get("ckpt80_episode_reward"), plateau_ckpt_pct=ev.get("plateau_ckpt_pct"),
                curve=[dict(env_steps=r["update"] * unit, episode_reward=r["episode_reward"], ended=r["ended"])
                       for r in curve])


def main():
    npz = np.load(cl.RES / "distances_project.npz")
    refs = {"codol-sl": [cc.load_signatures(cc.run_name("codol-sl", s)) for s in cl.SEEDS],
            "codol": [cc.load_signatures(cc.run_name("codol", s)) for s in cl.SEEDS]}
    ends = {}
    for m in MEASURES:
        ends[m] = {c: float(np.median(es.per_network_position(*es.matrices(c, m, None, npz)))) for c in es.ENDS}
    out = {"preliminary": "2 seeds per cell; positions are not comparable in precision to the 16-network sets",
           "rules": __doc__, "end_sets_per_network_median": ends, "cells": {}}
    for cell, (rung, lab, unit) in CELLS.items():
        sig = pilot_signatures(cell)
        row = dict(rung=rung, label=lab, seeds={s: training_status(cell, s, unit) for s in PILOT_SEEDS},
                   position={})
        for m in MEASURES:
            Ms = c2.cross(sig, refs["codol-sl"], m, False)
            Mr = c2.cross(sig, refs["codol"], m, False)
            pn = es.per_network_position(Ms, Mr)[list(PILOT_SEEDS)]
            lo, hi = ends[m]["codol-sl"], ends[m]["codol"]
            row["position"][m] = dict(per_network=[float(x) for x in pn],
                                      per_network_rescaled=[float((x - lo) / (hi - lo)) for x in pn],
                                      set_level=es.set_position(Ms, Mr))
        out["cells"][cell] = row
        print(f"rung {rung} {cell}: reward " + ", ".join(
            f"s{s} {row['seeds'][s]['episode_reward']:.3f} (ended {row['seeds'][s]['ended']:.2f}, plateau "
            f"{row['seeds'][s]['plateau_ckpt_pct']:+.2f} %)" for s in PILOT_SEEDS) + " | " + " | ".join(
            f"{m} raw {row['position'][m]['per_network']} rescaled "
            f"{np.round(row['position'][m]['per_network_rescaled'], 2).tolist()}" for m in MEASURES), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, default=float))
    print("wrote", OUT / "summary.json", flush=True)


if __name__ == "__main__":
    main()
