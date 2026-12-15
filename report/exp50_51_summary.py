"""exp_50 / exp_51 summary: per cell, median and interquartile range over its 16 networks of the position between the
learners (supervised set `codol-sl` = 0, RL set `codol` = 1) and of a few scalar features, next to the reference
cells and the end sets.

Distance measures (report/codol_compare.py signatures and distances; pairs between different seeds only):
  per-network position  pos_i = median_j d(i, sup_j) / (median_j d(i, sup_j) + median_j d(i, RL_j)), j != i
  set-level position    report/codol_ladder.py's rule (medians over all pairs), its 95 % bootstrap
                        (codol_ladder.boot_position) and the nearest-RL count among 16 RL + 16 supervised networks
  End sets: matrices from distances_project.npz (as codol_ladder.py); other cells: c2.cross on the signatures.
Scalars: hold_n_slow, hold_B_norm, cocontraction_pre_go (results/motornet/codol/<run>.json) and episode_reward
(<run>/codol_eval.json): raw median / IQR and the per-network linear position (x - med(codol-sl)) / (med(codol) -
med(codol-sl)). Training status: codol_ladder.features_and_training. exp_51 also: policy change per batch
(codol_clip_series.policy_change, as report/codol_small_step.py: brax kl_mean and ppo_diag ratio_out_<e>, mean over
log points 2..end of each run). exp_50 embeds results/motornet/exp50/positions_along_training.json if present.
Checks: every cell already in critic_long / small_step / ladder_nocritic JSONs reproduces its saved set-level
position and nearest count (asserted, rtol 1e-9), and its saved KL median (exp_51).

    python report/exp50_51_summary.py --exp 50|51 [--cells a,b] [--out path.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "report"))
import codol_clip_series as ccs  # noqa: E402
import codol_ladder as cl  # noqa: E402

a36, c2, cc, cp = cl.a36, cl.c2, cl.cc, cl.cp
SEEDS = cl.SEEDS
ENDS = {"codol-sl": "sl", "codol": "rl"}
EXPS = {
    "50": {"new": {"codol-fs0.2-pgcritic": "train_pg with a learned critic, 48e9 steps",
                   "codol-fs0.2-a2c-lam1-lr1e-3-48e9": "critic as baseline (A2C, GAE lambda 1), lr 1e-3, 48e9 steps"},
           "refs": {"codol-fs0.2-pglin": "train_pg, no critic (fitted linear baseline), 48e9 steps",
                    "codol-fs0.2-a2c-lam1-48e9": "critic as baseline (A2C, GAE lambda 1), lr 3e-3, 48e9 steps"}},
    "51": {"new": {"codol-fs0.2-noclip-alr45-24e9": "no clipping, actor learning rate / 45, 24e9 steps",
                   "codol-fs0.2-noclip-alr80-24e9": "no clipping, actor learning rate / 80, 24e9 steps (matched to exp_45 lr/60)"},
           "refs": {"codol-fs0.2-noclip-lr45-24e9": "no clipping, learning rate / 45, 24e9 steps (exp_45)",
                    "codol-fs0.2-noclip-lr60-24e9": "no clipping, learning rate / 60, 24e9 steps (exp_45)",
                    "codol-fs0.2-clip0.3": "clip 0.3 (KL about 0.013)",
                    "codol-fs0.2-clip0.1-12e9": "clip 0.1, 12e9 steps (KL about 0.004)",
                    "codol-fs0.2": "clip 0.1, standard PPO (KL about 0.004)"}},
}
END_LABELS = {"codol-sl": "supervised end set", "codol": "RL end set"}
DIST = ("fb_filter", "inputdsa_irf", "push", "geometry", "DSA")
SCALARS = ("hold_n_slow", "hold_B_norm", "cocontraction_pre_go", "episode_reward")
KL_KEYS = ("kl_mean", "ratio_out_0.1", "ratio_out_0.3")
SAVED = {"critic_long": cl.RES / "critic_long_project.json", "small_step": cl.RES / "small_step_project.json",
         "ladder_nocritic": cl.RES / "ladder_nocritic_project.json"}
POS_ALONG = ROOT / "results/motornet/exp50/positions_along_training.json"

DESCRIPTION = {
    "exp": "experiment number (50 or 51)",
    "cells": "cell -> {label, role: new | reference | end}; 16 networks each (seeds 0-15)",
    "ends": "the two reference sets defining the scale: codol-sl (supervised, 0) and codol (RL, 1)",
    "distance_measures": "measure key -> plain name: fb_filter = feedback filter, inputdsa_irf = InputDSA input "
                         "response, push = push response, geometry = neural activity patterns (1 - linear CKA), "
                         "DSA = autonomous DSA",
    "position": "measure -> cell -> {per_network: {median, q25, q75, values (seed order)} of pos_i = d_S,i / (d_S,i + "
                "d_R,i), d_S,i / d_R,i = median distance of network i to the 16 codol-sl / codol networks, same seed "
                "excluded; set_level: medians over all pairs of different seeds (codol_ladder.py rule); "
                "set_level_ci95: bootstrap over the cell's 16 networks (codol_ladder.boot_position, 2000 draws, "
                "rng seed 0 per cell and measure); nearest_rl: networks whose nearest of 16 RL + 16 supervised "
                "networks (same seed excluded) is RL, out of n}",
    "scalars": "feature -> cell -> {raw: {median, q25, q75, values}, linear_position: per network (x - median of "
               "codol-sl) / (median of codol - median of codol-sl), {median, q25, q75, values}}; hold_n_slow = slow "
               "modes at the target hold (|eig dF/dh| > 0.9), hold_B_norm = sensory input gain at the hold "
               "(norm of dF/ds), cocontraction_pre_go = co-contraction before the go cue, episode_reward = test "
               "reward on the 256 fixed reaches (codol_eval.json)",
    "scalar_end_medians": "feature -> {codol-sl, codol}: the medians defining the linear position",
    "training": "codol_ladder.features_and_training per cell (end sets under 'supervised (codol-sl)' / 'RL (codol)'): "
                "reward mean/min/max, ended_min, n_all_ended (ended >= 0.95), n_plateau_ckpt (|80 % checkpoint -> "
                "final| <= 2 %), plateau_ckpt_pct_range, n_plateau_curve",
    "policy_change": "(exp_51) cell -> metric -> {median, q25, q75, n, per_run, n_log_points}: per run the mean over "
                     "log points 2..end of brax kl_mean (KL per batch) and of ppo_diag ratio_out_0.1 / ratio_out_0.3 "
                     "(fraction of ratios beyond 0.1 / 0.3), codol_clip_series.policy_change; codol-fs0.2's ratio "
                     "metrics come from its two _diag retrains (n = 2)",
    "checks": "saved JSON values reproduced by this run (source, cell, measure, saved, here); all asserted",
    "positions_along_training": "(exp_50) content of results/motornet/exp50/positions_along_training.json "
                                "(report/codol_ladder_checkpoints.py --set exp50), or a note if not yet written",
    "distances_npz": "file with every distance matrix used (key '<measure>|<cell>|sl' or '|rl', rows = the cell's seeds)",
}


# ---------------------------------------------------------------------------------------------- pure functions
def q(v):
    v = np.asarray(v, float)
    return dict(median=float(np.nanmedian(v)), q25=float(np.nanpercentile(v, 25)), q75=float(np.nanpercentile(v, 75)),
                values=[float(x) for x in v])


def per_network_position(Ms, Mr):
    """pos_i = median_j Ms[i, j] / (median_j Ms[i, j] + median_j Mr[i, j]) over finite entries (same seed = NaN)."""
    dS, dR = np.nanmedian(Ms, 1), np.nanmedian(Mr, 1)
    return dS / (dS + dR)


def set_position(Ms, Mr):
    """codol_ladder.py's rule: median over all finite pairs to supervised / (that + median over pairs to RL)."""
    dS, dR = np.median(c2.vals(Ms, False)), np.median(c2.vals(Mr, False))
    return float(dS / (dS + dR))


def linear_position(x, med_sl, med_rl):
    return (np.asarray(x, float) - med_sl) / (med_rl - med_sl)


def position_entry(Ms, Mr, seed=0):
    sc = a36.score(np.concatenate([Mr, Ms], 1), ["x"] * 16, ["rl"] * 16 + ["sl"] * 16, SEEDS, SEEDS * 2,
                   assigned_to="rl")
    return dict(per_network=q(per_network_position(Ms, Mr)), set_level=set_position(Ms, Mr),
                set_level_ci95=cl.boot_position(Ms, Mr, np.random.default_rng(seed)),
                nearest_rl=int(sc["correct"]), n=int(sc["n"]))


# ---------------------------------------------------------------------------------------------- data
def missing(cells):
    """{cell: [missing paths]} for the measurement npz/json and the evaluation JSON of seeds 0-15."""
    out = {}
    for c in cells:
        need = [p for s in SEEDS for p in (cl.RES / f"{cc.run_name(c, s)}.npz", cl.RES / f"{cc.run_name(c, s)}.json",
                                           cl.CK / cc.run_name(c, s) / "codol_eval.json")]
        if (miss := [str(p) for p in need if not p.exists()]):
            out[c] = miss
    return out


def matrices(cell, m, sigs, npz):
    """(Ms, Mr): 16 x 16 distances of the cell's networks (rows) to codol-sl and codol (columns), same seed NaN."""
    if cell in ENDS:
        M = cp.matrices(npz, m)
        return (M[("sl", "sl")], M[("rl", "sl")].T) if cell == "codol-sl" else (M[("rl", "sl")], M[("rl", "rl")])
    return c2.cross(sigs[cell], sigs["codol-sl"], m, False), c2.cross(sigs[cell], sigs["codol"], m, False)


def saved_values():
    """{(cell, measure): (source, set position, nearest count)} from the earlier experiments' JSONs."""
    out = {}
    d = json.loads(SAVED["ladder_nocritic"].read_text())
    for m, pos in d["position"].items():
        out[("codol-sl", m)] = ("ladder_nocritic", pos["supervised"], None)
        out[("codol", m)] = ("ladder_nocritic", pos["RL"], None)
        for k, r in d["rungs"].items():
            out[(r["cell"], m)] = ("ladder_nocritic", pos[k], d["percent_nearest_rl"][m][k]["correct"])
    d = json.loads(SAVED["small_step"].read_text())
    for m, pos in d["position"].items():
        for k, g in d["groups"].items():
            out[(g["cell"], m)] = ("small_step", pos[k], d["percent_nearest_rl"][m][k]["correct"])
    d = json.loads(SAVED["critic_long"].read_text())
    for cell, L in d["learners"].items():
        p = L["points"][-1]
        if p["run_tag"] == cell:   # final run
            for m in p["position"]:
                out[(cell, m)] = ("critic_long", p["position"][m], p["nearest_rl"][m])
    return out


def saved_kl():
    d = json.loads(SAVED["small_step"].read_text())
    return {g["cell"]: d["policy_change"][k]["kl_mean"]["median"] for k, g in d["groups"].items()}


def policy_change(cells):
    for c in cells:   # register in codol_clip_series' tables, keyed by cell (as codol_small_step.py does)
        ccs.SERIES.setdefault(c, (c, None, c))
    ccs.DIAG_TAG["codol-fs0.2"] = "_diag"
    pc = ccs.policy_change(cells)
    out = {}
    for c in cells:
        out[c] = {k: dict(median=v["median"], q25=v["q25"], q75=v["q75"], n=v["n"], per_run=v["per_run"],
                          n_log_points=len(v["step"]))
                  for k, v in pc[c].items() if k in KL_KEYS}
    return out


# ---------------------------------------------------------------------------------------------- main
def summarize(exp, cells, out_path):
    spec = EXPS[exp]
    role = {**{c: "new" for c in spec["new"]}, **{c: "reference" for c in spec["refs"]}}
    labels = {**spec["new"], **spec["refs"], **END_LABELS}
    unknown = [c for c in cells if c not in role]
    assert not unknown, f"cells not in experiment {exp}: {unknown}"
    allc = list(cells) + list(ENDS)
    miss = missing(allc)
    if miss:
        raise SystemExit("MISSING files (seeds 0-15 must be evaluated and measured):\n" + "\n".join(
            f"  {c}: {len(v)} files, e.g. {v[0]}" for c, v in miss.items()))
    out = {"description": DESCRIPTION, "exp": exp,
           "cells": {c: {"label": labels[c], "role": role.get(c, "end")} for c in allc},
           "ends": {"supervised": "codol-sl", "RL": "codol"},
           "distance_measures": {m: cc.MEASURES[m][0].replace("\n", " ") for m in DIST},
           "position": {}, "scalars": {}, "scalar_end_medians": {}, "checks": []}
    npz = np.load(cl.RES / "distances_project.npz")
    sigs = {c: [cc.load_signatures(cc.run_name(c, s)) for s in SEEDS] for c in list(cells) + ["codol-sl", "codol"]}
    print("signatures loaded", flush=True)
    saved, save = saved_values(), {}
    for m in DIST:
        t0 = time.time()
        out["position"][m] = {}
        for c in allc:
            Ms, Mr = matrices(c, m, sigs, npz)
            save[f"{m}|{c}|sl"], save[f"{m}|{c}|rl"] = Ms, Mr
            e = out["position"][m][c] = position_entry(Ms, Mr)
            if (c, m) in saved:
                src, pos, near = saved[(c, m)]
                assert np.isclose(e["set_level"], pos, rtol=1e-9), (c, m, e["set_level"], pos, src)
                assert near is None or near == e["nearest_rl"], (c, m, e["nearest_rl"], near, src)
                out["checks"].append(dict(source=src, cell=c, measure=m, saved=pos, here=e["set_level"],
                                          saved_nearest=near, here_nearest=e["nearest_rl"]))
        print(f"{m:13s} ({time.time() - t0:.0f} s) " + " | ".join(
            f"{c}: set {e['set_level']:.3f} [{e['set_level_ci95'][0]:.2f}, {e['set_level_ci95'][1]:.2f}] "
            f"per-net {e['per_network']['median']:.3f} ({e['nearest_rl']}/16)"
            for c, e in out["position"][m].items()), flush=True)
    for f in SCALARS:
        raw = {}
        for c in allc:
            if f == "episode_reward":
                raw[c] = [json.loads((cl.CK / cc.run_name(c, s) / "codol_eval.json").read_text())[f] for s in SEEDS]
            else:
                raw[c] = [json.loads((cl.RES / f"{cc.run_name(c, s)}.json").read_text())[f] for s in SEEDS]
        msl, mrl = float(np.median(raw["codol-sl"])), float(np.median(raw["codol"]))
        out["scalar_end_medians"][f] = {"codol-sl": msl, "codol": mrl}
        out["scalars"][f] = {c: dict(raw=q(v), linear_position=q(linear_position(v, msl, mrl))) for c, v in raw.items()}
        print(f"{f:22s} " + " | ".join(f"{c}: {v['raw']['median']:.4g} (lin {v['linear_position']['median']:.2f})"
                                       for c, v in out["scalars"][f].items()), flush=True)
    for c in cells:   # lets codol_ladder.features_and_training look the cells up
        cl.RUNGS.setdefault(c, (c, labels[c]))
    _, out["training"] = cl.features_and_training(list(cells))
    for g, v in out["training"].items():
        print("training", g, v, flush=True)
    if exp == "51":
        out["policy_change"] = policy_change(list(cells))
        kl = saved_kl()
        for c, v in out["policy_change"].items():
            if c in kl:
                assert np.isclose(v["kl_mean"]["median"], kl[c], rtol=1e-9), (c, v["kl_mean"]["median"], kl[c])
                out["checks"].append(dict(source="small_step", cell=c, measure="kl_mean median",
                                          saved=kl[c], here=v["kl_mean"]["median"]))
            print("policy change", c, {k: (round(x["median"], 5), x["n"], x["n_log_points"]) for k, x in v.items()},
                  flush=True)
    if exp == "50":
        out["positions_along_training"] = (json.loads(POS_ALONG.read_text()) if POS_ALONG.exists() else
                                           f"not yet written: {POS_ALONG.relative_to(ROOT)}")
    print(f"checks: {len(out['checks'])} saved values reproduced", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    npz_path = out_path.with_name(out_path.stem + "_distances.npz")
    out["distances_npz"] = str(npz_path)
    out_path.write_text(json.dumps(out, indent=1, default=float))
    np.savez(npz_path, **save)
    print("wrote", out_path, npz_path, flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=tuple(EXPS), required=True)
    ap.add_argument("--cells", default="", help="comma/colon-separated subset (default: new + reference cells)")
    ap.add_argument("--out", default="", help="default results/motornet/exp<exp>/summary.json")
    a = ap.parse_args()
    spec = EXPS[a.exp]
    cells = [c for c in a.cells.replace(":", ",").split(",") if c] or list(spec["new"]) + list(spec["refs"])
    out = Path(a.out) if a.out else ROOT / f"results/motornet/exp{a.exp}/summary.json"
    summarize(a.exp, cells, out)


if __name__ == "__main__":
    main()
