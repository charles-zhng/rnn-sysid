"""exp_49: where does PPO's ratio clipping act? (rnn_sysid.clip_where; living log exp_49_clipping_where_2026-12-03.md)

    python scripts/exp49_clip_where.py run --cells codol-fs0.2-clip0.3 --seeds 0-3 [--fracs ...] [--n-warm 16 --n-meas 16]
    python scripts/exp49_clip_where.py summarize           # numpy only; writes results/motornet/exp49/summary.json

`run` replays n_warm ordinary + n_meas instrumented PPO updates from the checkpoint nearest to each training
fraction and writes results/motornet/exp49/raw/<run_id>__<checkpoint>.npz (per-update arrays; keys explained in
summary.json's description) with the values the training run logged at the next log point (metrics_history.pkl).
Seeds of the form 0_diag use the `_diag` retrain of that seed.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
CK = ROOT / "checkpoints/motornet/2link_muscle_mn/codol_reach"
OUT = ROOT / "results/motornet/exp49"
FRACS = (1 / 30, 0.25, 0.5, 29 / 30)
POINT_NAMES = ("start", "quarter", "half", "end")
CELLS = {   # cell -> (clipping limit, role)
    "codol-fs0.2-clip0.3": (0.3, "main"),
    "codol-fs0.2": (0.1, "main"),
    "codol-fs0.2-clip0.03-12e9": (0.03, "main"),
    "codol-fs0.2-clip0.1-12e9": (0.1, "extra"),
    "codol-fs0.2-clip0.03-24e9": (0.03, "extra"),
}
DEFAULT_SEEDS = {"codol-fs0.2": ["0_diag", "1_diag", "2", "3"]}


def run_dir(cell, seed):
    s, _, tag = str(seed).partition("_")
    return CK / f"2link_muscle_mn__gru64__{cell}__s{s}{'_' + tag if tag else ''}"


def pick_checkpoints(d, fracs=FRACS):
    total = json.loads((d / "checkpoints.json").read_text())["effective_total_env_steps"]
    steps = sorted(int(m.group(1)) for p in d.glob("params_step_*.pkl")
                   if (m := re.match(r"params_step_(\d+)\.pkl", p.name)))
    out = []
    for f in fracs:
        s = min(steps, key=lambda x: abs(x / total - f))
        out.append((f"params_step_{s}.pkl", s, s / total))
    return out


def logged_next(d, step0):
    """Training-log values at the first log point after step0 (covers the updates from step0 on)."""
    hist = pickle.load(open(d / "metrics_history.pkl", "rb"))
    nxt = [r for r in hist if r["step"] > step0]
    if not nxt:
        return {}
    r = nxt[0]
    keys = ["training/kl_mean", "training/approx_kl", "training/clip_frac", "training/policy_loss",
            "training/learning_rate", "training/entropy_cost"]
    return {"log_step": int(r["step"]), **{k.split("/")[1]: float(r[k]) for k in keys if k in r}}


def cmd_run(a):
    import jax
    from rnn_sysid import clip_where as cw

    out = Path(a.out) if a.out else OUT
    out.joinpath("raw").mkdir(parents=True, exist_ok=True)
    print(f"jax devices {jax.devices()}", flush=True)
    for cell in a.cells.split(","):
        seeds = a.seeds.split(",") if a.seeds else DEFAULT_SEEDS.get(cell, ["0", "1", "2", "3"])
        b = upd = None
        for seed in seeds:
            d = run_dir(cell, seed)
            for i, (fname, step, frac) in enumerate(pick_checkpoints(d, a.fracs)):
                dest = out / "raw" / f"{d.name}__{fname[:-4]}.npz"
                if dest.exists() and not a.overwrite:
                    print(f"skip {dest.name}", flush=True)
                    continue
                if b is None:
                    b = cw.build(cw.load_config(d))
                    upd = cw.make_update(b)
                t0 = time.time()
                res = cw.replay(d, fname, a.n_warm, a.n_meas, seed=1000 + i, update=upd, b=b)
                log = logged_next(d, step)
                sc = res["scal"]
                diff = np.abs(sc[..., 0] - sc[..., 1]).max()
                rel = diff / max(np.abs(sc[..., 0]).max(), 1e-12)
                print(f"{d.name} {fname} frac={frac:.3f} eps={res['clip_eps']:g} | "
                      f"kl_mean {sc[..., 2].mean():.4g} (log {log.get('kl_mean', float('nan')):.4g}) "
                      f"ratio_out {sc[..., 4].mean():.4f} (log clip_frac {log.get('clip_frac', float('nan')):.4f}) "
                      f"signed clip {sc[..., 5].mean():.4f} lr {sc[..., 6].mean():.3g} ent {sc[..., 7].mean():.4g} "
                      f"| policy-loss copy max|diff| {diff:.2e} (rel {rel:.1e}) | {time.time() - t0:.0f}s",
                      flush=True)
                np.savez_compressed(dest, **res, cell=cell, seed=str(seed), point=POINT_NAMES[i] if a.fracs == FRACS
                                    else str(i), frac=frac, checkpoint=fname,
                                    logged=json.dumps(log), n_warm=a.n_warm, n_meas=a.n_meas)


# ---------------------------------------------------------------- summary (numpy only)

def _frac(num, den):
    return np.where(den > 0, num / np.maximum(den, 1e-30), np.nan)


def per_update_tables(z):
    """Dict of per-update fraction arrays for one npz. binned_<v>: [update, epoch, stat, phase, sign, bin]."""
    from rnn_sysid.clip_where import BINS, STATS
    S = {s: i for i, s in enumerate(STATS)}
    B = z["binned_noise"]
    n, c = B[:, :, S["n"]], B[:, :, S["clipped"]]
    a, ac = B[:, :, S["sum_abs_adv"]], B[:, :, S["sum_abs_adv_clipped"]]
    o = B[:, :, S["ratio_out"]]
    t = {}
    t["overall"] = _frac(c.sum((1, 2, 3, 4)), n.sum((1, 2, 3, 4)))
    t["ratio_out_overall"] = _frac(o.sum((1, 2, 3, 4)), n.sum((1, 2, 3, 4)))
    t["by_phase"] = _frac(c.sum((1, 3, 4)), n.sum((1, 3, 4)))                     # [u, phase]
    t["by_sign"] = _frac(c.sum((1, 2, 4)), n.sum((1, 2, 4)))                      # [u, sign(neg,pos)]
    t["by_phase_sign"] = _frac(c.sum((1, 4)), n.sum((1, 4)))                      # [u, phase, sign]
    t["by_epoch"] = _frac(c.sum((2, 3, 4)), n.sum((2, 3, 4)))                     # [u, epoch]
    t["phase_share"] = _frac(n.sum((1, 3, 4)), n.sum((1, 2, 3, 4))[:, None])      # [u, phase]
    t["adv_weight_removed"] = _frac(ac.sum((1, 2, 3, 4)), a.sum((1, 2, 3, 4)))
    t["adv_weight_removed_by_phase"] = _frac(ac.sum((1, 3, 4)), a.sum((1, 3, 4)))
    t["adv_weight_removed_by_sign"] = _frac(ac.sum((1, 2, 4)), a.sum((1, 2, 4)))
    for v in BINS:
        Bv = z[f"binned_{v}"]
        nv, cv = Bv[:, :, S["n"]], Bv[:, :, S["clipped"]]
        t[f"by_{v}"] = _frac(cv.sum((1, 2, 3)), nv.sum((1, 2, 3)))                # [u, bin]
        t[f"by_{v}_phase"] = _frac(cv.sum((1, 3)), nv.sum((1, 3)))                # [u, phase, bin]
        t[f"count_{v}"] = nv.sum((1, 2, 3))                                       # [u, bin]
        t[f"count_{v}_phase"] = nv.sum((1, 3))                                    # [u, phase, bin]
    return t


def _stats(per_seed, per_seed_update_sd):
    x = np.asarray(per_seed, float)
    with np.errstate(all="ignore"):
        return {"mean": np.nanmean(x, 0).tolist(), "sd_seeds": np.nanstd(x, 0, ddof=1).tolist() if len(x) > 1 else None,
                "min_seed": np.nanmin(x, 0).tolist(), "max_seed": np.nanmax(x, 0).tolist(),
                "sd_updates_mean": np.nanmean(np.asarray(per_seed_update_sd, float), 0).tolist(), "n_seeds": len(x),
                "per_seed": x.tolist()}


def cmd_summarize(a):
    from rnn_sysid.clip_where import BINS, PHASES, RAW_FIELDS, SCALARS, STATS
    files = sorted((OUT / "raw").glob("*.npz"))
    groups = {}
    checks = []
    for f in files:
        z = np.load(f, allow_pickle=False)
        cell, point = str(z["cell"]), str(z["point"])
        t = per_update_tables(z)
        groups.setdefault((cell, point), []).append((str(z["seed"]), t, z))
        sc = z["scal"]
        log = json.loads(str(z["logged"]))
        checks.append({"file": f.name, "cell": cell, "seed": str(z["seed"]), "point": point,
                       "checkpoint": str(z["checkpoint"]), "frac": float(z["frac"]),
                       "clip_eps": float(z["clip_eps"]),
                       "policy_loss_copy_max_abs_diff": float(np.abs(sc[..., 0] - sc[..., 1]).max()),
                       "policy_loss_max_abs": float(np.abs(sc[..., 0]).max()),
                       "kl_mean_replay": float(sc[..., 2].mean()), "kl_mean_logged": log.get("kl_mean"),
                       "approx_kl_replay": float(sc[..., 3].mean()), "approx_kl_logged": log.get("approx_kl"),
                       "ratio_out_eps_replay": float(sc[..., 4].mean()), "clip_frac_logged": log.get("clip_frac"),
                       "kl_mean_warmup": float(z["warm_scal"][..., 2].mean()) if z["warm_scal"].size else None,
                       "ratio_out_eps_warmup": float(z["warm_scal"][..., 4].mean()) if z["warm_scal"].size else None,
                       "learning_rate_replay": float(sc[..., 6].mean()), "learning_rate_logged": log.get("learning_rate"),
                       "entropy_cost_replay": float(sc[..., 7].mean()), "entropy_cost_logged": log.get("entropy_cost"),
                       "log_step": log.get("log_step")})
    summary = {}
    for (cell, point), items in sorted(groups.items()):
        keys = items[0][1].keys()
        entry = {"clip_eps": float(items[0][2]["clip_eps"]), "seeds": [s for s, _, _ in items],
                 "frac": float(np.mean([float(z["frac"]) for _, _, z in items])),
                 "n_updates_per_seed": int(items[0][2]["scal"].shape[0])}
        for k in keys:
            if k.startswith("count_"):
                entry[k] = np.sum([np.nansum(t[k], 0) for _, t, _ in items], 0).tolist()
                continue
            per_seed = [np.nanmean(t[k], 0) for _, t, _ in items]
            per_sd = [np.nanstd(t[k], 0, ddof=1) for _, t, _ in items]
            entry[k] = _stats(per_seed, per_sd)
        summary.setdefault(cell, {})[point] = entry
    desc = {
        "overview": "exp_49. For each cell (PPO clipping limit) and training point, N = 16 instrumented PPO updates per "
                    "seed were replayed from the checkpoint nearest the training fraction (after 16 warm-up updates; "
                    "see exp_49 log). A sample = one (env, time step) in one minibatch of one epoch (4 epochs x 16 "
                    "minibatches x 32768 samples per update). 'Clipped' = r > 1+eps with advantage A > 0, or r < 1-eps "
                    "with A < 0, where r = pi_current/pi_behaviour of the joint 6-d action and A is the advantage after "
                    "brax's per-minibatch normalisation.",
        "statistics": "Every fraction entry has: mean = mean over seeds of the per-seed mean over the 16 updates; "
                      "sd_seeds = SD over seeds of those per-seed means (ddof 1); min_seed / max_seed; "
                      "sd_updates_mean = SD over the 16 updates within a seed, averaged over seeds; per_seed.",
        "phases": f"index 0..2 = {list(PHASES)}: hold_start = step < 20 (go cue not shown); reach = go cue shown and "
                  "hand not yet inside the 1 cm target since the go cue; hold_target = after the first step with the "
                  "hand inside the target (later steps count as hold even if the hand leaves again).",
        "sign": "index 0 = A <= 0, 1 = A > 0.",
        "overall": "clipped fraction over all samples.",
        "ratio_out_overall": "fraction with |r - 1| > eps regardless of A (the quantity the training logs call clip_frac).",
        "by_phase": "clipped fraction per phase [phase].",
        "by_sign": "clipped fraction per advantage sign [sign].",
        "by_phase_sign": "[phase][sign].",
        "by_epoch": "clipped fraction per epoch 1..4 [epoch].",
        "phase_share": "share of samples in each phase [phase].",
        "adv_weight_removed": "sum of |A| over clipped samples / sum of |A| over all samples (the share of the "
                              "unclipped objective's gradient weight that clipping removes).",
        "adv_weight_removed_by_phase": "the same within each phase [phase].",
        "adv_weight_removed_by_sign": "the same within each advantage sign [sign].",
        "by_<v>": "clipped fraction per bin of variable v [bin]; by_<v>_phase: [phase][bin]; count_<v>(_phase): "
                  "number of samples per bin summed over seeds and updates (all epochs).",
        "bins": {k: [None if not np.isfinite(e) else float(e) for e in v] for k, v in BINS.items()},
        "variables": "noise = |z|, the norm of the 6-d action-noise draw in units of the fixed pre-sigmoid SD 0.2 "
                     "((raw action - behaviour mean) / 0.2; chi distribution with 6 dof); err_target = hand-to-target "
                     "distance (m) in the observation (the target is shown from the first step); err_objective = "
                     "distance from the hand to the current objective (start before the go cue, target after; the "
                     "reward's error); abs_adv = |normalised A|; time = step in the trial (10-step bins); "
                     "logratio = log r.",
        "checks": "per npz: policy_loss_copy_max_abs_diff = max over minibatches of |brax policy_loss - policy loss "
                  "recomputed from the per-sample copy|; kl_mean / approx_kl / ratio_out_eps (fraction |r-1|>eps) "
                  "mean over the instrumented updates vs the value the training run logged at the next log point "
                  "(mean over the training epoch that starts at the checkpoint); *_warmup = the same over warm-up "
                  "updates; learning_rate / entropy_cost replay vs logged.",
        "raw_files": "results/motornet/exp49/raw/<run>__<checkpoint>.npz: binned_<v> [update, epoch, stat, phase, sign, "
                     f"bin] with stat in {list(STATS)}; raw [update, epoch, minibatch, 64, field] a random subsample "
                     f"of samples with fields {list(RAW_FIELDS)}; scal [update, epoch, minibatch, field] with fields "
                     f"{list(SCALARS)}; warm_scal the same for warm-up updates; logged = training-log values.",
    }
    cells = {c: {"clip_eps": e, "role": r} for c, (e, r) in CELLS.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps({"description": desc, "cells": cells, "summary": summary,
                                                  "checks": checks}, indent=1, default=float))
    print(f"wrote {OUT / 'summary.json'} from {len(files)} files")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--cells", default=",".join(CELLS))
    r.add_argument("--seeds", default="")
    r.add_argument("--fracs", type=lambda s: tuple(float(x) for x in s.split(",")), default=FRACS)
    r.add_argument("--n-warm", type=int, default=16)
    r.add_argument("--n-meas", type=int, default=16)
    r.add_argument("--overwrite", action="store_true")
    r.add_argument("--out", default="", help="output folder instead of results/motornet/exp49 (smoke runs)")
    sub.add_parser("summarize")
    a = ap.parse_args()
    {"run": cmd_run, "summarize": cmd_summarize}[a.cmd](a)


if __name__ == "__main__":
    main()
