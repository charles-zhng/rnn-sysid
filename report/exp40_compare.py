"""exp_40: distances of the penalized and continued networks to the standard sets on task 2 (signatures and distances
of report/codol_compare.py, recordings of scripts/codol_measure.py / scripts/exp40_measure.py).

For every exp_40 run (results/motornet/codol/*x40*.npz) and each measure:
  to_sl   median distance to the 16 standard supervised networks (codol-sl), same seed excluded
  to_rl   median distance to the 16 standard RL networks (codol), same seed excluded
  to_src  distance to the network it started from (trained-start penalty runs: codol-sl of the same seed; return
          runs: the alternative; RL warm starts: the source run named in the tag "_x40w-<source cell>")
Reference statistics: within-SL median pairwise distance (the unit), within-RL median, RL-to-SL median, and the
spread limit = the largest "median distance to the other standard SL networks" over the 16 standard SL networks
(a run is outside the standard spread on a measure if its to_sl exceeds this). Writes results/motornet/exp40/compare.json.

    python report/exp40_compare.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "report"))
import codol_compare as cc        # noqa: E402

OUT = ROOT / "results/motornet/exp40"
SL, RL = "codol-sl", "codol"


def rn(cell, s):
    return f"2link_muscle_mn__gru64__{cell}__s{s}"


def seed_of(run):
    return int(re.search(r"__s(\d+)", run).group(1))


def source_of(run):
    s = seed_of(run)
    m = re.search(r"_x40w-(.+)$", run)
    if m:
        return rn(SL, s) if m.group(1) == "std" else rn(m.group(1), s)
    cfg = cc.CKPT / run / "config.json"
    if cfg.exists():
        init = json.loads(cfg.read_text())["trainer"].get("init_run", "random")
        return None if init == "random" else init
    return None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = sorted(p.stem for p in cc.RES.glob("*x40*.npz"))
    std = {"sl": [rn(SL, s) for s in range(16)], "rl": [rn(RL, s) for s in range(16)]}
    need = set(runs) | set(std["sl"]) | set(std["rl"]) | {source_of(r) for r in runs if source_of(r)}
    sigs = {r: cc.load_signatures(r) for r in sorted(need)}
    print(f"{len(runs)} exp_40 runs, {len(sigs)} signatures", flush=True)
    ref, res = {}, {r: {"seed": seed_of(r), "source": source_of(r)} for r in runs}
    for r in runs:
        ev = cc.CKPT / r / "codol_eval.json"
        if ev.exists():
            e = json.loads(ev.read_text())
            res[r].update(ended=e["ended"], episode_reward=e["episode_reward"], plateau_pct=e.get("plateau_pct"))
    for m in cc.MEASURES:
        D = {}
        for a in ("sl", "rl"):
            for b in ("sl", "rl"):
                D[a, b] = np.array([[cc.distance(m, sigs[x], sigs[y]) if i != j else np.nan
                                     for j, y in enumerate(std[b])] for i, x in enumerate(std[a])])
        iu = np.triu_indices(16, 1)
        unit = float(np.nanmedian(D["sl", "sl"][iu]))
        own = np.nanmedian(D["sl", "sl"], 1)
        own_rl = np.nanmedian(D["rl", "sl"], 1)                                  # each RL net to the SL nets
        ref[m] = dict(unit=unit, within_sl=unit, within_rl=float(np.nanmedian(D["rl", "rl"][iu])),
                      rl_to_sl=float(np.nanmedian(D["rl", "sl"])), spread_max=float(own.max()),
                      own_sl=own.tolist(), rl_own_to_sl=own_rl.tolist(),
                      rl_own_to_rl=np.nanmedian(D["rl", "rl"], 1).tolist(),
                      sl_own_to_rl=np.nanmedian(D["sl", "rl"], 1).tolist())
        for r in runs:
            s = seed_of(r)
            d_sl = [cc.distance(m, sigs[r], sigs[x]) for k, x in enumerate(std["sl"]) if k != s]
            d_rl = [cc.distance(m, sigs[r], sigs[x]) for k, x in enumerate(std["rl"]) if k != s]
            src = res[r]["source"]
            res[r][m] = dict(to_sl=float(np.median(d_sl)), to_rl=float(np.median(d_rl)),
                             to_src=float(cc.distance(m, sigs[r], sigs[src])) if src else None)
        print(f"{m}: unit {unit:.4g}, spread max {own.max() / unit:.2f} units, RL-SL {ref[m]['rl_to_sl'] / unit:.2f}",
              flush=True)
    (OUT / "compare.json").write_text(json.dumps(dict(ref=ref, runs=res), indent=1))
    print("wrote", OUT / "compare.json")
    for r in runs:
        x = res[r]
        print(f"{r.split('__', 2)[2]}: R {x.get('episode_reward', float('nan')):.3f} ended {x.get('ended', 0):.3f} | "
              + " ".join(f"{m[:6]} {x[m]['to_sl'] / ref[m]['unit']:.2f}/{x[m]['to_rl'] / ref[m]['unit']:.2f}"
                         + ("*" if x[m]["to_sl"] > ref[m]["spread_max"] else "") for m in cc.MEASURES), flush=True)


if __name__ == "__main__":
    main()
