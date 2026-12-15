"""exp_58: summarise RL throughput benchmark logs and compare final params bitwise.

Usage: python scripts/exp58_summary.py JOBID [JOBID ...] [--compare RUN_A RUN_B ...]
  Logs: logs/exp58/<job>_<phase>_<i>.log. Throughput = median brax training/sps over evals 3..end.
  --compare: pairs of run names under checkpoints/motornet/2link_muscle_mn/codol_reach/; reports whether
  params_final.pkl (and every params_step_*.pkl) are bitwise identical, else the max abs difference.
"""

import argparse
import glob
import pickle
import re
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "checkpoints/motornet/2link_muscle_mn/codol_reach"


def sps_of(log):
    vals = [float(m.group(1).replace(",", "")) for m in re.finditer(r"sps\s+([\d,]+)", Path(log).read_text())]
    vals = [v for v in vals if v > 0]
    rew = re.findall(r"reward\s+(-?[\d.]+)", Path(log).read_text())
    return (statistics.median(vals[2:]) if len(vals) > 3 else float("nan")), len(vals), (rew[-1] if rew else "?")


def compare(a, b):
    import jax
    import numpy as np
    fa, fb = CKPT / a, CKPT / b
    out = []
    for f in sorted(fa.glob("params_*.pkl"), key=lambda p: p.stat().st_mtime):
        g = fb / f.name
        if not g.exists():
            continue
        la = jax.tree_util.tree_leaves(pickle.load(open(f, "rb")))
        lb = jax.tree_util.tree_leaves(pickle.load(open(g, "rb")))
        same = all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(la, lb))
        diff = max(float(np.max(np.abs(np.asarray(x, np.float64) - np.asarray(y, np.float64)))) for x, y in zip(la, lb))
        out.append((f.name, same, diff))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="*")
    ap.add_argument("--compare", nargs="*", default=[])
    args = ap.parse_args()
    for job in args.jobs:
        by_phase = defaultdict(list)
        for log in sorted(glob.glob(str(ROOT / f"logs/exp58/{job}_*_*.log"))):
            m = re.match(rf".*/{job}_(.+)_(\d+)\.log$", log)
            if m:
                by_phase[m.group(1)].append((int(m.group(2)), *sps_of(log)))
        for ph, rows in by_phase.items():
            per = [r[1] for r in sorted(rows)]
            print(f"{job} {ph:10s} K={len(rows)} per-process sps " + " ".join(f"{v:,.0f}" for v in per)
                  + f" | total {sum(per):,.0f} | evals {[r[2] for r in rows]} | last eval reward {[r[3] for r in rows]}")
    for a, b in zip(args.compare[::2], args.compare[1::2]):
        res = compare(a, b)
        n_same = sum(s for _, s, _ in res)
        print(f"compare {a} vs {b}: {n_same}/{len(res)} files bitwise identical; "
              f"max |diff| over files {max((d for *_, d in res), default=float('nan')):.3g}")
        for name, s, d in res[-3:]:
            print(f"   {name}: identical={s} max|diff|={d:.3g}")


if __name__ == "__main__":
    main()
