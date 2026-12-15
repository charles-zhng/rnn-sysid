"""Summarise supervised training curves (metrics.csv) of run dirs matching a glob: last update, current test reward
(mean of the last 5 evals), best, number of spike evals (test_success < 0.9) and the max per-chunk batch grad norm.
    python3 scripts/exp55_curve_summary.py 'GLOB' [...]   (system python, csv only)"""
import csv, glob, sys
from pathlib import Path
CK = Path(__file__).resolve().parents[1] / "checkpoints/motornet/2link_muscle_mn/codol_reach"
for pat in sys.argv[1:]:
    for d in sorted(glob.glob(str(CK / pat))):
        try:
            rows = list(csv.DictReader(open(Path(d) / "metrics.csv")))
        except FileNotFoundError:
            continue
        if not rows:
            continue
        tr = [float(r["test_reward"]) for r in rows]
        spikes = sum(float(r["test_success"]) < 0.9 for r in rows[20:])
        tc = max(float(r["trials_clipped"]) for r in rows[20:]) if len(rows) > 20 else float("nan")
        n = len(rows)
        q = [tr[int(f * n) - 1] for f in (0.25, 0.5, 0.8)] if n >= 8 else []
        print(f"{Path(d).name[24:]:42s} upd {rows[-1]['update']:>6s} last5 {sum(tr[-5:]) / len(tr[-5:]):7.3f} "
              f"best {max(tr):7.3f} @25/50/80% {[round(x, 2) for x in q]} spikes {spikes:3d} max_tclip {tc:.2f} "
              f"s/upd {float(rows[-1]['time']) / int(rows[-1]['update']):.3f}")
