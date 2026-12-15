"""Exp 20: can natural motor noise replace controlled perturbations (freely moving settings)?
Re-runs the exp5 signature simulation for one network, natural condition only (no cursor, force or stimulation),
with motor noise added to the muscle commands; the recorded EMG includes the noise. Each setting is written to
results/exp20_motor/<setting>/sig/. Calibration (GRU-64 base s0, hold hand deviation; 3 N force noise gives 1.9 mm,
none 1.3 mm): add0.01 1.5 mm, add0.03 2.0 mm, add0.1 4.2 mm, mult0.3 1.8 mm, mult1 4.7 mm.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.argv, _argv = [sys.argv[0]], sys.argv
import exp5_discrimination as e5  # noqa: E402

SETTINGS = {"add0.01": (0.01, 0.0), "add0.03": (0.03, 0.0), "add0.1": (0.1, 0.0), "mult0.3": (0.0, 0.3), "mult1": (0.0, 1.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--regime", required=True)
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args(_argv[1:])
    e5.CONDS = {"natural": e5.CONDS["natural"]}
    for name, (add, mult) in SETTINGS.items():
        out = ROOT / "results" / "exp20_motor" / name
        if (out / "sig" / f"{e5.tag_of(a.size, a.regime, a.seed)}.npz").exists():
            continue
        e5.MOTOR_ADD, e5.MOTOR_MULT, e5.OUT = add, mult, out
        print(f"[{name}] motor_add={add} motor_mult={mult}", flush=True)
        e5.run_sim(a, lambda m: print(f"[{name}] {m}", flush=True))


if __name__ == "__main__":
    main()
