"""Exp 21: does motor noise still replace controlled perturbations under freely-moving recording conditions?
Like exp20 (natural condition only, motor noise in the commands), adding: measurement noise on EMG (0.5 x each muscle's
SD), pose-tracking noise (joint angle 0.005 rad, i.e. about 1.5 mm at the hand; velocities from differencing, so their
noise is about 0.7 rad/s; hand position 1.5 mm), and slow motor noise shared across muscles (AR(1), 50 ms, half of
the variance common). Each setting is written to results/exp21_freely/<setting>/sig/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.argv, _argv = [sys.argv[0]], sys.argv
import exp5_discrimination as e5  # noqa: E402

MEAS = dict(MEAS_EMG=0.5, MEAS_ANGLE=0.005, MEAS_HAND=0.0015)
SLOW = dict(MOTOR_TAU=0.05, MOTOR_RHO=0.5)
SETTINGS = {"add0.1_meas": dict(MOTOR_ADD=0.1, **MEAS), "mult0.3_meas": dict(MOTOR_MULT=0.3, **MEAS),
            "slow0.1": dict(MOTOR_ADD=0.1, **SLOW), "slow0.1_meas": dict(MOTOR_ADD=0.1, **SLOW, **MEAS),
            "none_meas": dict(**MEAS)}
KEYS = ("MOTOR_ADD", "MOTOR_MULT", "MOTOR_TAU", "MOTOR_RHO", "MEAS_EMG", "MEAS_ANGLE", "MEAS_HAND")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--regime", required=True)
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args(_argv[1:])
    e5.CONDS = {"natural": e5.CONDS["natural"]}
    for name, kw in SETTINGS.items():
        out = ROOT / "results" / "exp21_freely" / name
        if (out / "sig" / f"{e5.tag_of(a.size, a.regime, a.seed)}.npz").exists():
            continue
        for k in KEYS:
            setattr(e5, k, kw.get(k, 0.0))
        e5.OUT = out
        print(f"[{name}] {kw}", flush=True)
        e5.run_sim(a, lambda m: print(f"[{name}] {m}", flush=True))


if __name__ == "__main__":
    main()
