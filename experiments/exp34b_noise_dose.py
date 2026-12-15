"""Exp 34b: why did adding measurement noise raise the neural least-squares kernel from 11 to 25 of 32 (Exp 33 vs 34)?
Same simulation as exp34 (identical trials: exp5's PRNG keys depend only on body/condition/recording), force-noise
condition only, with one measurement-noise setting per run: --angle (joint-angle tracking SD, rad; velocity noise by
differencing; hand-target channels get --hand), --emg (x each muscle's SD), and --meas-offset to redraw the noise.
Writes results/exp34b/<tag>/sig/."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.argv, _argv = [sys.argv[0]], sys.argv
import exp5_discrimination as e5  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--regime", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--angle", type=float, default=0.0)
    ap.add_argument("--hand", type=float, default=0.0)
    ap.add_argument("--emg", type=float, default=0.0)
    ap.add_argument("--meas-offset", type=int, default=0)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args(_argv[1:])
    e5.CONDS = {"force": e5.CONDS["force"]}
    e5.MEAS_EMG, e5.MEAS_ANGLE, e5.MEAS_HAND = a.emg, a.angle, a.hand
    e5.OUT = ROOT / "results" / "exp34b" / a.tag
    if (e5.OUT / "sig" / f"{e5.tag_of(a.size, a.regime, a.seed)}.npz").exists():
        return
    if a.meas_offset:
        orig = e5.measure
        e5.measure = lambda s, u, seed: orig(s, u, seed + 1_000_000 * a.meas_offset)
    e5.run_sim(a, lambda m: print(m, flush=True))


if __name__ == "__main__":
    main()
