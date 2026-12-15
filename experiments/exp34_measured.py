"""Exp 34: the clean feedback set (Exp 33) recorded with realistic measurement noise on EMG and kinematics, so that
neural and EMG/kinematic measures are compared under matched conditions (review 42). Same simulation as exp5
(natural and 3 N force-noise recordings, nominal and inertia x1.5 bodies), with exp21's measurement noise:
EMG 0.5 x each muscle's SD, joint angle 0.005 rad (velocity noise from differencing), hand position 1.5 mm.
No motor noise. Writes results/exp34_measured/sig/."""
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
    a = ap.parse_args(_argv[1:])
    e5.CONDS = {k: e5.CONDS[k] for k in ("natural", "force")}
    e5.MEAS_EMG, e5.MEAS_ANGLE, e5.MEAS_HAND = 0.5, 0.005, 0.0015
    e5.OUT = ROOT / "results" / "exp34_measured"
    # exp5 adds MEAS_HAND only to the sensed hand-target channels; the recorded hand path (used by the behavior and
    # kinematic + EMG signatures) gets the same 1.5 mm tracking noise here.
    import numpy as np
    orig, calls = e5.signatures, [0]
    def noisy_signatures(y, s, u, finger, dirs, pert, cond, log):
        calls[0] += 1
        r = np.random.default_rng(1_000_003 * a.seed + 7919 * calls[0] + (a.regime == "highfb"))
        return orig(y, s, u, np.asarray(finger) + e5.MEAS_HAND * r.normal(size=np.shape(finger)), dirs, pert, cond, log)
    e5.signatures = noisy_signatures
    if (e5.OUT / "sig" / f"{e5.tag_of(a.size, a.regime, a.seed)}.npz").exists():
        return
    e5.run_sim(a, lambda m: print(m, flush=True))


if __name__ == "__main__":
    main()
