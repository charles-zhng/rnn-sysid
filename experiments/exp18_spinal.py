"""Exp 18: does the feedback-regime test survive a spinal stretch reflex in the animal?
Re-runs the exp5 signature simulation (force condition only, nominal and altered body) for one network with a spinal
stretch reflex added below the controller (arm.make_rollout reflex_gain; recorded EMG = controller command + reflex).
Settings: reflex gains G0/2, G0, 2*G0, written to results/exp18_spinal/<setting>/sig/.
G0 was calibrated so that the reflex part of the hold EMG has the same RMS as the controller's own response to the
force noise (exp_18 living doc).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.argv, _argv = [sys.argv[0]], sys.argv
import exp5_discrimination as e5  # noqa: E402

G0 = 8.0     # calibration pilot, exp_18 living doc
SETTINGS = {"reflex_half": 0.5, "reflex": 1.0, "reflex_double": 2.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--regime", required=True)
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args(_argv[1:])
    e5.CONDS = {"force": e5.CONDS["force"]}
    for name, mult in SETTINGS.items():
        out = ROOT / "results" / "exp18_spinal" / name
        if (out / "sig" / f"{e5.tag_of(a.size, a.regime, a.seed)}.npz").exists():
            continue
        e5.REFLEX, e5.OUT = mult * G0, out
        print(f"[{name}] reflex gain {e5.REFLEX}", flush=True)
        e5.run_sim(a, lambda m: print(f"[{name}] {m}", flush=True))


if __name__ == "__main__":
    main()
