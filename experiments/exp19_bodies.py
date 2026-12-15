"""Exp 19: feedback-regime test when the animal's body differs from the model's in several ways.
Re-runs the exp5 signature simulation for one network with the animal on a changed body, each body written to
results/motornet/exp19_bodies/<body>/sig/ under the body name "altered". The library stays on the nominal body (exp5 sig).
--bodies limits the run to some of the bodies (exp_36 uses inertia0.75 inertia2).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.argv, _argv = [sys.argv[0]], sys.argv
import exp5_discrimination as e5  # noqa: E402

BODIES = {"inertia0.75": {"inertia_scale": 0.75}, "inertia2": {"inertia_scale": 2.0},
          "damp0.1": {"damping": 0.1}, "damp0.3": {"damping": 0.3}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--regime", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--bodies", nargs="+", choices=list(BODIES), default=list(BODIES))
    a = ap.parse_args(_argv[1:])
    e5.CONDS = {c: e5.CONDS[c] for c in ("natural", "force")}
    for name in a.bodies:
        kw = BODIES[name]
        out = ROOT / "results" / "motornet" / "exp19_bodies" / name
        if (out / "sig" / f"{e5.tag_of(a.size, a.regime, a.seed)}.npz").exists():
            continue
        e5.BODIES = {"altered": kw}
        e5.OUT = out
        print(f"[{name}] body={kw}", flush=True)
        e5.run_sim(a, lambda m: print(f"[{name}] {m}", flush=True))


if __name__ == "__main__":
    main()
