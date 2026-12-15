"""Exp 17: sensitivity of the feedback-regime test to perturbation amplitude and to private neural noise.
Re-runs the exp5 signature simulation for one network under several settings, each written to its own folder
results/exp17_amplitude/<setting>/sig/. Settings:
  force0.3, force1, force9   hand-force noise RMS (N) in the force condition (default 3 N, already in exp5)
  eps4x                      private neural noise x4 (0.02), natural and force (3 N) conditions
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.argv, _argv = [sys.argv[0]], sys.argv
import exp5_discrimination as e5  # noqa: E402

SETTINGS = {"force0.3": dict(FORCE=0.3, CONDS=("force",)), "force1": dict(FORCE=1.0, CONDS=("force",)),
            "force9": dict(FORCE=9.0, CONDS=("force",)), "eps4x": dict(EPS=0.02, CONDS=("natural", "force"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--regime", required=True)
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args(_argv[1:])
    all_conds = dict(e5.CONDS)
    for name, kw in SETTINGS.items():
        out = ROOT / "results" / "exp17_amplitude" / name
        if (out / "sig" / f"{e5.tag_of(a.size, a.regime, a.seed)}.npz").exists():
            continue
        e5.FORCE, e5.EPS = kw.get("FORCE", 3.0), kw.get("EPS", 0.005)
        e5.CONDS = {c: all_conds[c] for c in kw["CONDS"]}
        e5.OUT = out
        print(f"[{name}] FORCE={e5.FORCE} EPS={e5.EPS} conds={list(e5.CONDS)}", flush=True)
        e5.run_sim(a, lambda m: print(f"[{name}] {m}", flush=True))


if __name__ == "__main__":
    main()
