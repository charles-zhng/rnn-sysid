"""End-to-end test of the two-axis comparison on both model libraries: Exp 5 (classes differ in size and
feedback use) and Exp 8 (classes differ only in internal dynamics that never reach the muscles).
Each combined distance is the mean of median-normalized distance matrices. Force-noise recordings,
nominal body. Writes results/combined_test.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from analyze_helpers import evaluate_groups  # noqa: E402

COMBOS = {
    "EMG kernel (IV) + neural geometry, reach": ["ctrl_emg_iv/all", "geometry/reach"],
    "behavioral perturbation response + neural geometry, reach": ["pert_behavior/all", "geometry/reach"],
    "EMG kernel (IV) alone": ["ctrl_emg_iv/all"],
    "behavioral perturbation response alone": ["pert_behavior/all"],
    "neural geometry, reach, alone": ["geometry/reach"],
    "DSA alone": ["DSA/all"],
}


def combine(Ds):
    return np.mean([D / np.nanmedian(D) for D in Ds], 0)


def main():
    rng = np.random.default_rng(0)
    e5 = json.loads((ROOT / "results" / "exp5_discrimination" / "compare.json").read_text())
    e8 = json.loads((ROOT / "results" / "exp8_outputnull" / "summary.json").read_text())
    lab5 = [t.rsplit("_", 1)[0] for t in e5["controllers"]]          # class = size_regime
    lab8 = [cls for _, cls in e8["animals"]]
    out = {}
    for name, keys in COMBOS.items():
        D5 = combine([np.array(e5["D"][f"nominal|force|{k}"], float) for k in keys])
        np.fill_diagonal(D5, np.nan)
        D8 = combine([np.array(e8["D"][f"force|{k}"], float) for k in keys])
        r5, r8 = evaluate_groups(D5, lab5, rng), evaluate_groups(D8, lab8, rng)
        out[name] = {"feedback_classes": {k: v for k, v in r5.items() if not k.startswith("per_")},
                     "internal_classes": {k: v for k, v in r8.items() if not k.startswith("per_")}}
        print(f"{name:60s} feedback AUC {r5['auc']:.2f} acc {r5['acc']:.2f} | internal AUC {r8['auc']:.2f} acc {r8['acc']:.2f}")
    (ROOT / "results" / "combined_test.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
