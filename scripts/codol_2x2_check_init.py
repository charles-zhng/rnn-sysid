"""Starting weights of the new two-by-two cells against the existing cells: max |difference| of every policy leaf of
params_init.pkl, run by run, against `codol` (RL) and `codol-sl` (supervised) of the same seed.

    python scripts/codol_2x2_check_init.py RUN_DIR [RUN_DIR ...]
"""
import pickle
import re
import sys
from pathlib import Path

import jax
import numpy as np

CK = Path(__file__).resolve().parents[1] / "checkpoints/motornet/2link_muscle_mn/codol_reach"


def leaves(path):
    norm, pol, _ = pickle.load(open(path, "rb"))
    return [np.asarray(x) for x in jax.tree_util.tree_leaves(pol)]


bad = 0
for d in map(Path, sys.argv[1:]):
    seed = int(re.search(r"__s(\d+)", d.name).group(1))
    mine = leaves(d / "params_init.pkl")
    out = [d.name]
    for ref in ("codol", "codol-sl"):
        other = leaves(CK / f"2link_muscle_mn__gru64__{ref}__s{seed}" / "params_init.pkl")
        diff = max(float(np.max(np.abs(a - b))) for a, b in zip(mine, other)) if len(mine) == len(other) else np.inf
        bad += diff != 0
        out.append(f"{ref}: n_leaves {len(other)} max|diff| {diff:g}")
    print(" | ".join(out), flush=True)
print(f"INIT CHECK: {bad} mismatches")
