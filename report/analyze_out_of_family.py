"""Out-of-family test (blind review 10): the animal comes from a model family that is absent from the library.
Rule as in the protocol's feedback axis (exp 14): label = feedback regime (base / lowfb / highfb) of the nearest
library network by the post-reach-hold sensory->EMG kernel (IV, force noise); chance 1/3.
  size:  animal GRU-256, library GRU-64 (and the reverse)
  delay: animal has a 50 ms sensory delay (GRU-64 and GRU-256), library has none
Comparators use the same nearest-network rule. Writes results/out_of_family.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import exp5_discrimination as e5  # noqa: E402
import exp14_factorial as f14  # noqa: E402
from analyze_helpers import wilson  # noqa: E402

REG = ("lowfb", "base", "highfb")
S64, S256 = (0, 1, 2), (20, 21, 22)
NET = lambda size, seeds, suf="": [(size, f"{r}{suf}", s) for r in REG for s in seeds]
TESTS = {"GRU-256 animal, GRU-64 library": (NET(256, S256), NET(64, S64)),
         "GRU-64 animal, GRU-256 library": (NET(64, S64), NET(256, S256)),
         "delayed animal, undelayed library": (NET(64, S64, "-d5") + NET(256, S256, "-d5"), NET(64, S64) + NET(256, S256))}
MEASURES = {"sensory-to-EMG kernel (protocol)": ("force", "ctrl_emg_iv/post"), "behavior": ("natural", "behavior/all"),
            "behavioral response to force noise": ("force", "pert_behavior/all"), "DSA": ("natural", "DSA/all"),
            "neural geometry": ("natural", "geometry/all")}


def main():
    nets = {c for a, l in TESTS.values() for c in a + l}
    sigs = {c: dict(np.load(e5.OUT / "sig" / f"{e5.tag_of(*c)}.npz")) for c in nets}
    reg = lambda c: c[1].split("-")[0]
    out = {}
    for test, (animals, lib) in TESTS.items():
        for body in ("nominal", "altered"):
            for mname, (cond, name) in MEASURES.items():
                hits, off2 = [], 0
                for a in animals:
                    d = [f14.dist(sigs, a, b, body, cond, name) for b in lib]
                    guess = reg(lib[int(np.argmin(d))])
                    hits.append(guess == reg(a))
                    off2 += abs(REG.index(guess) - REG.index(reg(a))) == 2
                k = int(np.sum(hits))
                out[f"{test}|{body}|{mname}"] = {"acc": k / len(hits), "k": k, "n": len(hits), "ci": wilson(k, len(hits)), "off_by_two": off2}
    # control: library that also contains the other delayed networks (the animal's own network excluded)
    an, lib = TESTS["delayed animal, undelayed library"]
    for body in ("nominal", "altered"):
        hits = []
        for a in an:
            L = [b for b in an + lib if b != a]
            d = [f14.dist(sigs, a, b, body, "force", "ctrl_emg_iv/post") for b in L]
            hits.append(reg(L[int(np.argmin(d))]) == reg(a))
        k = int(np.sum(hits))
        out[f"library spanning delay|{body}|sensory-to-EMG kernel (protocol)"] = {"acc": k / len(hits), "k": k, "n": len(hits), "ci": wilson(k, len(hits))}
    (ROOT / "results" / "out_of_family.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k.ljust(95), f"{v['k']}/{v['n']}", f"off2 {v.get('off_by_two')}")


if __name__ == "__main__":
    main()
