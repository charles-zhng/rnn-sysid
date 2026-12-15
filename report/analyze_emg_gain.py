"""Review 16: real EMG has arbitrary per-muscle gain. Does the IV sensory-to-EMG kernel still identify the feedback
regime when each muscle of the animal is scaled by an unknown gain? Libraries exp14 + exp16 (64 GRU-64 networks), rule
as in review12 (nearest network, own excluded, within each 32-network library).
Variants: exact gains; random log-normal gains (SD of log gain 0.5, i.e. about x1.6) on the animal's muscles, with the
plain distance; the same gains with each muscle's kernel normalized to unit norm in animal and library (gain-invariant).
Writes results/emg_gain_check.json.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.argv = [sys.argv[0], "8"]
import exp5_discrimination as e5  # noqa: E402
from analyze_review12 import LIBS  # noqa: E402

def muscle_axis(K):
    return 1   # kernel G is [lags, muscles, sensory channels] (realistic.obf_fit)

def main():
    rng = np.random.default_rng(0)
    out = {}
    name = "ctrl_emg_iv/post"
    for body in ("nominal", "altered"):
        res = {"exact": [], "gain": [], "gain_normalized": []}
        for rep in range(5):
            for lib, nets in LIBS.items():
                sigs = {c: dict(np.load(e5.OUT / "sig" / f"{e5.tag_of(*c)}.npz")) for c in nets}
                fb = lambda c: c[1].split("-")[0]
                for a in nets:
                    A = sigs[a][f"{body}|force|0|{name}"]
                    ax = muscle_axis(A)
                    shape = [1] * A.ndim; shape[ax] = 6
                    g = np.exp(0.5 * rng.standard_normal(6)).reshape(shape)
                    norm = lambda K: K / np.sqrt(np.sum(K ** 2, axis=tuple(i for i in range(K.ndim) if i != ax), keepdims=True))
                    lib_k = {b: sigs[b][f"nominal|force|1|{name}"] for b in nets if b != a}
                    for v, Aa, f in (("exact", A, lambda K: K), ("gain", A * g, lambda K: K), ("gain_normalized", A * g, norm)):
                        if v == "exact" and rep > 0:
                            continue
                        best = min(lib_k, key=lambda b: e5.d_euclid(f(Aa), f(lib_k[b])))
                        res[v].append(int(fb(best) == fb(a)))
        for v, h in res.items():
            out[f"{body}|{v}"] = {"hits_per_64": float(np.mean(h) * 64), "n_draws": len(h)}
            print(body, v, out[f"{body}|{v}"], flush=True)
    print("kernel shape", A.shape, "muscle axis", ax)
    (ROOT / "results" / "emg_gain_check.json").write_text(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
