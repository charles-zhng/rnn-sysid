"""What whole-trial DSA detects in the cue-timing classes: eigenvalues of the fitted DMD operators
(condition-averaged neural trajectories, delay-embedded) for fixed- vs random-timing networks."""
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
SIG = ROOT / "results" / "exp5_discrimination" / "sig"
out = {}
for cls in ("base", "base-fixed"):
    rows = []
    for s in range(8):
        f = SIG / f"gru64_{cls}_s{s}.npz"
        if not f.exists():
            continue
        A = np.load(f)["nominal|natural|0|DSA/all"]
        ev = np.linalg.eigvals(A)
        mag = np.abs(ev)
        freq = np.abs(np.angle(ev)) / (2 * np.pi * 0.01)
        tau = -0.01 / np.log(np.clip(mag, 1e-9, 1 - 1e-9))
        osc = mag[freq > 0.5]
        rows.append({"seed": s, "max_mag": float(mag.max()), "n_slow_tau_gt_0.5s": int((tau > 0.5).sum()),
                     "mean_mag": float(mag.mean()), "n_oscillatory_gt_0.5Hz": int((freq > 0.5).sum()),
                     "max_osc_mag": float(osc.max()) if len(osc) else 0.0, "median_freq_hz": float(np.median(freq))})
    out[cls] = rows
    keys = rows[0].keys() - {"seed"}
    print(cls, {k: [round(r[k], 3) for r in rows] for k in sorted(keys)})
(ROOT / "results" / "dsa_timing_eigs.json").write_text(json.dumps(out, indent=1))
