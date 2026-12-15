"""Exp 29: proprioceptive-channel perturbation (tendon-vibration stand-in) + cursor jitter. Reads
results/exp5_realistic/perturbation_gru*_d1_units*.json conditions tagged vib+cursor*, compares with Exp 27 (cursor + force).
Writes results/exp29_vib.json."""
from __future__ import annotations
import glob, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "exp5_realistic"
meth = lambda c: {m: v for m, v in c["methods"].items() if not m.startswith("_") and "@" not in m and m != "ARX_OLS_1step"}
out = {"per network": []}
seen = set()
# Exp 27 cursor + force results are in exp27_units/ (Exp 29 reuses the output names)
for f in sorted(glob.glob(str(R / "perturbation_gru*_d1_units*.json")) + glob.glob(str(R / "exp27_units" / "perturbation_gru*_d1_units*.json"))):
    d = json.loads(Path(f).read_text())
    for c in d["conditions"]:
        if not c["tag"].startswith(("vib+cursor", "cursor+force")):
            continue
        if (d["size"], d["seed"], c["tag"]) in seen:
            continue
        seen.add((d["size"], d["seed"], c["tag"]))
        ms = meth(c)
        b = min(ms, key=lambda m: ms[m]["irf_err"]); sel = min(ms, key=lambda m: ms[m]["probe_score"])
        out["per network"].append({"size": d["size"], "seed": d["seed"], "pert": c["tag"].rsplit("_", 1)[0], "units": c["n_rec"],
                                   "best": ms[b]["irf_err"], "best method": b, "best proprioceptive": min(v["irf_err_proprio"] for v in ms.values()),
                                   "best visual": min(v["irf_err_visual"] for v in ms.values()), "data-only choice": ms[sel]["irf_err"],
                                   "data-only proprioceptive": ms[sel]["irf_err_proprio"], "hand_disp_mm": c.get("hand_disp_mm")})
rows = out["per network"]
for pert in sorted({r["pert"] for r in rows}):
    for size in (64, 256):
        for u in sorted({r["units"] for r in rows if r["size"] == size}):
            g = [r for r in rows if r["pert"] == pert and r["size"] == size and r["units"] == u]
            if g:
                k = f"{pert}|gru{size}|{u}"
                out[k] = {x: float(np.median([r[x] for r in g])) for x in ("best", "best proprioceptive", "best visual", "data-only choice", "data-only proprioceptive", "hand_disp_mm")}
                print(k, {x: round(v, 2) for x, v in out[k].items()})
(ROOT / "results" / "exp29_vib.json").write_text(json.dumps(out, indent=1, default=float))
