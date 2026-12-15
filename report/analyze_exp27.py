"""Exp 27: controller recovery in the hold vs number of recorded units (cursor jitter 2 mm + hand-force noise 3 N,
recording noise = unit SD, upstream input on). Reads results/exp5_realistic/perturbation_*_units*.json and the Exp 15
all-units noise-free condition (cursor+force0_ideal) as a ceiling. Writes results/exp27_units.json.
irf_err: relative error of the 300 ms sensory-to-recorded-unit response (1 = predicting zero)."""
from __future__ import annotations
import glob, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "exp5_realistic"
meth = lambda c: {m: v for m, v in c["methods"].items() if not m.startswith("_") and "@" not in m and m != "ARX_OLS_1step"}
out = {"per network": []}
# raw files backed up to exp27_units/ because Exp 29 reuses the same output names
for f in sorted(glob.glob(str(R / "exp27_units" / "perturbation_gru*_d1_units*.json"))):
    d = json.loads(Path(f).read_text())
    ideal = json.loads((R / f"perturbation_gru{d['size']}_s{d['seed']}_d1.json").read_text())
    ci = next(c for c in ideal["conditions"] if c["tag"] == "cursor+force0_ideal")
    row = {"size": d["size"], "seed": d["seed"], "units": {}, "ideal_all_units_no_noise": {m: v["irf_err"] for m, v in meth(ci).items()}}
    for c in d["conditions"]:
        ms = meth(c)
        row["units"][c["n_rec"]] = {**{m: v["irf_err"] for m, v in ms.items()},
                                    "best (needs truth)": min(v["irf_err"] for v in ms.values()),
                                    "data-only choice": ms[min(ms, key=lambda m: ms[m]["probe_score"])]["irf_err"],
                                    "best proprioceptive": min(v.get("irf_err_proprio", np.nan) for v in ms.values()),
                                    "best visual": min(v.get("irf_err_visual", np.nan) for v in ms.values())}
    out["per network"].append(row)
    print(d["size"], d["seed"], {u: (round(v["InputDSA"], 2), round(v["best (needs truth)"], 2), round(v["data-only choice"], 2)) for u, v in row["units"].items()},
          "ideal best", round(min(row["ideal_all_units_no_noise"].values()), 2), flush=True)
(ROOT / "results" / "exp27_units.json").write_text(json.dumps(out, indent=1, default=float))
