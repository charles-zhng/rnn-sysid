"""Architecture (GRU-64 vs GRU-256) identification within each training regime (feedback gain roughly
matched within a regime), from the Exp 5 distance matrices: only pairs with the same regime are
compared, label = size. Also for the delayed controllers. Writes results/size_test.json."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from analyze_helpers import evaluate_groups

KEYS = ["natural|behavior/all", "natural|geometry/reach", "natural|geometry/all", "natural|DSA/all", "natural|DSA/phases",
        "force|pert_behavior/all", "force|ctrl_emg_iv/all", "force|ctrl_neural_iv/phases", "natural|InputDSA_irf/phases"]
out = {}
for suffix in ("", "-d5"):
    d = json.loads((ROOT / "results" / "exp5_discrimination" / f"compare{suffix}.json").read_text())
    tags = d["controllers"]
    size = [t.split("_")[0] for t in tags]
    regime = [t.split("_")[1].split("-")[0] for t in tags]
    for body in ("nominal", "altered"):
        for k in KEYS:
            cond, name = k.split("|")
            key = f"{body}|{cond}|{name}"
            if key not in d["D"]:
                if name.endswith("/phases"):   # phase composite: average of median-normalized phases
                    fam = name.split("/")[0]
                    Ds = [np.array(d["D"][f"{body}|{cond}|{fam}/{p}"], float) for p in ("pre", "reach", "post")]
                    D = np.mean([x / np.nanmedian(x) for x in Ds], 0)
                else:
                    continue
            else:
                D = np.array(d["D"][key], float)
            D = D.copy()
            for i in range(len(tags)):
                for j in range(len(tags)):
                    if i == j or regime[i] != regime[j]:
                        D[i, j] = np.nan
            r = evaluate_groups(D, size, np.random.default_rng(0))
            out[f"{suffix or 'nodelay'}|{body}|{k}"] = {kk: v for kk, v in r.items() if not kk.startswith("per_")}
            print(f"{suffix or 'nodelay':8s} {body:8s} {k:32s} size AUC {r['auc']:.2f} [{r['auc_ci'][0]:.2f},{r['auc_ci'][1]:.2f}] acc {r['acc']:.2f}")
(ROOT / "results" / "size_test.json").write_text(json.dumps(out, indent=1))
