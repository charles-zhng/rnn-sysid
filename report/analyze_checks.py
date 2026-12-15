"""Robustness checks for blind review 6: (1) delayed-controller comparison without the force-pulse
(highfb) regime; (2) activity-penalty classes scored with hold-phase (post-reach) measures."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from analyze_helpers import evaluate_groups

out = {}
d = json.loads((ROOT / "results" / "exp5_discrimination" / "compare-d5.json").read_text())
tags = d["controllers"]
keep = [i for i, t in enumerate(tags) if "highfb" not in t]
lab = [tags[i].rsplit("_", 1)[0].split("-d")[0] for i in keep]
rng = np.random.default_rng(0)
for body in ("nominal", "altered"):
    for k in ("force|ctrl_emg_iv/all", "force|pert_behavior/all", "natural|DSA/all", "natural|behavior/all"):
        c, n = k.split("|")
        D = np.array(d["D"][f"{body}|{c}|{n}"], float)[np.ix_(keep, keep)]
        np.fill_diagonal(D, np.nan)
        r = evaluate_groups(D, lab, rng)
        out[f"d5_no_highfb|{body}|{k}"] = {kk: v for kk, v in r.items()}
        print(f"delayed, no highfb, {body:8s} {k:28s} AUC {r['auc']:.2f} acc {r['acc']:.2f}")
# paired IV kernel - loop response, altered body
a = np.array(out["d5_no_highfb|altered|force|ctrl_emg_iv/all"]["per_auc"]); b = np.array(out["d5_no_highfb|altered|force|pert_behavior/all"]["per_auc"])
x = a - b; boots = [np.mean(rng.choice(x, len(x))) for _ in range(4000)]
out["d5_no_highfb_pair"] = {"diff": float(x.mean()), "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}
print("paired kernel - loop, altered, no highfb:", out["d5_no_highfb_pair"])
s = json.loads((ROOT / "results" / "exp11_objective" / "summary.json").read_text())["scores"]
for k in ("nominal|natural|DSA/post", "nominal|natural|geometry/post", "nominal|force|InputDSA_A/post", "nominal|force|InputDSA_irf/post",
          "nominal|force|ctrl_emg_iv/post", "nominal|force|ctrl_neural_iv/post", "nominal|natural|ctrl_neural_ols/post"):
    if k in s:
        out[f"ac_post|{k}"] = s[k]
        print(f"activity penalty, hold measure {k:40s} AUC {s[k]['auc']:.2f} seed {s[k]['seed_auc']:.2f}")
for v in out.values():
    if isinstance(v, dict):
        v.pop("per_auc", None); v.pop("per_hit", None)
(ROOT / "results" / "review6_checks.json").write_text(json.dumps(out, indent=1))
