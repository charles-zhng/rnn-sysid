"""Summaries of Exp 5 (model discrimination) for the report: per signature x condition x body,
1-NN identification accuracy (class / size / regime) with Wilson 95 % intervals, and the
same-class AUC (probability that a same-class library network is closer to the animal than a
different-class one; own network excluded; chance 0.5), with a bootstrap over animals.

Run: python report/analyze_exp5.py  ->  results/exp5_discrimination/summary.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parents[1] / "results" / "exp5_discrimination"


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(c - h), float(c + h)]


def parse(tag):
    s, r, sd = tag.split("_")
    return int(s[3:]), r.split("-d")[0], int(sd[1:])


def evaluate(D, ctrls, rng):
    n = len(ctrls)
    cls = [(c[0], c[1]) for c in ctrls]
    acc = {"class": [], "size": [], "regime": []}
    auc_per = []
    for i in range(n):
        d = D[i].copy()
        d[i] = np.nan
        if np.all(np.isnan(d)):
            continue
        j = int(np.nanargmin(d))
        acc["class"].append(cls[j] == cls[i])
        acc["size"].append(ctrls[j][0] == ctrls[i][0])
        acc["regime"].append(ctrls[j][1] == ctrls[i][1])
        same = [d[k] for k in range(n) if k != i and cls[k] == cls[i] and np.isfinite(d[k])]
        diff = [d[k] for k in range(n) if cls[k] != cls[i] and np.isfinite(d[k])]
        if same and diff:
            s, t = np.array(same)[:, None], np.array(diff)[None, :]
            auc_per.append(float(np.mean((s < t) + 0.5 * (s == t))))
    out = {}
    for k, v in acc.items():
        out[k] = float(np.mean(v)); out[k + "_ci"] = wilson(int(np.sum(v)), len(v))
    a = np.array(auc_per)
    boots = [np.mean(rng.choice(a, len(a))) for _ in range(2000)]
    out["auc"] = float(a.mean()); out["auc_ci"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    out["n"] = len(a)
    out["_per_auc"] = auc_per
    out["_per_class"] = [float(x) for x in acc["class"]]
    return out


def paired(a, b, rng, key):
    """Per-animal paired difference (a - b) with a bootstrap 95 % interval over animals."""
    x = np.asarray(a[key]) - np.asarray(b[key])
    boots = [np.mean(rng.choice(x, len(x))) for _ in range(4000)]
    return {"diff": float(x.mean()), "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "p_le0": float(np.mean(np.asarray(boots) <= 0))}


PAIRS = [  # (label, (body, cond, measure A), (body, cond, measure B))
    ("IV vs least squares, EMG kernel, force, same body", ("nominal", "force", "ctrl_emg_iv/all"), ("nominal", "force", "ctrl_emg_ols/all")),
    ("IV vs least squares, EMG kernel, force, altered body", ("altered", "force", "ctrl_emg_iv/all"), ("altered", "force", "ctrl_emg_ols/all")),
    ("IV EMG kernel vs loop behavior response, force, same body", ("nominal", "force", "ctrl_emg_iv/all"), ("nominal", "force", "pert_behavior/all")),
    ("IV EMG kernel vs loop behavior response, force, altered body", ("altered", "force", "ctrl_emg_iv/all"), ("altered", "force", "pert_behavior/all")),
    ("IV EMG kernel (force) vs behavior (natural), altered body", ("altered", "force", "ctrl_emg_iv/all"), ("altered", "natural", "behavior/all")),
    ("IV EMG kernel (force) vs DSA (natural), altered body", ("altered", "force", "ctrl_emg_iv/all"), ("altered", "natural", "DSA/all")),
    ("least squares EMG on sensory, natural: same vs altered body", ("nominal", "natural", "ctrl_emg_ols/all"), ("altered", "natural", "ctrl_emg_ols/all")),
    ("IV EMG kernel, force: same vs altered body", ("nominal", "force", "ctrl_emg_iv/all"), ("altered", "force", "ctrl_emg_iv/all")),
    ("IV neural kernel (force, per phase) vs neural geometry (natural), same body", ("nominal", "force", "ctrl_neural_iv/phases"), ("nominal", "natural", "geometry/all")),
    ("both IV kernels vs EMG kernel alone, force, same body", ("nominal", "force", "ctrl_both_iv/all"), ("nominal", "force", "ctrl_emg_iv/all")),
]


def main(suffix=""):
    d = json.loads((RES / f"compare{suffix}.json").read_text())
    ctrls = [parse(t) for t in d["controllers"]]
    Ds = {k: np.array(v, float) for k, v in d["D"].items()}
    # combined controller-level signature: sensory->EMG and sensory->neural kernels (IV), each
    # distance matrix divided by its median, averaged
    for key in list(Ds):
        body, cond, name = key.split("|")
        if name.startswith("ctrl_emg_iv/"):
            ph = name.split("/")[1]
            other = Ds.get(f"{body}|{cond}|ctrl_neural_iv/{ph}")
            if other is not None:
                A = Ds[key]
                Ds[f"{body}|{cond}|ctrl_both_iv/{ph}"] = 0.5 * (A / np.nanmedian(A) + other / np.nanmedian(other))
    rng = np.random.default_rng(0)
    out = {k: evaluate(D, ctrls, rng) for k, D in Ds.items()}
    pairs = {}
    for label, A, B in PAIRS:
        a, b = out["|".join(A)], out["|".join(B)]
        pairs[label] = {"auc": paired(a, b, rng, "_per_auc"), "class": paired(a, b, rng, "_per_class")}
        print(f"{label:70s} dAUC {pairs[label]['auc']['diff']:+.3f} {np.round(pairs[label]['auc']['ci'], 3)}  "
              f"dClass {pairs[label]['class']['diff']:+.2f} {np.round(pairs[label]['class']['ci'], 2)}")
    for v in out.values():
        v.pop("_per_auc"); v.pop("_per_class")
    meta = {}
    for f in sorted(RES.glob("sig/*_meta.json")):
        if f.stem.replace("_meta", "") in d["controllers"]:
            meta[f.stem.replace("_meta", "")] = json.loads(f.read_text())
    (RES / f"summary{suffix}.json").write_text(json.dumps({"controllers": d["controllers"], "scores": out, "pairs": pairs, "meta": meta}, indent=1))
    conds = ["natural", "cursor", "force", "stim", "all"]
    fams = sorted({k.split("|")[2] for k in out if k.split("|")[2].split("/")[1] in ("all", "phases")})
    print(f"{'signature':24s} " + " ".join(f"{c:>17s}" for c in conds) + "   AUC nominal (altered)  /  class acc")
    for fam in fams:
        cells = []
        for c in conds:
            a, b = out.get(f"nominal|{c}|{fam}"), out.get(f"altered|{c}|{fam}")
            cells.append(f"{a['auc']:.2f}({b['auc']:.2f}) {a['class']:.2f}" if a and b else " " * 17)
        print(f"{fam:24s} " + " ".join(cells))


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "")
