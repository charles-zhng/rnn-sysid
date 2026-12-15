"""Shared scoring for identification tests from a distance matrix (rows = animals, columns = library;
NaN = excluded pair): 1-nearest-neighbour label accuracy with a Wilson interval, and same-label AUC
with a bootstrap interval over animals."""

from __future__ import annotations

import numpy as np


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(c - h), float(c + h)]


def evaluate_groups(D, labels, rng):
    hits, aucs = [], []
    for i in range(len(labels)):
        d = D[i]
        ok = np.isfinite(d)
        if not ok.any():
            continue
        j = int(np.nanargmin(d))
        hits.append(labels[j] == labels[i])
        same = np.array([d[k] for k in range(len(labels)) if ok[k] and labels[k] == labels[i]])
        diff = np.array([d[k] for k in range(len(labels)) if ok[k] and labels[k] != labels[i]])
        if len(same) and len(diff):
            aucs.append(float(np.mean((same[:, None] < diff[None, :]) + 0.5 * (same[:, None] == diff[None, :]))))
    a = np.array(aucs)
    boots = [np.mean(rng.choice(a, len(a))) for _ in range(2000)]
    return {"acc": float(np.mean(hits)), "acc_ci": wilson(int(np.sum(hits)), len(hits)), "auc": float(a.mean()),
            "auc_ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))], "n": len(hits),
            "per_auc": aucs, "per_hit": [float(h) for h in hits]}
