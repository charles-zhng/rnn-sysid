"""Before/after tables for the 2026-11-25 switch of the task 1 RL varied-body set (plain python3; earlier set = *_first_rl_set.json).
Arms: same / x0.75 / x1.5 / x2; each cell old pct [95 % CI] -> new pct [95 % CI]. Also asserts new == *_u300.json where present."""
import json, os, sys
R = "results/motornet/exp36/"
ARMS = ["same", "inertia x0.75", "inertia x1.5", "inertia x2"]
names = sys.argv[1:] or ["a", "c_sl_rl", "c_rl_sl", "d_all", "d_varbody"]
for n in names:
    old = json.load(open(R + n + "_first_rl_set.json"))
    new = json.load(open(R + n + ".json"))
    chk = R + n + "_u300.json"
    ref = json.load(open(chk)) if os.path.exists(chk) else None
    print("=== %s (old %s -> new %s); test n per arm %s; cands %d; missing %s" % (
        n, n + "_first_rl_set.json", n + ".json", [len(new["test_networks"][a]) for a in ARMS],
        len(new["candidates"]), new["missing"]))
    for m in new["scores"]["same"]:
        cells = []
        for a in ARMS:
            o, w = old["scores"][a][m], new["scores"][a][m]
            cells.append("%3.0f[%2.0f,%3.0f]->%3.0f[%2.0f,%3.0f]" % (o["pct"], o["ci95_pct"][0], o["ci95_pct"][1],
                                                               w["pct"], w["ci95_pct"][0], w["ci95_pct"][1]))
            if ref is not None:
                r = ref["scores"][a][m]
                assert (r["correct"], r["n"], r["nearest"]) == (w["correct"], w["n"], w["nearest"]), (n, a, m)
        print("  %-40s %s" % (m[:40], " | ".join(cells)))
    if ref is not None:
        print("  (identical counts and nearest networks to %s)" % os.path.basename(chk))
