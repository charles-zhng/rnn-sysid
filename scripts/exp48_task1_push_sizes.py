"""Experiment 48, figure 2 panel C helper (read only, CPU): why does the push response of task 1 networks stop telling
RL from supervised networks on heavy arms? For every network of the exp_36 analyses d_varbody and d_base, on each test
arm, the size of its push-response signature (the measure "kinematic + EMG perturbation response",
`pert_behavior/post` in the exp5 / exp19 signature files, compared by exp5.d_euclid): the hand part (2 hand channels,
cm) and the EMG part (6 muscles), as root-sum-square over the FIR lags and force inputs, plus the distances to the
nearest RL and nearest supervised candidate (same rule as report/analyze_exp36.py, recomputed from the signatures;
the nearest network is checked against the saved JSON).

Writes results/motornet/exp48/task1_push_sizes.json.
    python scripts/exp48_task1_push_sizes.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "report"))
import analyze_exp36 as a36  # noqa: E402

M = "kinematic + EMG perturbation response"
OUT = ROOT / "results/motornet/exp48/task1_push_sizes.json"


def main():
    cond, name, _ = a36.MEAS[M]
    K = a36.e5.K_FIR
    res = {"measure": M, "signature": name, "K_FIR": K, "analyses": {}}
    for preset in ("d_varbody", "d_base"):
        saved = json.loads((a36.OUT / f"{preset}.json").read_text())
        t, c, lab, _ = a36.PRESETS[preset]
        nets = [n for s in t for n in a36.parse_spec(s, list(range(16)))]
        data = {(n, b): a36.load(n, b) for n in nets for b in a36.BODIES}
        cand = [n for n in nets if data[(n, "same")] is not None]
        out = {"bodies": {}}
        for body in a36.BODIES:
            bkey = a36.BODIES[body][2]
            rows, D = [], np.full((len(nets), len(cand)), np.nan)
            for i, n in enumerate(nets):
                sa = data[(n, body)][0]
                v = sa[f"{bkey}|{cond}|0|{name}"].reshape(K, 8, -1)
                rows.append(dict(net=n.tag, learner=n.alg, hand=float(np.sqrt((v[:, :2] ** 2).sum())),
                                 emg=float(np.sqrt((v[:, 2:] ** 2).sum())), total=float(np.sqrt((v ** 2).sum())),
                                 hand_by_lag=np.sqrt((v[:, :2] ** 2).sum((1, 2))).tolist(),
                                 emg_by_lag=np.sqrt((v[:, 2:] ** 2).sum((1, 2))).tolist()))
                for j, m in enumerate(cand):
                    if m.seed != n.seed:
                        D[i, j] = a36.distance(sa, data[(m, "same")][0], bkey, cond, name)
            lab_c = np.array([m.alg for m in cand])
            # which part decides: the same distance on the hand part only and on the EMG part only
            part = {}
            for pname, sl_ in (("hand_only", slice(0, 2)), ("emg_only", slice(2, 8))):
                Dp = np.full_like(D, np.nan)
                for i, n in enumerate(nets):
                    a = data[(n, body)][0][f"{bkey}|{cond}|0|{name}"].reshape(K, 8, -1)[:, sl_]
                    for j, m in enumerate(cand):
                        if m.seed != n.seed:
                            b = data[(m, "same")][0][f"nominal|{cond}|1|{name}"].reshape(K, 8, -1)[:, sl_]
                            Dp[i, j] = a36.e5.d_euclid(a, b)
                jj = a36.nearest(Dp, [n.seed for n in nets], [m.seed for m in cand])
                part[pname] = {f"{t_}->{a}": int(sum(1 for i, n in enumerate(nets) if n.alg == t_ and lab_c[jj[i]] == a))
                               for t_ in ("rl", "sl") for a in ("rl", "sl")}
            for i, r in enumerate(rows):
                r["d_nearest_rl"] = float(np.nanmin(np.where(lab_c == "rl", D[i], np.nan)))
                r["d_nearest_sl"] = float(np.nanmin(np.where(lab_c == "sl", D[i], np.nan)))
                r["assigned"] = "rl" if r["d_nearest_rl"] < r["d_nearest_sl"] else "sl"
            # check against the saved analysis
            sv = saved["scores"][body][M]
            mine = [cand[j].tag for j in a36.nearest(D, [n.seed for n in nets], [m.seed for m in cand])]
            assert mine == sv["nearest"], (preset, body)
            conf = {f"{t_}->{a}": sum(1 for r in rows if r["learner"] == t_ and r["assigned"] == a)
                    for t_ in ("rl", "sl") for a in ("rl", "sl")}
            # candidate (training-arm recording 1) sizes, for reference
            cand_sizes = []
            for m in cand:
                v = data[(m, "same")][0][f"nominal|{cond}|1|{name}"].reshape(K, 8, -1)
                cand_sizes.append(dict(net=m.tag, learner=m.alg, hand=float(np.sqrt((v[:, :2] ** 2).sum())),
                                       emg=float(np.sqrt((v[:, 2:] ** 2).sum())), total=float(np.sqrt((v ** 2).sum())),
                                       hand_by_lag=np.sqrt((v[:, :2] ** 2).sum((1, 2))).tolist(),
                                       emg_by_lag=np.sqrt((v[:, 2:] ** 2).sum((1, 2))).tolist()))
            out["bodies"][body] = {"test": rows, "confusion": conf, "confusion_by_part": part, "correct": sv["correct"], "n": sv["n"],
                                   "candidates_training_arm_recording_1": cand_sizes}
            med = lambda g, k: float(np.median([r[k] for r in rows if r["learner"] == g]))
            print(f"{preset} {body:14s} confusion {conf} | median hand size RL {med('rl', 'hand'):.4g} SL "
                  f"{med('sl', 'hand'):.4g} | EMG RL {med('rl', 'emg'):.4g} SL {med('sl', 'emg'):.4g} | by part {part}", flush=True)
            for g in ("rl", "sl"):
                hl = np.median([r["hand_by_lag"] for r in rows if r["learner"] == g], 0)
                el = np.median([r["emg_by_lag"] for r in rows if r["learner"] == g], 0)
                print(f"    {g} hand by lag {np.round(hl, 4).tolist()}\n    {g} emg by lag {np.round(el, 4).tolist()}")
        res["analyses"][preset] = out
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
