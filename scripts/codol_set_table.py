"""Codol-task 16-seed sets (plain Python 3.6, no numpy; safe on the login node): per cell, mean [min, max] over seeds
0-15 of the measures in <run_dir>/codol_eval.json (scripts/codol_pilot_eval.py), the count of networks that solve
the task, and every network that fails.

Solves = ends at least 95 % of the 256 test reaches with the 800 ms hold AND has plateaued, judged two ways:
curve plateau = the mean of the last 10 % of the logged training curve within +-2 % of the mean of the 10 % before (as
scripts/exp36_set_table.py; RL's curve is a fresh random set of 128 eval episodes each time); checkpoint plateau =
episode reward on the fixed 256 test reaches at the 80 % checkpoint within +-2 % of the final one
(scripts/codol_plateau_ckpt.py).

    python3 scripts/codol_set_table.py [TAG]      (TAG: run-name suffix, default none = the standard sets)
    python3 scripts/codol_set_table.py --cells A,B [TAG]   (only the listed cells, as written, one section)
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CK = os.path.join(ROOT, "checkpoints/motornet/2link_muscle_mn/codol_reach")
ARGS = sys.argv[1:]
ONLY = None
if "--cells" in ARGS:
    i = ARGS.index("--cells")
    ONLY = tuple(c for c in ARGS[i + 1].replace(":", ",").split(",") if c)
    ARGS = ARGS[:i] + ARGS[i + 2:]
TAG = ARGS[0] if ARGS else ""
ENDED_MIN, PLATEAU = 0.95, 2.0
CELLS = ("codol{p}-sl", "codol-cn0.2{p}-sl", "codol-cn0.4{p}-sl", "codol-cn0.7{p}-sl", "codol{p}")
# two-by-two design (exp_36 plan step 3), project initialization only: supervised under RL's noise schedule, RL with
# a fixed sampling SD (pilot levels; seeds without a run are listed as MISSING)
CELLS_2X2 = ("codol-rlsched-sl", "codol-fs0.03", "codol-fs0.1", "codol-fs0.2", "codol-fs0.3")
COLS = (("ended", "ended (frac)", 3), ("t_enter_ms", "go->enter (ms)", 0), ("final_dist_cm", "final dist (cm)", 2),
        ("episode_reward", "episode reward", 2), ("peak_speed_cm_s", "peak speed (cm/s)", 0),
        ("mean_u", "mean command", 3), ("plateau_pct", "plateau last10 vs prior10 (%)", 2),
        ("plateau_ckpt_pct", "plateau 80% ckpt -> final, fixed test (%)", 2),
        ("late_trials_clipped", "late trials clipped (frac)", 3), ("late_nonfinite", "late non-finite (frac of seeds)", 2),
        ("std_after_go", "RL std pre-sigmoid, after go", 3), ("std_pre_go", "RL std pre-sigmoid, pre-go", 3),
        ("var_u_after_go", "RL command variance, after go", 6), ("train_time_s", "train wall time (s)", 0))


def fmt(v, nd):
    return ("%." + str(nd) + "f") % v if v == v else "nan"


SECTIONS = ((("listed cells", "", ONLY),) if ONLY else
            (("project initialization", "", CELLS + CELLS_2X2), ("paper initialization", "-pinit", CELLS)))
for init, p, cells in SECTIONS:
    print("\n## " + init)
    for cell in cells:
        name = cell.format(p=p)
        rs, missing = [], []
        for s in range(16):
            run = "2link_muscle_mn__gru64__%s__s%d%s" % (name, s, TAG)
            path = os.path.join(CK, run, "codol_eval.json")
            if not os.path.exists(path):
                missing.append(s)
                continue
            r = json.load(open(path))
            r["seed"] = s
            if "late_trial_grad_max" in r:
                r["late_nonfinite"] = float(r["late_trial_grad_max"] == float("inf"))
            rs.append(r)
        fails = [r for r in rs if r["ended"] < ENDED_MIN or abs(r["plateau_pct"]) > PLATEAU]
        fails2 = [r for r in rs if r["ended"] < ENDED_MIN or abs(r.get("plateau_ckpt_pct", 1e9)) > PLATEAU]
        print("%s: %d of %d solve by the curve plateau, %d of %d by the checkpoint plateau%s" % (
            name, len(rs) - len(fails), len(rs), len(rs) - len(fails2), len(rs),
            ("; MISSING seeds %s" % missing) if missing else ""))
        rl = not name.endswith("-sl")
        for key, label, nd in COLS:
            if (key.startswith("std") or key.startswith("var")) and not rl:
                continue
            v = [r[key] for r in rs if key in r and r[key] == r[key]]
            if v:
                print("   %-34s %s [%s, %s]" % (label, fmt(sum(v) / len(v), nd), fmt(min(v), nd), fmt(max(v), nd)))
        for r in [x for x in rs if x in fails or x in fails2]:
            print("   FAIL s%d: ended %.3f, curve plateau %+.2f %%, checkpoint plateau %+.2f %%" % (
                r["seed"], r["ended"], r["plateau_pct"], r.get("plateau_ckpt_pct", float("nan"))))
