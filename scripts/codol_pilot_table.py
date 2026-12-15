"""Codol-task pilot table (plain Python 3.6, no numpy; safe on the login node): mean [min, max] over seeds 0-3 of
each measure in <run_dir>/codol_eval.json (written by scripts/codol_pilot_eval.py), one table per initialization.

    python3 scripts/codol_pilot_table.py
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CK = os.path.join(ROOT, "checkpoints/motornet/2link_muscle_mn/codol_reach")
LEARNERS = (("supervised, paper noise", "codol{p}-sl"), ("supervised, RL-level noise", "codol-noise{p}-sl"),
            ("supervised, command noise 0.2", "codol-cn0.2{p}-sl"), ("supervised, command noise 0.4", "codol-cn0.4{p}-sl"),
            ("supervised, command noise 0.7", "codol-cn0.7{p}-sl"), ("RL (PPO)", "codol{p}"))
COLS = (("ended", "ended (frac)", 2), ("t_enter_ms", "go->enter (ms)", 0), ("final_dist_cm", "final dist (cm)", 2),
        ("episode_reward", "episode reward", 1), ("init_episode_reward", "reward untrained", 1),
        ("peak_speed_cm_s", "peak speed (cm/s)", 0), ("mean_u", "mean command", 3),
        ("plateau_pct", "plateau last10 vs prior10 (%)", 2), ("late_trials_clipped", "late trials clipped (frac)", 3),
        ("late_trial_grad_max", "late max trial |g|", 1), ("std_after_go", "RL std pre-sigmoid, after go", 3),
        ("var_u_after_go", "RL command variance, after go", 5), ("std_pre_go", "RL std pre-sigmoid, pre-go", 3),
        ("var_u_pre_go", "RL command variance, pre-go", 5), ("train_time_s", "train wall time (s)", 0))


def fmt(v, nd):
    return ("%." + str(nd) + "f") % v if v == v else "nan"


for init, p in (("project initialization", ""), ("paper initialization", "-pinit")):
    print("\n## " + init)
    for label, pat in LEARNERS:
        runs = ["2link_muscle_mn__gru64__%s__s%d_pilot" % (pat.format(p=p), s) for s in range(4)]
        rs = [json.load(open(os.path.join(CK, r, "codol_eval.json"))) for r in runs
              if os.path.exists(os.path.join(CK, r, "codol_eval.json"))]
        print("%s (%s, n=%d)" % (label, pat.format(p=p), len(rs)))
        for r in rs:
            if "late_trial_grad_max" in r:
                r["late_nonfinite"] = float(r["late_trial_grad_max"] == float("inf"))
        for key, name, nd in COLS + (("late_nonfinite", "late non-finite trial gradient (frac of seeds)", 2),):
            v = [r[key] for r in rs if key in r and r[key] == r[key]]
            if v:
                print("   %-34s %s [%s, %s]" % (name, fmt(sum(v) / len(v), nd), fmt(min(v), nd), fmt(max(v), nd)))
