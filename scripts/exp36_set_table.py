"""exp_36 set table (plain Python 3.6, no numpy; safe on the login node): common test + push test + training-curve
plateau for a set of networks, with a pass/fail per network.

Pass = all three:
  reach   all 8 canonical reaches end inside the 2 cm target (success == 1)
  plateau mean eval reward over the last 10 % of training minus the mean over the 10 % before it, as a fraction of
          the latter, within +-PLATEAU (supervised: test_reward of metrics.csv, 64 fixed test trials; RL:
          eval/episode_reward of metrics.csv). Also reported, not deciding: (R_end - R_80%)/|R_80%| and the largest
          dip below R_end in the last 20 %
  rest    hold extended to 8 s: hand speed < REST_CM_S in every direction and the hand still inside the target
Usage: python3 scripts/exp36_set_table.py <run_name_pattern with {s}> <seeds e.g. 0-15> [more patterns ...]
  e.g. python3 scripts/exp36_set_table.py 2link_muscle_mn__gru64__base-sl__s{s} 0-15
"""
import csv
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CK = os.path.join(ROOT, "checkpoints/motornet/2link_muscle_mn/train_center_out")
RES = os.path.join(ROOT, "results/motornet/exp36_common_test")
PLATEAU, REST_CM_S = 0.02, 0.5


def seeds(text):
    out = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def curve(run):
    rows = list(csv.DictReader(open(os.path.join(CK, run, "metrics.csv"))))
    if "test_reward" in rows[0]:
        xs, ys = [float(r["update"]) for r in rows], [float(r["test_reward"]) for r in rows]
    else:
        xs, ys = [float(r["step"]) for r in rows], [float(r["eval/episode_reward"]) for r in rows]
    i80 = min(i for i, x in enumerate(xs) if x >= 0.8 * xs[-1])
    i90 = min(i for i, x in enumerate(xs) if x > 0.9 * xs[-1])
    i80b = min(i for i, x in enumerate(xs) if x > 0.8 * xs[-1])
    last, prev = avg(ys[i90:]), avg(ys[i80b:i90])
    smooth = (last - prev) / abs(prev)
    change = (ys[-1] - ys[i80]) / abs(ys[i80])
    dip = (ys[-1] - min(ys[i80:])) / abs(ys[-1])
    return smooth, change, dip


avg = lambda v: sum(v) / len(v)
args = sys.argv[1:]
for pattern, sd in zip(args[::2], args[1::2]):
    rows = []
    for s in seeds(sd):
        run = pattern.format(s=s)
        path = os.path.join(RES, run + ".json")
        if not os.path.exists(path):
            print("  missing", run)
            continue
        r = json.load(open(path))
        smooth, change, dip = curve(run)
        reach = r["success"] == 1.0
        plateau = abs(smooth) <= PLATEAU
        rest = max(r["end8s_hand_speed_cm_s"]) < REST_CM_S and max(r["end8s_dist_cm"]) < 2.0
        rows.append(dict(s=s, success=r["success"], final=avg(r["final_dist_cm"]), reward=r["episode_reward"], smooth=100 * smooth,
                         reach_ok=reach, plateau_ok=plateau, rest_ok=rest, change=100 * change, dip=100 * dip, speed8=avg(r["end8s_hand_speed_cm_s"]),
                         speed8max=max(r["end8s_hand_speed_cm_s"]), pre_disp=r["push_pre_go_disp_cm"],
                         pre_du=r["push_pre_go_du"], hold_disp=r["push_hold_disp_cm"], hold_du=r["push_hold_du"],
                         t_enter=avg([x for x in r["t_enter_ms"] if not math.isnan(x)] or [float("nan")]),
                         ok=reach and plateau and rest,
                         why=",".join(n for n, f in (("reach", reach), ("plateau", plateau), ("rest", rest)) if not f)))
    if not rows:
        continue
    print("%s  seeds %s: %d of %d pass (reach %d, plateau %d, rest %d)" % (
        pattern, sd, sum(r["ok"] for r in rows), len(rows), sum(r["reach_ok"] for r in rows),
        sum(r["plateau_ok"] for r in rows), sum(r["rest_ok"] for r in rows)))
    for k, label in (("success", "success"), ("final", "final dist (cm)"), ("t_enter", "time to enter (ms)"),
                     ("reward", "test reward"), ("smooth", "plateau: last10% vs prior10% (%)"),
                     ("change", "R_end vs R_80% (%)"), ("dip", "max dip last 20% (%)"), ("speed8", "hand speed at 8 s (cm/s)"),
                     ("speed8max", "  max over directions"), ("pre_disp", "push pre-go: peak disp (cm)"),
                     ("pre_du", "push pre-go: peak du"), ("hold_disp", "push final hold: peak disp (cm)"),
                     ("hold_du", "push final hold: peak du")):
        v = [r[k] for r in rows]
        print("  %-32s %9.4g [%.4g, %.4g]" % (label, avg(v), min(v), max(v)))
    fails = [r for r in rows if not r["ok"]]
    if fails:
        print("  failing: " + "; ".join("s%d (%s: success %.3g, final %.2g cm, reward %.0f, plateau %.1f%%, dip %.1f%%, "
                                        "8 s speed max %.2g cm/s)" % (r["s"], r["why"], r["success"], r["final"],
                                                                     r["reward"], r["smooth"], r["dip"], r["speed8max"])
                                        for r in fails))
