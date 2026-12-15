"""exp_40 summary tables from results/motornet/exp40/compare.json (plain Python 3.6, no numpy; safe on the login node).

Part 1, per condition (start, lam): episode reward range, number of networks with standard performance (ends >= 95 %
of test reaches and episode reward >= -2.30), and per measure the median distance to the standard supervised set in
within-set units [range], with the count of networks beyond BOTH the edge of the standard spread and the largest
value among the lam = 0 restarts from the trained networks ("moved").
Alternative = standard performance and moved on at least one of the measures that are not noise-floor limited
(push, fb_filter, avg_reach, geometry, DSA; the two InputDSA measures move under the restart alone).

Part 2, per continued network: distances to the supervised (SL) and RL sets before (the alternative / standard
source) and after, in units. Per measure a network is counted as
  back in SL     after: to_sl <= SL edge (max(standard spread edge, restart-control max))
  in RL          after: to_rl <= RL edge (largest median distance of a standard RL network to the other RL networks)
  stayed         neither

    python3 report/exp40_summary.py
"""
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = json.load(open(os.path.join(ROOT, "results/motornet/exp40/compare.json")))
REF, RUNS = D["ref"], D["runs"]
MEAS = ["push", "fb_filter", "inputdsa_irf", "inputdsa_A", "avg_reach", "geometry", "DSA"]
SOLID = ["push", "fb_filter", "avg_reach", "geometry", "DSA"]


def lam_of(r):
    m = re.search(r"codol-x40([rt])-lam([0-9.e-]+)-sl__s(\d+)$", r)
    return (m.group(1), float(m.group(2)), int(m.group(3))) if m else None


def u(r, m, k="to_sl"):
    return RUNS[r][m][k] / REF[m]["unit"]


ctl_max = {}
for m in MEAS:
    v = [u(r, m) for r in RUNS if lam_of(r) and lam_of(r)[:2] == ("t", 0.0)]
    ctl_max[m] = max(v) if v else 0.0
sl_edge = {m: max(REF[m]["spread_max"] / REF[m]["unit"], ctl_max[m]) for m in MEAS}
rl_edge = {m: max(REF[m]["rl_own_to_rl"]) / REF[m]["unit"] for m in MEAS}


def perf_ok(r):
    x = RUNS[r]
    return x.get("ended", 0) >= 0.95 and x.get("episode_reward", -1e9) >= -2.30


def moved(r, m):
    return u(r, m) > sl_edge[m]


def fmt(v):
    return "%.2f [%.2f, %.2f]" % (sorted(v)[len(v) // 2], min(v), max(v)) if v else "-"


print("Units: within-supervised median distance. SL edge = max(standard spread edge, lam-0 restart max):")
print("  " + "  ".join("%s %.2f (spread %.2f, restart %.2f; RL edge %.2f; RL-SL %.2f)" % (
    m, sl_edge[m], REF[m]["spread_max"] / REF[m]["unit"], ctl_max[m], rl_edge[m], REF[m]["rl_to_sl"] / REF[m]["unit"])
    for m in MEAS))
print("\n## Part 1")
conds = sorted({lam_of(r)[:2] for r in RUNS if lam_of(r)})
alts = []
for c in conds:
    rs = sorted([r for r in RUNS if lam_of(r) and lam_of(r)[:2] == c], key=lambda r: lam_of(r)[2])
    rew = [RUNS[r]["episode_reward"] for r in rs if "episode_reward" in RUNS[r]]
    ok = [r for r in rs if perf_ok(r)]
    alt = [r for r in ok if any(moved(r, m) for m in SOLID)]
    if c[1] > 0:
        alts += alt
    print("%s lam %g: n %d, reward %s, standard performance %d, alternatives %d (seeds %s)" % (
        {"r": "random", "t": "trained"}[c[0]], c[1], len(rs), fmt(rew), len(ok), len(alt),
        [lam_of(r)[2] for r in alt]))
    for m in MEAS:
        v = [u(r, m) for r in rs]
        print("    %-13s to SL %s  moved %d/%d   to RL %s" % (m, fmt(v), sum(moved(r, m) for r in rs), len(rs),
                                                         fmt([u(r, m, "to_rl") for r in rs])))
print("\n## Part 2")
kinds = {"SL return": lambda r: "x40ret" in r, "PPO return": lambda r: "_x40w-codol-x40" in r,
         "PPO control (standard SL source)": lambda r: r.endswith("_x40w-std")}
for name, f in kinds.items():
    rs = sorted(r for r in RUNS if f(r))
    if not rs:
        continue
    print("%s: %d networks" % (name, len(rs)))
    for m in MEAS:
        cnt = {"back in SL": 0, "in RL": 0, "stayed": 0, "both": 0}
        rows = []
        for r in rs:
            src = RUNS[r]["source"]
            if src in RUNS:
                b_sl, b_rl = u(src, m), u(src, m, "to_rl")
            else:
                s = RUNS[r]["seed"]
                b_sl, b_rl = REF[m]["own_sl"][s] / REF[m]["unit"], REF[m]["sl_own_to_rl"][s] / REF[m]["unit"]
            a_sl, a_rl = u(r, m), u(r, m, "to_rl")
            insl, inrl = a_sl <= sl_edge[m], a_rl <= rl_edge[m]
            cnt["both" if insl and inrl else "back in SL" if insl else "in RL" if inrl else "stayed"] += 1
            rows.append("%.2f/%.2f->%.2f/%.2f" % (b_sl, b_rl, a_sl, a_rl))
        print("    %-13s %s   (to SL / to RL, before -> after: %s)" % (m, cnt, ", ".join(rows)))
    print("    reward after: %s" % fmt([RUNS[r]["episode_reward"] for r in rs if "episode_reward" in RUNS[r]]))

print("\n## Part 2, restricted to alternatives: of the sources beyond the SL edge on a measure, how many end inside it")
for name, f in kinds.items():
    rs = sorted(r for r in RUNS if f(r) and RUNS[r]["source"] in RUNS and perf_ok(RUNS[r]["source"])
                and any(moved(RUNS[r]["source"], m) for m in SOLID))
    if not rs:
        continue
    out = []
    for m in SOLID + ["inputdsa_irf", "inputdsa_A"]:
        src_out = [r for r in rs if moved(RUNS[r]["source"], m)]
        back = [r for r in src_out if u(r, m) <= sl_edge[m]]
        inrl = [r for r in src_out if u(r, m, "to_rl") <= rl_edge[m]]
        closer_rl = [r for r in src_out if u(r, m, "to_rl") < u(RUNS[r]["source"], m, "to_rl")]
        out.append("%s: %d of %d back in SL, %d in RL spread, %d closer to RL" % (
            m, len(back), len(src_out), len(inrl), len(closer_rl)))
    print("%s (%d alternatives):\n    %s" % (name, len(rs), "\n    ".join(out)))
    print("    reward after: %s" % fmt([RUNS[r]["episode_reward"] for r in rs]))
