"""exp_36 pilot table (plain Python): per cell, mean [min, max] over seeds 0-3 of the common-test and push numbers."""
import json, math
J = "results/motornet/exp36_common_test/2link_muscle_mn__gru64__{}__s{}.json"
avg = lambda v: sum(v) / len(v)
cols = [("success", lambda r: r["success"]), ("final_cm", lambda r: avg(r["final_dist_cm"])),
        ("t_enter_ms", lambda r: avg([x for x in r["t_enter_ms"] if not math.isnan(x)] or [float("nan")])),
        ("last0.5s_cm", lambda r: avg(r["last05_dist_cm"])), ("reward", lambda r: r["episode_reward"]),
        ("hold_u", lambda r: r["hold_u"]), ("speed_last0.5s_cm/s", lambda r: avg(r["last05_hand_speed_cm_s"])),
        ("speed_8s_cm/s", lambda r: avg(r["end8s_hand_speed_cm_s"])),
        ("push_pre_disp_cm", lambda r: r["push_pre_go_disp_cm"]), ("push_pre_du", lambda r: r["push_pre_go_du"]),
        ("push_hold_disp_cm", lambda r: r["push_hold_disp_cm"]), ("push_hold_du", lambda r: r["push_hold_du"])]
for cell in ("base", "varbody", "base-sl", "varbody-sl", "base-noise-sl"):
    rs = [json.load(open(J.format(cell, s))) for s in range(4)]
    print(f"{cell}: " + "; ".join(f"{n} {avg([f(r) for r in rs]):.3g} [{min(f(r) for r in rs):.3g}, {max(f(r) for r in rs):.3g}]" for n, f in cols))
