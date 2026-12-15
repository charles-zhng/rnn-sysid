"""(plain Python, no numpy) One line per common-test JSON (results/motornet/exp36_common_test/*<pattern>*.json): means over the 8 directions."""
import glob, json, math, sys
pat = sys.argv[1] if len(sys.argv) > 1 else ""
for f in sorted(glob.glob(f"results/motornet/exp36_common_test/*{pat}*.json")):
    r = json.load(open(f)); m = lambda k: (lambda v: sum(v) / len(v) if v else float('nan'))([x for x in r[k] if not math.isnan(x)])
    eq = {k[6:]: (f"{v['residual']:.0e}", round(v["spectral_radius"], 3)) for k, v in r.items() if k.startswith("eq_dir")}
    print(f"{r['run'].replace('2link_muscle_mn__gru64__', '')}: succ={r['success']:.3f} final={m('final_dist_cm'):.2f} "
          f"(max {max(r['final_dist_cm']):.2f}) t_enter={m('t_enter_ms'):.0f}ms last05={m('last05_dist_cm'):.2f} "
          f"R={r['episode_reward']:.1f} hold_u={r['hold_u']:.3f} speed05={m('last05_hand_speed_cm_s'):.2f}cm/s "
          f"jspeed05={m('last05_joint_speed'):.3f} speed8s={m('end8s_hand_speed_cm_s'):.3f} dist8s={m('end8s_dist_cm'):.2f} "
          f"eq={eq} push_pre={r['push_pre_go_disp_cm']:.3f}cm/{r['push_pre_go_du']:.4f} "
          f"push_hold={r['push_hold_disp_cm']:.3f}cm/{r['push_hold_du']:.4f}")
