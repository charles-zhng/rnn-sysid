"""exp_36: are the reach kinematics of RL-trained (recurrent PPO) and supervised (backprop through the arm) GRU-64
networks about the same?

Deterministic policy, `test_center_out`, nominal body, the 8 canonical directions, one 3 s trial each (300 control
steps of 10 ms; target shown at 0.5 s, go cue at 1.0 s). Output index t holds the state after step t+1, so index
GO_IDX = 99 is the state at the go cue (1.0 s) and time from the go cue at index t is (t - GO_IDX) * 10 ms (the same
alignment as `exp36_common_test.py`).

Usage:
  python scripts/exp36_kinematics.py rollout [<run_name> ...]   # default: all networks of the four groups
  python scripts/exp36_kinematics.py analyze                     # metrics JSON + figure from the saved .npz files
  python scripts/exp36_kinematics.py all                         # both
Writes results/motornet/exp36_kinematics/<run>.npz, results/motornet/exp36_kinematics/summary.json and
report/exp36_figs/kinematics_rl_vs_sl.{png,pdf}.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "checkpoints/motornet/2link_muscle_mn/train_center_out"
OUT = ROOT / "results/motornet/exp36_kinematics"
FIG = ROOT / "report/exp36_figs/kinematics_rl_vs_sl"
T, GO_IDX, DT_MS = 300, 99, 10

GROUPS = {   # (condition, algorithm) -> {seed: run name}
    ("base", "RL"): {s: f"2link_muscle_mn__gru64__base__s{s}_entf1e-3_ci" for s in range(8)},
    ("varbody", "RL"): {s: f"2link_muscle_mn__gru64__varbody__s{s}_t4u300mb32_6e9" for s in range(16)},  # whole-episode RL set
    ("base", "SL"): {s: f"2link_muscle_mn__gru64__base-sl__s{s}" for s in range(16)},
    ("varbody", "SL"): {s: f"2link_muscle_mn__gru64__varbody-sl__s{s}" for s in range(16)},
}
COND_TITLE = {"base": "Trained on one fixed body", "varbody": "Trained on varied bodies"}
ALG_LABEL = {"RL": "RL", "SL": "supervised"}
ALG_COLOR = {"RL": "#D55E00", "SL": "#0072B2"}
PATH_WINDOWS_MS = {"go_to_800ms": 800, "go_to_2000ms": 2000}


# ----------------------------------------------------------------------------------------------- rollout (GPU)
def rollout(run_name):
    import jax
    import jax.numpy as jp
    from rnn_sysid import mn_arm, mn_env
    jax.config.update("jax_default_matmul_precision", "highest")

    (norm, policy, _), nets, env, _ = mn_env.load_checkpoint(CKPT / run_name)
    dist = nets.parametric_action_distribution
    n = int(nets.rnn_hidden_size)
    D = float(env._task.center_out_distance)

    def trial(angle):
        st = env.reset(jax.random.PRNGKey(0))
        start = st.info["start_xy"]
        tgt = start + D * jp.array([jp.cos(angle), jp.sin(angle), 0.0])
        st = st.replace(info={**st.info, "final_target_xy": tgt})

        def step(carry, _):
            s, h = carry
            logits, h = nets.policy_network.apply(norm, policy, {"state": s.obs["state"]}, h)
            u = dist.mode(logits)
            s = env.step(s, u)
            hand, hand_vel = mn_arm.hand(env.arm, s.data.qpos, s.data.qvel)
            return (s, h), dict(u=u, u_clipped=jp.clip(u, env.arm.min_act, 1.0), act=s.data.act, hand=hand,
                                hand_vel=hand_vel, dist=s.metrics["objective_distance"])

        _, out = jax.lax.scan(step, (st, jp.zeros(n)), None, length=T)
        out["target"], out["start"] = tgt[:2], start[:2]
        return out

    angles = jp.deg2rad(jp.arange(8) * 45.0)
    out = jax.tree_util.tree_map(np.asarray, jax.jit(jax.vmap(trial))(angles))
    hand_rel = np.asarray(jax.vmap(lambda a: mn_arm.hand(env.arm, a, jp.zeros(2))[0])(
        jp.asarray(env.reset(jax.random.PRNGKey(0)).data.qpos)[None]))[0]
    assert np.allclose(hand_rel, out["start"][0], atol=1e-5), (hand_rel, out["start"][0])
    np.savez(OUT / f"{run_name}.npz", hand=out["hand"], hand_vel=out["hand_vel"], u=out["u"],
             u_clipped=out["u_clipped"], act=out["act"], dist=out["dist"], target=out["target"],
             start=out["start"], angles_deg=np.arange(8) * 45.0, go_idx=GO_IDX, dt_ms=DT_MS,
             success_radius=float(env._success_radius), reach_distance=D)
    return out


def main_rollout(names):
    OUT.mkdir(parents=True, exist_ok=True)
    names = names or [r for g in GROUPS.values() for r in g.values()]
    t_all = time.time()
    for r in names:
        t0 = time.time()
        out = rollout(r)
        d = 100 * out["dist"][:, -1]
        print(f"{r}: final dist cm {np.round(d, 2).tolist()} ({time.time() - t0:.1f} s)", flush=True)
    print(f"rollout done: {len(names)} networks in {time.time() - t_all:.0f} s", flush=True)


# ----------------------------------------------------------------------------------------------- analysis
def metrics_one(z):
    """Per-direction kinematic quantities, aligned to the go cue."""
    hand, vel, u = z["hand"], z["hand_vel"], z["u_clipped"]           # [8, T, 2], [8, T, 2], [8, T, 6]
    tgt, start, r = z["target"], z["start"], float(z["success_radius"])
    speed = np.linalg.norm(vel, axis=-1)                               # m/s
    res = {k: [] for k in ("reaction_time_ms", "peak_speed_cm_s", "peak_time_ms", "t_enter_ms", "path_ratio",
                           "max_perp_dev_cm", "end_dist_cm", "u_pre_go", "u_final")}
    for i in range(8):
        s = speed[i, GO_IDX:]
        p = s.argmax()
        res["peak_speed_cm_s"].append(100 * s[p])
        res["peak_time_ms"].append(p * DT_MS)
        res["reaction_time_ms"].append(int(np.nonzero(s > 0.05 * s[p])[0][0]) * DT_MS)
        inside = np.nonzero(np.linalg.norm(hand[i, GO_IDX:] - tgt[i], axis=-1) <= r)[0]
        res["t_enter_ms"].append(inside[0] * DT_MS if len(inside) else np.nan)
        h = hand[i, GO_IDX:]
        a, b = h[0], tgt[i]                                            # hand at the go cue -> target centre
        e = (b - a) / np.linalg.norm(b - a)
        res["path_ratio"].append(np.linalg.norm(np.diff(h, axis=0), axis=-1).sum() / np.linalg.norm(b - a))
        rel = h - a
        res["max_perp_dev_cm"].append(100 * np.abs(rel[:, 0] * e[1] - rel[:, 1] * e[0]).max())
        res["end_dist_cm"].append(100 * np.linalg.norm(hand[i, -1] - tgt[i]))
        res["u_pre_go"].append(u[i, GO_IDX - 49:GO_IDX + 1].mean())       # last 0.5 s before the go cue
        res["u_final"].append(u[i, -50:].mean())                           # last 0.5 s of the trial
    return {k: np.asarray(v, float) for k, v in res.items()}


QUANT = [  # key, label, unit
    ("reaction_time_ms", "reaction time (speed > 5% of peak)", "ms"),
    ("peak_speed_cm_s", "peak hand speed", "cm/s"),
    ("peak_time_ms", "time of peak speed", "ms"),
    ("t_enter_ms", "time to enter the target", "ms"),
    ("path_ratio", "path length / straight-line distance", ""),
    ("max_perp_dev_cm", "max deviation from the straight line", "cm"),
    ("end_dist_cm", "distance from target centre at 3 s", "cm"),
    ("u_pre_go", "mean muscle command, last 0.5 s before go", ""),
    ("u_final", "mean muscle command, last 0.5 s of trial", ""),
]


def traj_distance(paths_a, paths_b, n_steps):
    """paths: [nets, 8, T, 2] (m). RMS (cm) between the two group-mean paths over go .. go + n_steps, and the RMS
    distance of each network from its own group mean (pooled over the group's networks)."""
    w = slice(GO_IDX, GO_IDX + n_steps + 1)
    A, B = paths_a[:, :, w], paths_b[:, :, w]
    ma, mb = A.mean(0), B.mean(0)
    between = 100 * np.sqrt((np.linalg.norm(ma - mb, axis=-1) ** 2).mean())
    within = lambda X, m: 100 * np.sqrt((np.linalg.norm(X - m, axis=-1) ** 2).mean())
    per_net = lambda X, m: [float(100 * np.sqrt((np.linalg.norm(x - m, axis=-1) ** 2).mean())) for x in X]
    return dict(between_cm=float(between), within_RL_cm=float(within(A, ma)), within_SL_cm=float(within(B, mb)),
                per_net_RL_cm=per_net(A, ma), per_net_SL_cm=per_net(B, mb))


def summarize(data, seeds_filter):
    """data[(cond, alg)][seed] = (z, metrics). seeds_filter(cond) -> set of seeds or None for all."""
    out = {}
    for cond in ("base", "varbody"):
        keep = seeds_filter(cond)
        sel = {alg: {s: v for s, v in data[(cond, alg)].items() if keep is None or s in keep} for alg in ("RL", "SL")}
        c = {"n_RL": len(sel["RL"]), "n_SL": len(sel["SL"]), "seeds_RL": sorted(sel["RL"]),
             "seeds_SL": sorted(sel["SL"]), "quantities": {}}
        for key, _, _ in QUANT:
            row = {}
            for alg in ("RL", "SL"):
                per_net = np.array([np.nanmean(m[key]) for _, m in sel[alg].values()])   # mean over 8 directions
                n_nan = int(sum(np.isnan(m[key]).sum() for _, m in sel[alg].values()))
                row[alg] = dict(mean=float(per_net.mean()), min=float(per_net.min()), max=float(per_net.max()),
                                sd=float(per_net.std(ddof=1)) if len(per_net) > 1 else 0.0, n_missing=n_nan)
            # the group means differ by more than the spread inside each group?
            gap = abs(row["RL"]["mean"] - row["SL"]["mean"])
            row["abs_diff"] = float(gap)
            row["ranges_overlap"] = bool(row["RL"]["min"] <= row["SL"]["max"] and row["SL"]["min"] <= row["RL"]["max"])
            row["diff_over_pooled_sd"] = float(gap / np.sqrt(0.5 * (row["RL"]["sd"] ** 2 + row["SL"]["sd"] ** 2)))
            c["quantities"][key] = row
        paths = {alg: np.stack([z["hand"] - z["start"][:, None, :] for z, _ in sel[alg].values()]) for alg in sel}
        c["trajectory_distance"] = {w: traj_distance(paths["RL"], paths["SL"], ms // DT_MS)
                                    for w, ms in PATH_WINDOWS_MS.items()}
        out[cond] = c
    return out


def make_figure(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 8.6), gridspec_kw=dict(height_ratios=[1.25, 1]))
    t_ms = (np.arange(T) - GO_IDX) * DT_MS
    for j, cond in enumerate(("base", "varbody")):
        ax = axes[0, j]
        z0 = next(iter(data[(cond, "RL")].values()))[0]
        r = 100 * float(z0["success_radius"])
        for i in range(8):
            c = 100 * (z0["target"][i] - z0["start"][i])
            ax.add_patch(plt.Circle(c, r, fill=False, color="0.4", lw=1.0))
        for alg in ("SL", "RL"):
            for z, _ in data[(cond, alg)].values():
                p = 100 * (z["hand"] - z["start"][:, None, :])
                for i in range(8):
                    ax.plot(p[i, GO_IDX:, 0], p[i, GO_IDX:, 1], color=ALG_COLOR[alg], lw=0.6, alpha=0.55)
        ax.set_aspect("equal")
        ax.set_xlim(-13.5, 13.5)
        ax.set_ylim(-13.5, 13.5)
        ax.set_xlabel("hand x from start (cm)")
        ax.set_ylabel("hand y from start (cm)")
        ax.set_title(f"{COND_TITLE[cond]}\nRL n={len(data[(cond, 'RL')])}, supervised n={len(data[(cond, 'SL')])}",
                     fontsize=10)

        ax = axes[1, j]
        for alg in ("SL", "RL"):
            sp = np.stack([100 * np.linalg.norm(z["hand_vel"], axis=-1).mean(0) for z, _ in data[(cond, alg)].values()])
            ax.fill_between(t_ms, sp.min(0), sp.max(0), color=ALG_COLOR[alg], alpha=0.25, lw=0)
            ax.plot(t_ms, sp.mean(0), color=ALG_COLOR[alg], lw=1.8, label=ALG_LABEL[alg])
        ax.axvline(0, color="0.5", lw=0.8, ls="--")
        ax.set_xlim(-100, 600)
        ax.set_xlabel("time from go cue (ms)")
        ax.set_ylabel("hand speed (cm/s)\n(mean over 8 directions)")
        ax.set_title("Hand speed: line = mean over networks, band = range", fontsize=10)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=ALG_COLOR[a], lw=2, label=ALG_LABEL[a]) for a in ("RL", "SL")]
    handles.append(Line2D([], [], color="0.4", lw=1, marker="o", ls="", mfc="none", ms=9,
                          label="target (2 cm radius)"))
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{FIG}.png", dpi=170)
    fig.savefig(f"{FIG}.pdf")
    print(f"wrote {FIG}.png/.pdf")


def main_analyze():
    data = {}
    for g, runs in GROUPS.items():
        data[g] = {}
        for s, r in runs.items():
            z = dict(np.load(OUT / f"{r}.npz"))
            data[g][s] = (z, metrics_one(z))
    shared = {"base": set(range(8)), "varbody": set(range(16))}
    summary = dict(all_seeds=summarize(data, lambda c: None), shared_seeds=summarize(data, lambda c: shared[c]),
                   per_network={GROUPS[g][s]: {k: v.tolist() for k, v in m.items()}
                                for g in data for s, (_, m) in data[g].items()},
                   notes=dict(alignment="time 0 = state at the go cue (output index 99)",
                              path_ratio="path length from the go cue to 3 s / distance from hand at go cue to target "
                                         "centre",
                              max_perp_dev="max distance from the line hand-at-go-cue -> target centre, go cue to 3 s",
                              muscle_command="clipped to [min_act, 1] as the arm applies it; mean over 6 muscles",
                              per_network_values="mean over the 8 directions; mean/min/max/sd are over networks"))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    for which in ("all_seeds", "shared_seeds"):
        print(f"\n===== {which} =====")
        for cond, c in summary[which].items():
            print(f"--- {cond}: RL n={c['n_RL']}, supervised n={c['n_SL']}")
            for key, label, unit in QUANT:
                q = c["quantities"][key]
                f = lambda d: f"{d['mean']:.3f} [{d['min']:.3f}, {d['max']:.3f}]"
                print(f"  {label:45s} {unit:5s} RL {f(q['RL'])}  SL {f(q['SL'])}  |diff|/sd={q['diff_over_pooled_sd']:.2f}"
                      f" overlap={q['ranges_overlap']} nan RL/SL={q['RL']['n_missing']}/{q['SL']['n_missing']}")
            for w, d in c["trajectory_distance"].items():
                print(f"  path RMS {w}: between {d['between_cm']:.3f} cm, within RL {d['within_RL_cm']:.3f} cm, "
                      f"within SL {d['within_SL_cm']:.3f} cm")
    make_figure(data)


if __name__ == "__main__":
    if sys.argv[1] == "rollout":
        main_rollout(sys.argv[2:])
    elif sys.argv[1] == "analyze":
        main_analyze()
    elif sys.argv[1] == "all":
        main_rollout([])
        main_analyze()
