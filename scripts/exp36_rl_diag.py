"""exp_36 RL diagnostics (RL tuning agent, 2026-11-23). Three parts, each writes results/motornet/exp36_rl_diag/<part>.json.

  rest   <run_dir> ...   8 canonical reaches extended to 8 s (deterministic, nominal body). Per direction: hand speed and
                         distance to the target in windows, dominant frequency and peak-to-peak amplitude of the hand
                         over 4-8 s, net displacement vs path length over 6-8 s (drift vs cycle); closed-loop fixed point
                         (`armexp.solve_equilibrium`) started from the state at 3 s and at 8 s: residual, spectral radius,
                         frequency of the largest eigenvalue, hand distance of the fixed point from the target.
  evalnoise <run_dir> [n_ckpt]   the last n_ckpt params_step_*.pkl evaluated on one fixed set of N_EVAL train_center_out
                         episodes (deterministic, nominal body, as brax's eval); mean, std, sd of the 128-episode
                         sub-means, fraction of episodes below 400, catch / non-catch means.
  offset <run_dir> ...   8 canonical reaches (3 s): hand-minus-target vector at the end, reward by phase (pre-go,
                         movement = go to go+0.5 s, final hold = last 1.5 s), hold effort cost per step; stochastic
                         rollouts (policy's own action noise, 64 per direction): fraction of final-hold steps outside
                         the target and mean final-hold reward; minimum static effort to hold the hand still at the
                         target centre vs at the network's hold position (activations in [min_act, 1], qd = 0).
"""
import json
import re
import sys
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np

from rnn_sysid import mn_arm, mn_env

jax.config.update("jax_default_matmul_precision", "highest")
OUT = Path(__file__).resolve().parents[1] / "results/motornet/exp36_rl_diag"
DT, GO = 0.01, 100
N_EVAL, SUB = 4096, 128


def policy_step(nets, norm, policy):
    dist = nets.parametric_action_distribution

    def f(obs, h, key=None):
        logits, h = nets.policy_network.apply(norm, policy, {"state": obs}, h)
        u = dist.mode(logits) if key is None else dist.sample(logits, key)
        return u, h, dist.create_dist(logits).scale
    return f


def canonical(env, angle):
    st = env.reset(jax.random.PRNGKey(0))
    D = float(env._task.center_out_distance)
    tgt = st.info["start_xy"] + D * jp.array([jp.cos(angle), jp.sin(angle), 0.0])
    return st.replace(info={**st.info, "final_target_xy": tgt}), tgt


def rollout(env, pol, n, st, T, key=None):
    def step(carry, k):
        s, h = carry
        u, h, _ = pol(s.obs["state"], h, k)
        s = env.step(s, u)
        hand, v = mn_arm.hand(env.arm, s.data.qpos, s.data.qvel)
        return (s, h), dict(u=u, hand=hand, speed=jp.linalg.norm(v), dist=s.metrics["objective_distance"],
                            reward=s.reward, y=jp.concatenate([h, s.data.qpos, s.data.qvel, s.data.act]))
    keys = None if key is None else jax.random.split(key, T)
    return jax.lax.scan(step, (st, jp.zeros(n)), keys, length=T)[1]


def load(run):
    (norm, policy, _), nets, env, cfg = mn_env.load_checkpoint(run)
    return env, policy_step(nets, norm, policy), int(nets.rnn_hidden_size), (norm, policy, nets)


def part_rest(runs):
    from rnn_sysid import arm, armexp
    out = {}
    angles = jp.deg2rad(jp.arange(8) * 45.0)
    for run in runs:
        env, pol, n, _ = load(run)
        T = 800
        o = jax.jit(jax.vmap(lambda a: rollout(env, pol, n, canonical(env, a)[0], T)))(angles)
        o = {k: np.asarray(v) for k, v in o.items()}
        tg = np.asarray(jax.vmap(lambda a: canonical(env, a)[1])(angles))[:, :2]
        system = armexp.ArmSystem(ctrl=arm.GRUController.load(Path(run)), env=env)
        res = []
        for d in range(8):
            hand = o["hand"][d]                         # [T, 2]
            w = lambda a, b: slice(int(a / DT), int(b / DT))
            x = hand[w(4, 8)] - hand[w(4, 8)].mean(0)
            spec = np.abs(np.fft.rfft(x, axis=0)) ** 2
            freqs = np.fft.rfftfreq(len(x), DT)
            k = 1 + int(np.argmax(spec[1:].sum(1)))
            path = np.linalg.norm(np.diff(hand[w(6, 8)], axis=0), axis=1).sum()
            net = np.linalg.norm(hand[w(6, 8)][-1] - hand[w(6, 8)][0])
            r = dict(dir=d,
                     speed_cm_s={f"{a}-{b}s": float(100 * o["speed"][d][w(a, b)].mean()) for a, b in ((1.5, 3), (3, 4), (4, 6), (6, 8))},
                     dist_cm={f"{t}s": float(100 * o["dist"][d][int(t / DT) - 1]) for t in (3, 4, 6, 8)},
                     peak_hz=float(freqs[k]), p2p_cm_4_8s=float(100 * np.max(np.ptp(hand[w(4, 8)], axis=0))),
                     p2p_cm_7_8s=float(100 * np.max(np.ptp(hand[w(7, 8)], axis=0))),
                     path_cm_6_8s=float(100 * path), net_cm_6_8s=float(100 * net),
                     mean_u_7_8s=float(o["u"][d][w(7, 8)].mean()))
            for t0 in (3, 8):
                y, resid, J = armexp.solve_equilibrium(system, o["y"][d][int(t0 / DT) - 1], angle_index=d)
                ok = np.all(np.isfinite(J)) and np.all(np.isfinite(y))
                ev = np.linalg.eigvals(J) if ok else np.array([np.nan])
                i = int(np.argmax(np.abs(ev)))
                q = y[n:n + 2]
                hxy = np.asarray(mn_arm.hand(env.arm, jp.asarray(q), jp.zeros(2))[0]) if ok else np.full(2, np.nan)
                r[f"eq_from_{t0}s"] = dict(residual=float(resid), rho=float(np.abs(ev[i])),
                                          freq_hz=float(abs(np.angle(ev[i])) / (2 * np.pi * DT)),
                                          n_unstable=int(np.sum(np.abs(ev) > 1)),
                                          dist_cm=float(100 * np.linalg.norm(hxy - tg[d])))
            res.append(r)
        name = Path(run).name
        out[name] = res
        print(name, flush=True)
        for r in res:
            print("  dir %d speed %s dist %s peak %.2f Hz p2p(4-8s) %.2f cm p2p(7-8s) %.2f path/net(6-8s) %.2f/%.2f cm "
                  "eq3s rho %.4f f %.2f Hz unst %d res %.1e d %.2f | eq8s rho %.4f f %.2f Hz unst %d res %.1e d %.2f" % (
                      r["dir"], {k: round(v, 2) for k, v in r["speed_cm_s"].items()}, {k: round(v, 2) for k, v in r["dist_cm"].items()},
                      r["peak_hz"], r["p2p_cm_4_8s"], r["p2p_cm_7_8s"], r["path_cm_6_8s"], r["net_cm_6_8s"],
                      *(r["eq_from_3s"][k] for k in ("rho", "freq_hz", "n_unstable", "residual", "dist_cm")),
                      *(r["eq_from_8s"][k] for k in ("rho", "freq_hz", "n_unstable", "residual", "dist_cm"))), flush=True)
    return out


def part_evalnoise(run, n_ckpt):
    run = Path(run)
    files = sorted(run.glob("params_step_*.pkl"), key=lambda p: int(re.findall(r"\d+", p.name)[0]))[-n_ckpt:]
    (_, _, _), nets, env, cfg = mn_env.load_checkpoint(run)
    tenv = mn_env.MotorNetReachingEnv("train_center_out", config_overrides=dict(cfg.get("env_overrides", {})) or None)
    n = int(nets.rnn_hidden_size)
    keys = jax.random.split(jax.random.PRNGKey(1234), N_EVAL)
    import pickle

    @jax.jit
    def evaluate(norm, policy, keys):
        pol = policy_step(nets, norm, policy)

        def one(k):
            st = tenv.reset(k)
            o = rollout(tenv, pol, n, st, 300)
            return o["reward"].sum(), st.info["is_catch"]
        return jax.vmap(one)(keys)

    rows = []
    for f in files:
        norm, policy, _ = pickle.load(open(f, "rb"))
        R, catch = (np.asarray(v) for v in evaluate(norm, policy, keys))
        sub = R.reshape(-1, SUB).mean(1)
        row = dict(file=f.name, step=int(re.findall(r"\d+", f.name)[0]), mean=float(R.mean()), std=float(R.std()),
                   sd_sub128=float(sub.std()), min_sub128=float(sub.min()), max_sub128=float(sub.max()),
                   frac_below_400=float((R < 400).mean()), frac_below_0=float((R < 0).mean()), min=float(R.min()),
                   catch_mean=float(R[catch].mean()), reach_mean=float(R[~catch].mean()),
                   median=float(np.median(R)))
        rows.append(row)
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
    return {run.name: rows}


def static_effort(arm_p, q, w):
    """Minimum of sum((a*w)^2) over activations a in [min_act, 1] such that the muscles hold posture q still (qd = 0)."""
    length, velocity, moment = mn_arm.geometry(arm_p, q, jp.zeros(2))
    _, flpe, flce, fvce = mn_arm.muscle_curves(arm_p, length, velocity)
    f0 = jp.asarray(arm_p.f0)
    G = -moment * (flce * fvce * f0)[None, :]            # torque per unit activation, [2, 6]
    b = moment @ (arm_p.passive * flpe * f0)               # torque the activations must supply
    lo = arm_p.min_act

    def loss(a, lam):
        return jp.sum((a * w) ** 2) + lam * jp.sum((G @ a - b) ** 2)

    a = jp.full(6, 0.1)
    for lam in (1e2, 1e4, 1e6):
        lr = 0.5 / (1.0 + lam * jp.linalg.norm(G, 2) ** 2)
        def body(a, _):
            return jp.clip(a - lr * jax.grad(loss)(a, lam), lo, 1.0), None
        a, _ = jax.lax.scan(body, a, None, length=4000)
    return jp.sum((a * w) ** 2), jp.max(jp.abs(G @ a - b)), a


def part_offset(runs):
    out = {}
    angles = jp.deg2rad(jp.arange(8) * 45.0)
    for run in runs:
        env, pol, n, _ = load(run)
        o = jax.jit(jax.vmap(lambda a: rollout(env, pol, n, canonical(env, a)[0], 300)))(angles)
        o = {k: np.asarray(v) for k, v in o.items()}
        tg = np.asarray(jax.vmap(lambda a: canonical(env, a)[1])(angles))[:, :2]
        off = o["hand"][:, -1] - tg                          # [8, 2]
        hold_off = o["hand"][:, -50:].mean(1) - tg
        R = o["reward"]
        w = np.asarray(env._actuator_force_unit)
        ccw = env._task.control_cost_weight
        eff_hold = ccw * ((o["u"][:, -150:] * w) ** 2).sum(-1).mean(1)          # effort cost per step, last 1.5 s
        res = dict(offset_cm=(100 * off).round(3).tolist(), offset_norm_cm=(100 * np.linalg.norm(off, axis=1)).round(3).tolist(),
                   hold_offset_cm=(100 * hold_off).round(3).tolist(),
                   mean_offset_vec_cm=(100 * off.mean(0)).round(3).tolist(),
                   reward_total=float(R.sum(1).mean()), reward_prego=float(R[:, :GO].sum(1).mean()),
                   reward_move=float(R[:, GO:GO + 50].sum(1).mean()), reward_settle=float(R[:, GO + 50:150].sum(1).mean()),
                   reward_final_hold=float(R[:, -150:].sum(1).mean()), effort_cost_per_step_hold=float(eff_hold.mean()),
                   prego_dist_cm=float(100 * o["dist"][:, 20:GO].mean()))
        # stochastic rollouts with the policy's own action noise
        if "sl" not in Path(run).name.split("__")[2]:
            keys = jax.random.split(jax.random.PRNGKey(7), 8 * 64).reshape(8, 64, 2)
            so = jax.jit(jax.vmap(jax.vmap(lambda a, k: rollout(env, pol, n, canonical(env, a)[0], 300, k), (None, 0)), (0, 0)))(angles, keys)
            sd = np.asarray(so["dist"])
            res.update(stoch_frac_outside_final_hold=float((sd[:, :, -150:] > env._success_radius).mean()),
                       stoch_reward_total=float(np.asarray(so["reward"]).sum(-1).mean()),
                       stoch_reward_final_hold=float(np.asarray(so["reward"])[:, :, -150:].sum(-1).mean()),
                       stoch_hold_dist_cm=float(100 * sd[:, :, -150:].mean()),
                       stoch_hold_hand_sd_cm=float(100 * np.asarray(so["hand"])[:, :, -150:].std(axis=1).mean()))
        # minimum static effort at the target centre vs at the network's own hold position
        eff = []
        for d in range(8):
            e_c, r_c, _ = static_effort(env.arm, mn_arm.inverse_kinematics(env.arm, jp.asarray(tg[d])), jp.asarray(w))
            e_h, r_h, _ = static_effort(env.arm, mn_arm.inverse_kinematics(env.arm, jp.asarray(o["hand"][d, -1])), jp.asarray(w))
            eff.append((ccw * float(e_c), ccw * float(e_h), float(r_c), float(r_h)))
        eff = np.array(eff)
        res.update(static_effort_centre=eff[:, 0].round(6).tolist(), static_effort_hold=eff[:, 1].round(6).tolist(),
                   static_residual_max=float(eff[:, 2:].max()))
        out[Path(run).name] = res
        print(Path(run).name, json.dumps({k: (np.round(v, 4).tolist() if isinstance(v, list) else round(v, 5)) for k, v in res.items()}), flush=True)
    return out


def part_prego(runs):
    """Pre-go hold (steps 0-99) of the 8 canonical reaches: sums of the hold term (1 - d / margin), the inside bonus and
    the effort cost, mean distance from the start by 20-step window, mean command."""
    out = {}
    angles = jp.deg2rad(jp.arange(8) * 45.0)
    for run in runs:
        env, pol, n, _ = load(run)
        o = jax.jit(jax.vmap(lambda a: rollout(env, pol, n, canonical(env, a)[0], GO)))(angles)
        d, u = np.asarray(o["dist"]), np.asarray(o["u"])
        task = env._task
        w = np.asarray(env._actuator_force_unit)
        inside = d < env._success_radius
        effort = task.control_cost_weight * np.where(inside, 1.0, task.control_cost_gamma_far) * ((u * w) ** 2).sum(-1)
        res = dict(reward=float(np.asarray(o["reward"]).sum(1).mean()), hold_term=float((1 - d / task.hold_margin_m).sum(1).mean()),
                   bonus=float(inside.sum(1).mean()), effort=float(effort.sum(1).mean()), mean_u=float(u.mean()),
                   dist_mm_by_20=[float(1000 * d[:, i:i + 20].mean()) for i in range(0, GO, 20)])
        out[Path(run).name] = res
        print(Path(run).name, json.dumps({k: (np.round(v, 3).tolist() if isinstance(v, list) else round(v, 3)) for k, v in res.items()}), flush=True)
    return out


def part_restcurve(run, n_ckpt):
    """Hand speed at 8 s (max over the 8 canonical directions) for the last n_ckpt params_step_*.pkl of one run."""
    import pickle
    run = Path(run)
    files = sorted(run.glob("params_step_*.pkl"), key=lambda p: int(re.findall(r"\d+", p.name)[0]))[-n_ckpt:]
    _, nets, env, _ = mn_env.load_checkpoint(run)
    n = int(nets.rnn_hidden_size)
    angles = jp.deg2rad(jp.arange(8) * 45.0)

    @jax.jit
    def speeds(norm, policy):
        pol = policy_step(nets, norm, policy)
        o = jax.vmap(lambda a: rollout(env, pol, n, canonical(env, a)[0], 800))(angles)
        return o["speed"][:, -10:].mean(1), o["dist"][:, -1], o["speed"][:, 150:300].mean(1)

    rows = []
    for f in files:
        norm, policy, _ = pickle.load(open(f, "rb"))
        sp, d, sp3 = (np.asarray(v) for v in speeds(norm, policy))
        rows.append(dict(step=int(re.findall(r"\d+", f.name)[0]), max_speed8_cm_s=float(100 * sp.max()),
                         n_dirs_moving=int((sp > 0.005).sum()), max_dist8_cm=float(100 * d.max()),
                         max_speed_1p5_3s_cm_s=float(100 * sp3.max())))
        print(run.name, rows[-1], flush=True)
    return {run.name: rows}


def part_holdcost(runs):
    """Per direction of the 8 canonical reaches (3 s): final-hold (last 1.5 s) reward, effort cost and mean hand speed,
    so the reward cost of an oscillation can be compared with a direction where the hand rests."""
    out = {}
    angles = jp.deg2rad(jp.arange(8) * 45.0)
    for run in runs:
        env, pol, n, _ = load(run)
        o = jax.jit(jax.vmap(lambda a: rollout(env, pol, n, canonical(env, a)[0], 300)))(angles)
        u, R, sp = np.asarray(o["u"])[:, -150:], np.asarray(o["reward"])[:, -150:], np.asarray(o["speed"])[:, -150:]
        w = np.asarray(env._actuator_force_unit)
        eff = env._task.control_cost_weight * ((u * w) ** 2).sum(-1)
        res = dict(hold_reward=R.sum(1).round(3).tolist(), hold_effort=eff.sum(1).round(4).tolist(),
                   hold_speed_cm_s=(100 * sp.mean(1)).round(2).tolist(), u_sd=u.std(1).mean(1).round(4).tolist())
        out[Path(run).name] = res
        print(Path(run).name, json.dumps(res), flush=True)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    part, args = sys.argv[1], sys.argv[2:]
    if part == "rest":
        res, name = part_rest(args), "rest"
    elif part == "evalnoise":
        res, name = part_evalnoise(args[0], int(args[1]) if len(args) > 1 else 12), "evalnoise__" + Path(args[0]).name
    elif part == "restcurve":
        res, name = part_restcurve(args[0], int(args[1]) if len(args) > 1 else 12), "restcurve__" + Path(args[0]).name
    elif part == "holdcost":
        res, name = part_holdcost(args), "holdcost"
    elif part == "prego":
        res, name = part_prego(args), "prego"
    elif part == "offset":
        res, name = part_offset(args), "offset"
    else:
        raise SystemExit(part)
    tag = ""
    if part not in ("evalnoise", "restcurve"):
        tag = "__" + Path(args[0]).name if len(args) == 1 else ""
    (OUT / f"{name}{tag}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
