"""exp_36 stage 3a: per-network features of the five GRU-64 sets (RL / supervised, fixed / varied body, supervised
with command noise). Exploratory. Everything on the nominal body, `test_center_out` timing (target shown at step 50,
go cue at step 100, 300 steps of 10 ms), the 8 canonical reach directions, the same trials for every network.

Index convention (`rnn_sysid.arm.make_rollout`): h[t+1] = F(h[t], s[t]); u[t] = H(h[t+1]); x[t] and finger[t] are the
arm state and hand position after t steps. So h[100] is the last hidden state before the go cue is seen, h[50] the
last one before the target is seen.

Trials per network (one compiled rollout of 72 trials, called twice):
  call 1  8 deterministic reaches (no noise)  +  64 reaches with white hand-force noise (8 directions x K = 8 draws,
          FORCE_SD N per axis per 10 ms step, same draws for every network)
  call 2  the 64 noisy trials again with feedback replayed (open loop): trial k of a direction receives the live
          observations of trial k+1 (mod K) of the same direction and the same network, and its own force noise
          + the 8 deterministic reaches replaying their own observations (must equal the live reaches; a check)

Features (one JSON per network in results/motornet/exp36_features/<run>.json):
  activity    participation ratio of h over 0-800 ms after the go cue (8 reaches pooled) and over the whole trial;
              preparatory size = largest |h[t] - h[50]| for t in 50..100, reach size = largest |h[t] - h[100]| for t
              in 100..180, and their ratio; mean |h| and mean |h[t+1] - h[t]| over the whole trial
  dynamics    hold equilibrium (`armexp.solve_equilibrium`) and A = dF/dh, B = dF/ds there (`armexp.local_operators`),
              directions 0 and 4, at the final hold (started from the state at 3 s, go cue on) and at the pre-go hold
              (started from the state at 1 s, target shown, go cue off; `armexp.HOLD_T0` set to 75 for that solve).
              Spectral radius of A, number of eigenvalues with modulus > 0.9, largest frequency among those (Hz),
              slowest time constant -dt / ln(rho) (s), norm of B with each sensory column scaled by its typical size
              (`arm.PROBE_SCALE`: 0.02 rad, 0.2 rad/s, 1 cm), also split into proprioceptive and target-hand columns;
              spectral radius of the closed-loop one-step Jacobian
  feedback    replay: change of final distance and of episode reward (replay minus live, mean over the 64 trials);
              push responses copied from results/motornet/exp36_common_test/<run>.json
  weights     from params_init.pkl / params_final.pkl (policy only): Frobenius norm of the change per group
              (input kernels, recurrent kernels, output kernel of the command mean), relative to the starting norm;
              effective rank (participation ratio of squared singular values) of the recurrent change [64 x 192]
  behaviour   `exp36_kinematics.metrics_one` on the deterministic reaches (peak speed, path ratio, deviation from
              the straight line, ...); effort = sum over steps and muscles of u^2 x 10 ms (whole trial, clipped
              commands as applied); co-contraction = sum over the 3 antagonist pairs of min(flexor, extensor),
              mean over the last 0.5 s before go and over the last 0.5 s of the trial; endpoint spread under the force
              noise (RMS distance of the 3 s hand positions from their per-direction mean, live feedback)
`collect` adds the cross-network weight comparisons (starting weights equal across trainers? cosine of the RL and
supervised weight changes per seed) and writes features.csv + weights_pairs.json.

Usage:
  python scripts/exp36_features.py run [--regimes base,base-sl] [--seeds 0,1]
  python scripts/exp36_features.py collect
"""
from __future__ import annotations

import argparse
import json
import pickle
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
CKPT = ROOT / "checkpoints/motornet/2link_muscle_mn/train_center_out"
OUT = ROOT / "results/motornet/exp36_features"
COMMON = ROOT / "results/motornet/exp36_common_test"
REGIMES = ["base-sl", "base-noise-sl", "base", "varbody-sl", "varbody-u300"]   # varbody-u300 = RL varied-body set
T, TG, GO, DT = 300, 50, 100, 0.01
MOVE_STEPS = 80                     # 800 ms after the go cue
K, FORCE_SD, NOISE_SEED = 8, 0.5, 1234
EQ_DIRS, PREGO_T0 = (0, 4), 75
SLOW = 0.9
PAIRS = ((0, 1), (2, 3), (4, 5))    # shoulder, elbow, biarticular: (flexor, extensor)


TAG = ""                            # run tag after the seed (`run --tag _t4u300mb32_6e9`); "" = standard sets


def run_name(regime, seed):
    from rnn_sysid.arm import REGIME_TAGS      # set name -> (regime, run tag), e.g. varbody-u300
    if regime in REGIME_TAGS:
        r, tag = REGIME_TAGS[regime]
        return f"2link_muscle_mn__gru64__{r}__s{seed}{tag}"
    return f"2link_muscle_mn__gru64__{regime}__s{seed}{TAG}"


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


# ----------------------------------------------------------------------------------------------- weights
def flat_params(tree, prefix=""):
    out = {}
    for k, v in tree.items():
        if isinstance(v, dict) or hasattr(v, "items"):
            out.update(flat_params(v, f"{prefix}{k}/"))
        else:
            out[f"{prefix}{k}"] = np.asarray(v, np.float64)
    return out


def weight_groups(policy):
    """{'input': [...], 'recurrent': [...], 'output': [...]} of kernels from the policy params (flat dict).
    GRU cell: input kernels i*, recurrent kernels h*; output = command-mean columns of the mean layer kernel."""
    flat = flat_params(policy)
    g = {"input": [], "recurrent": [], "output": []}
    for name in sorted(flat):
        parts = name.split("/")
        if parts[-1] != "kernel":
            continue
        layer = parts[-2]
        if "mean_layer" in parts:
            g["output"].append(flat[name][:, :6])
        elif layer.startswith("i"):
            g["input"].append(flat[name])
        elif layer.startswith("h"):
            g["recurrent"].append(flat[name])
        else:
            raise ValueError(f"unknown kernel {name}")
    return g, flat


def weight_features(run_dir):
    p0 = load_pickle(run_dir / "params_init.pkl")[1]
    p1 = load_pickle(run_dir / "params_final.pkl")[1]
    g0, _ = weight_groups(p0)
    g1, _ = weight_groups(p1)
    res = {}
    for grp in g0:
        d = np.concatenate([(b - a).ravel() for a, b in zip(g0[grp], g1[grp])])
        w0 = np.concatenate([a.ravel() for a in g0[grp]])
        res[f"w_change_{grp}"] = float(np.linalg.norm(d))
        res[f"w_change_rel_{grp}"] = float(np.linalg.norm(d) / np.linalg.norm(w0))
    dR = np.concatenate([b - a for a, b in zip(g0["recurrent"], g1["recurrent"])], axis=1)    # [64, 192]
    sv2 = np.linalg.svd(dR, compute_uv=False) ** 2
    res["w_rec_change_eff_rank"] = float(sv2.sum() ** 2 / (sv2 ** 2).sum())
    return res


# ----------------------------------------------------------------------------------------------- analysis helpers
def participation_ratio(X):
    X = X.reshape(-1, X.shape[-1]).astype(np.float64)
    ev = np.clip(np.linalg.eigvalsh(np.cov(X.T)), 0, None)
    return float(ev.sum() ** 2 / (ev ** 2).sum())


def eig_features(A):
    lam = np.linalg.eigvals(A)
    mod = np.abs(lam)
    rho = float(mod.max())
    slow = mod > SLOW
    osc = slow & (np.abs(lam.imag) > 1e-9)          # complex pairs only (a negative real eigenvalue is not counted)
    freq = np.abs(np.angle(lam[osc])) / (2 * np.pi * DT)
    return dict(rho=rho, n_slow=int(slow.sum()), n_slow_neg_real=int((slow & ~osc & (lam.real < 0)).sum()),
                slow_max_freq_hz=float(freq.max()) if osc.any() else 0.0,
                tau_slowest_s=float(-DT / np.log(rho)) if rho < 1 else float("inf"))


def summarize_ops(ops, J_solver, n, probe_scale):
    A, B, J = ops["A"], ops["B"], ops["J"]
    Bs = B * probe_scale[None, :]
    out = eig_features(A)
    out.update(B_norm=float(np.linalg.norm(Bs)), B_norm_proprio=float(np.linalg.norm(Bs[:, :4])),
               B_norm_target=float(np.linalg.norm(Bs[:, 4:])),
               cl_rho=float(np.max(np.abs(np.linalg.eigvals(J)))),
               cl_rho_solver=float(np.max(np.abs(np.linalg.eigvals(J_solver)))),
               A_vs_solver_maxabs=float(np.max(np.abs(A - J_solver[:n, :n]))))
    return out


# ----------------------------------------------------------------------------------------------- per network (GPU)
class Runner:
    """Jitted 72-trial rollout with the policy params as an argument (one compilation per regime template)."""

    def __init__(self, ctrl):
        import jax
        from rnn_sysid import arm
        self.template = ctrl
        env = ctrl.env

        def run(params, keys, spec):
            c = arm.GRUController(params=params, networks=ctrl.networks, env=env, config=ctrl.config)
            return jax.vmap(arm.make_rollout(c, env, T))(keys, spec)

        self.run = jax.jit(run)
        st0 = env.reset(jax.random.PRNGKey(0))
        info0, data0 = dict(st0.info), st0.data

        def reward_one(x_next, u_body, t_next, tgt):
            info = {**info0, "final_target_xy": tgt, "tg_step": np.int32(TG), "go_step": np.int32(GO),
                    "step_count": t_next - 1}
            data = arm.set_arm_state(data0, x_next, arm.NQ, arm.NV)
            info = env._task.step_info(env, info, data)
            return env._task.reward(env, data, u_body, info)

        # reward of step t: state after the step (x[t+1]), command applied (u_body[t]), step counter t + 1
        self.reward = jax.jit(jax.vmap(lambda x, u, tgt: jax.vmap(reward_one, (0, 0, 0, None))(
            x[1:], u, jax.numpy.arange(1, T + 1, dtype=jax.numpy.int32), tgt)))
        D = float(env._task.center_out_distance)
        self.start = np.asarray(st0.info["start_xy"])
        self.targets = np.stack([self.start + D * np.array([np.cos(a), np.sin(a), 0.0])
                                 for a in np.deg2rad(np.arange(8) * 45.0)])


def network_features(regime, seed, runners, force_noise):
    import jax
    import jax.numpy as jp
    from rnn_sysid import arm, armexp, mn_arm, mn_env
    import exp36_kinematics as kin

    name = run_name(regime, seed)
    run_dir = CKPT / name
    params, networks, env, config = mn_env.load_checkpoint(run_dir, "test_center_out")
    ctrl = arm.GRUController(params=params, networks=networks, env=env, config=config)
    if regime not in runners:
        runners[regime] = Runner(ctrl)
    R = runners[regime]
    n = ctrl.n
    system = armexp.ArmSystem(ctrl=ctrl, env=env)
    t0 = time.time()

    N = 8 + 8 * K
    dirs = np.concatenate([np.arange(8), np.repeat(np.arange(8), K)]).astype(np.int32)
    force = np.concatenate([np.zeros((8, T, 2), np.float32), force_noise], 0)
    keys = jp.broadcast_to(jax.random.PRNGKey(0), (N, 2))
    spec1 = armexp.broadcast_spec(system, T, N, angle_index=dirs, force=force)
    o1 = jax.tree_util.tree_map(np.asarray, R.run(params, keys, spec1))
    # call 2: noisy trials with the observations of trial k+1 of the same direction; deterministic ones with their own
    partner = np.array([8 + d * K + (k + 1) % K for d in range(8) for k in range(K)])
    replay_obs = np.concatenate([o1["obs"][:8], o1["obs"][partner]], 0)
    spec2 = armexp.broadcast_spec(system, T, N, angle_index=dirs, force=force, replay_obs=replay_obs,
                                  use_replay_s=np.ones(N, bool), fb_gain=np.zeros(N, np.float32))
    o2 = jax.tree_util.tree_map(np.asarray, R.run(params, keys, spec2))

    tg = R.targets[dirs]
    rew1 = np.asarray(R.reward(o1["x"], o1["u_body"], tg)).sum(1)
    rew2 = np.asarray(R.reward(o2["x"], o2["u_body"], tg)).sum(1)
    d1 = np.linalg.norm(o1["finger"][:, -1] - tg[:, :2], axis=-1)
    d2 = np.linalg.norm(o2["finger"][:, -1] - tg[:, :2], axis=-1)
    det, noisy = slice(0, 8), slice(8, N)
    res = dict(run=name, regime=regime, seed=seed, n_hidden=n)
    res["replay_self_check_cm"] = float(100 * np.abs(o2["finger"][det] - o1["finger"][det]).max())

    # ---- behaviour (deterministic reaches)
    x = o1["x"][det]
    hand, hand_vel = jax.vmap(jax.vmap(lambda xx: mn_arm.hand(env.arm, xx[:2], xx[2:4])))(jp.asarray(x[:, 1:]))
    u_cl = np.clip(o1["u"][det], float(env.arm.min_act), 1.0)
    z = dict(hand=np.asarray(hand), hand_vel=np.asarray(hand_vel), u_clipped=u_cl, target=R.targets[:, :2],
             start=np.broadcast_to(R.start[:2], (8, 2)), success_radius=float(env._success_radius))
    km = kin.metrics_one(z)
    for k_, v in km.items():
        res[k_] = float(np.nanmean(v))
    res["final_dist_cm"] = float(100 * d1[det].mean())
    res["episode_reward"] = float(rew1[det].mean())
    res["effort"] = float((u_cl ** 2).sum((1, 2)).mean() * DT)
    cc = sum(np.minimum(u_cl[..., a], u_cl[..., b]) for a, b in PAIRS)           # [8, T]
    res["cocontraction_pre_go"] = float(cc[:, GO - 50:GO].mean())
    res["cocontraction_final"] = float(cc[:, -50:].mean())
    end = o1["finger"][noisy, -1].reshape(8, K, 2)
    res["endpoint_spread_noise_cm"] = float(100 * np.sqrt(((end - end.mean(1, keepdims=True)) ** 2).sum(-1).mean()))
    res["final_dist_noise_live_cm"] = float(100 * d1[noisy].mean())

    # ---- feedback reliance
    res["replay_final_dist_cm"] = float(100 * d2[noisy].mean())
    res["replay_d_final_dist_cm"] = float(100 * (d2[noisy] - d1[noisy]).mean())
    res["replay_reward_drop"] = float((rew1[noisy] - rew2[noisy]).mean())
    res["reward_noise_live"] = float(rew1[noisy].mean())
    ct = json.loads((COMMON / f"{name}.json").read_text())
    for k_ in ("push_pre_go_disp_cm", "push_pre_go_du", "push_hold_disp_cm", "push_hold_du"):
        res[k_] = ct[k_]
    res["common_test_episode_reward"] = ct["episode_reward"]
    res["common_test_final_dist_cm"] = float(np.mean(ct["final_dist_cm"]))
    res["common_test_eq_rho"] = {a: ct[f"eq_dir{a}"]["spectral_radius"] for a in EQ_DIRS if f"eq_dir{a}" in ct}

    # ---- activity (deterministic reaches)
    h = o1["h"][det]                                                    # [8, T+1, n]
    res["pr_move"] = participation_ratio(h[:, GO:GO + MOVE_STEPS + 1])
    res["pr_trial"] = participation_ratio(h[:, 1:])
    prep = np.linalg.norm(h[:, TG:GO + 1] - h[:, TG:TG + 1], axis=-1).max(1)
    reach = np.linalg.norm(h[:, GO:GO + MOVE_STEPS + 1] - h[:, GO:GO + 1], axis=-1).max(1)
    res["prep_size"], res["reach_size"] = float(prep.mean()), float(reach.mean())
    res["prep_ratio"] = float((prep / reach).mean())
    res["mean_abs_h"] = float(np.abs(h[:, 1:]).mean())
    res["mean_abs_dh"] = float(np.abs(np.diff(h, axis=1)).mean())

    # ---- local dynamics at the final hold and the pre-go hold
    for phase, t_idx, hold_t0 in (("final", T, armexp.HOLD_T0), ("prego", GO, PREGO_T0)):
        per_dir = []
        saved = armexp.HOLD_T0
        armexp.HOLD_T0 = hold_t0
        try:
            for a in EQ_DIRS:
                y0 = np.concatenate([o1["h"][a, t_idx], o1["x"][a, t_idx]])
                y, resid, J = armexp.solve_equilibrium(system, y0, angle_index=a)
                if not (np.isfinite(resid) and resid < 1e-5):
                    per_dir.append(dict(residual=float(resid)))
                    continue
                ops = armexp.local_operators(system, y, angle_index=a)
                f = summarize_ops(ops, J, n, arm.PROBE_SCALE)
                f.update(residual=float(resid), dist_from_start_h=float(np.linalg.norm(y[:n] - y0[:n])),
                         dist_from_start_x=float(np.linalg.norm(y[n:] - y0[n:])))
                per_dir.append(f)
        finally:
            armexp.HOLD_T0 = saved
        res[f"eq_{phase}"] = {str(a): f for a, f in zip(EQ_DIRS, per_dir)}
        for k_ in ("rho", "n_slow", "n_slow_neg_real", "slow_max_freq_hz", "tau_slowest_s", "B_norm", "B_norm_proprio", "B_norm_target",
                   "cl_rho"):
            vals = [f[k_] for f in per_dir if k_ in f]
            res[f"{phase}_{k_}"] = float(np.mean(vals)) if vals else float("nan")

    # ---- second route: A, B at the visited states (no equilibrium solve), all 8 deterministic reaches: the step from
    # h[t] with the observation of step t, t = T - 1 (last step, final hold) and t = GO - 1 (last step before go)
    fj = jax.jit(jax.vmap(lambda hh, oo: arm.controller_jacobians(ctrl, hh, oo)))
    for phase, t in (("final", T - 1), ("prego", GO - 1)):
        As, Bs = (np.asarray(v, np.float64) for v in fj(jp.asarray(o1["h"][det, t]), jp.asarray(o1["obs"][det, t])))
        ef = [eig_features(Ai) for Ai in As]
        res[f"visited_{phase}_rho"] = float(np.mean([e["rho"] for e in ef]))
        res[f"visited_{phase}_n_slow"] = float(np.mean([e["n_slow"] for e in ef]))
        res[f"visited_{phase}_slow_max_freq_hz"] = float(np.mean([e["slow_max_freq_hz"] for e in ef]))
        res[f"visited_{phase}_B_norm"] = float(np.mean([np.linalg.norm(Bi * arm.PROBE_SCALE[None, :]) for Bi in Bs]))

    # ---- weights
    res.update(weight_features(run_dir))
    res["time_s"] = time.time() - t0
    return res


def main_run(regimes, seeds):
    import jax
    from rnn_sysid import arm  # noqa: F401  (sets matmul precision "highest")
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(NOISE_SEED)
    force_noise = (FORCE_SD * rng.standard_normal((8 * K, T, 2))).astype(np.float32)
    print(json.dumps(dict(stage="run", regimes=regimes, seeds=seeds, T=T, TG=TG, GO=GO, MOVE_STEPS=MOVE_STEPS, K=K,
                          FORCE_SD_N=FORCE_SD, NOISE_SEED=NOISE_SEED, EQ_DIRS=EQ_DIRS, PREGO_T0=PREGO_T0, SLOW=SLOW,
                          jax=jax.__version__, devices=[str(d) for d in jax.devices()], python=platform.python_version(),
                          host=platform.node(), matmul_precision=str(jax.config.jax_default_matmul_precision))),
          flush=True)
    _, flat = weight_groups(load_pickle(CKPT / run_name(regimes[0], seeds[0]) / "params_final.pkl")[1])
    print("policy params:", {k: v.shape for k, v in flat.items()}, flush=True)
    runners = {}
    t_all = time.time()
    for regime in regimes:
        for seed in seeds:
            res = network_features(regime, seed, runners, force_noise)
            (OUT / f"{res['run']}.json").write_text(json.dumps(res, indent=1))
            print(f"{res['run']}: {res['time_s']:.0f} s | self-check {res['replay_self_check_cm']:.2e} cm | reward "
                  f"{res['episode_reward']:.2f} (common test {res['common_test_episode_reward']:.2f}) | final dist "
                  f"{res['final_dist_cm']:.3f} cm ({res['common_test_final_dist_cm']:.3f}) | PR {res['pr_move']:.2f} | "
                  f"final rho {res['final_rho']:.3f} n_slow {res['final_n_slow']:.1f} | prego rho "
                  f"{res['prego_rho']:.3f} | eq resid "
                  f"{[f.get('residual') for f in res['eq_final'].values()]} {[f.get('residual') for f in res['eq_prego'].values()]}"
                  f" | cl rho {res['final_cl_rho']:.4f} vs common test {res['common_test_eq_rho']} | replay d dist "
                  f"{res['replay_d_final_dist_cm']:.2f} cm, reward drop {res['replay_reward_drop']:.1f} | live noise "
                  f"spread {res['endpoint_spread_noise_cm']:.2f} cm | w change rec {res['w_change_recurrent']:.2f}",
                  flush=True)
    print(f"run done in {time.time() - t_all:.0f} s", flush=True)


# ----------------------------------------------------------------------------------------------- collect (CPU)
def verify_kinematics(rows):
    """Second route: the behaviour features recomputed with `exp36_kinematics.metrics_one` from the saved kinematics
    rollouts (results/motornet/exp36_kinematics/<run>.npz, written by a separate rollout loop). RL `base` seeds whose
    final weights are byte-identical to the `_entf1e-3_ci` run are matched to that run's file."""
    import exp36_kinematics as kin
    kdir = ROOT / "results/motornet/exp36_kinematics"
    keys = ("peak_speed_cm_s", "path_ratio", "max_perp_dev_cm", "end_dist_cm", "u_pre_go", "u_final")
    worst, n = {k: 0.0 for k in keys + ("effort", "cocontraction_final")}, 0
    for r in rows:
        f = kdir / f"{r['run']}.npz"
        if not f.exists():
            alt = kdir / f"{r['run']}_entf1e-3_ci.npz"
            ci = CKPT / f"{r['run']}_entf1e-3_ci" / "params_final.pkl"
            same = ci.exists() and (CKPT / r["run"] / "params_final.pkl").read_bytes() == ci.read_bytes()
            if not (alt.exists() and same):
                continue
            f = alt
        z = dict(np.load(f))
        m = kin.metrics_one(z)
        for k in keys:
            worst[k] = max(worst[k], abs(float(np.nanmean(m[k])) - r[k]) / max(abs(r[k]), 1e-9))
        u = z["u_clipped"]
        worst["effort"] = max(worst["effort"], abs(float((u ** 2).sum((1, 2)).mean() * DT) - r["effort"]) / r["effort"])
        cc = sum(np.minimum(u[..., a], u[..., b]) for a, b in PAIRS)[:, -50:].mean()
        worst["cocontraction_final"] = max(worst["cocontraction_final"],
                                           abs(float(cc) - r["cocontraction_final"]) / r["cocontraction_final"])
        n += 1
    out = dict(n_networks=n, max_relative_difference=worst)
    (OUT / "verify_kinematics.json").write_text(json.dumps(out, indent=1))
    print("verification against saved kinematics rollouts:", out)


def main_collect():
    rows = []
    for regime in REGIMES:
        for seed in range(16):
            p = OUT / f"{run_name(regime, seed)}.json"
            if p.exists():
                rows.append({**json.loads(p.read_text()), "regime": regime})   # set name, e.g. varbody-u300
    scalar = [k for k, v in rows[0].items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    import csv
    with open(OUT / "features.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "regime"] + scalar)
        for r in rows:
            w.writerow([r["run"], r["regime"]] + [r.get(k, float("nan")) for k in scalar])
    print(f"features.csv: {len(rows)} networks, {len(scalar)} columns")

    verify_kinematics(rows)

    # weights across networks of the same seed
    def delta(regime, seed):
        d = CKPT / run_name(regime, seed)
        g0, f0 = weight_groups(load_pickle(d / "params_init.pkl")[1])
        g1, _ = weight_groups(load_pickle(d / "params_final.pkl")[1])
        return f0, {grp: np.concatenate([(b - a).ravel() for a, b in zip(g0[grp], g1[grp])]) for grp in g0}

    cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    comparisons = [("base", "base-sl"), ("varbody-u300", "varbody-sl"), ("base", "base-noise-sl"),
                   ("base-sl", "base-noise-sl"), ("base-sl", "varbody-sl"), ("base", "varbody-u300")]
    out = {"init_max_abs_diff": {}, "cosine": {f"{a}|{b}": {} for a, b in comparisons}}
    cache = {}
    for seed in range(16):
        for regime in REGIMES:
            cache[(regime, seed)] = delta(regime, seed)
        f_ref = cache[("base-sl", seed)][0]
        out["init_max_abs_diff"][seed] = {
            r: float(max(np.abs(cache[(r, seed)][0][k] - f_ref[k]).max() for k in f_ref)) for r in REGIMES}
        for a, b in comparisons:
            da, db = cache[(a, seed)][1], cache[(b, seed)][1]
            entry = {grp: cos(da[grp], db[grp]) for grp in da}
            entry["all"] = cos(np.concatenate([da[g] for g in da]), np.concatenate([db[g] for g in db]))
            out["cosine"][f"{a}|{b}"][seed] = entry
        cache = {}
    # reference: cosine between changes of two different seeds of the same set is not meaningful (different starts),
    # so no reference of that kind is given
    (OUT / "weights_pairs.json").write_text(json.dumps(out, indent=1))
    print("max |init difference| per seed (vs base-sl):",
          {s: max(v.values()) for s, v in out["init_max_abs_diff"].items()})
    for c, d in out["cosine"].items():
        print(c, "cos(all) median", np.median([v["all"] for v in d.values()]).round(3),
              "range", np.round([min(v["all"] for v in d.values()), max(v["all"] for v in d.values())], 3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "collect"])
    ap.add_argument("--regimes", default=",".join(REGIMES))
    ap.add_argument("--seeds", default=",".join(map(str, range(16))))
    ap.add_argument("--tag", default="", help="run tag after the seed, run stage only (additional sets)")
    a = ap.parse_args()
    TAG = a.tag
    if a.stage == "run":
        main_run(a.regimes.split(","), [int(s) for s in a.seeds.split(",")])
    else:
        main_collect()
