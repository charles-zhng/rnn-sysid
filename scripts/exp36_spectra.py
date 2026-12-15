"""exp_36: Jacobian spectra, fixed points and Lyapunov exponents of the trained GRU-64 networks of both tasks,
following Codol et al. (bioRxiv 10.1101/2024.10.04.616712 v3, Methods "Fixed-point analysis") where its text allows.
Exploratory: nothing here tests a prediction. No training.

Map: h[t+1] = F(h[t], s[t]) is the network's recurrence (GRU; s = the raw observation, normalized inside F as in
training). u[t] = sigmoid(mean head(h[t+1])) is the deterministic muscle command. One step = 10 ms.

Reaches (deterministic policy, nominal arm, no force):
  task 1 (center_out)  `test_center_out`, the 8 canonical directions (target at step 50, go cue at step 100), as
                       scripts/exp36_common_test.py; T = 300 steps, also rolled on to T_LONG = 800
  task 2 (codol)       8 centre-out reaches of 10 cm from the central posture (scripts/codol_measure.py "co" trials;
                       go cue at step 20, hold of 800 ms ends the episode near step 120, network and arm keep running);
                       T = 500 steps, also rolled on to T_LONG = 1000

Quantities per network:
  jac_traj   eigenvalues of A[t] = dF/dh at (h[t], s[t]) for every step t < T of the 8 reaches: largest modulus per
             step (median over steps and reaches) and fraction of the 64 moduli above 0.9 (mean over steps, reaches)
  fixed pts  for each reach and each time point t in FP_T (every 5th step; task 1: 0-295, task 2: 0-145, covering
             the reach and its hold), input clamped at s[t], starts h[t] and 64 perturbed starts h[t] + 0.05 N(0, I);
             Adam (lr 1e-3, at most 80,000 iterations) on q = 0.5 |h - F(h, s[t])|^2 until every start of that
             (reach, t) has q < 1e-6 (paper's criterion). Then 20 Newton steps from each Adam point ("refined").
             jac_fp: eigenvalues of dF/dh at the unperturbed Adam fixed point (largest modulus, fraction > 0.9).
             spread: median distance of the 64 perturbed fixed points from the unperturbed one, divided by the
             median distance of the 64 perturbed starts from h[t] (0 = all starts end at one point, "overlapping";
             1 = the starts' spread is kept, "isometric"; > 1 = spread grows). Median over (reach, t).
             n_distinct: number of distinct refined fixed points among the 65 (greedy clusters of radius 1e-3).
  le_fp      the paper's Lyapunov exponents: from the unperturbed fixed point of each (reach, t), 10 starts
             perturbed by 0.05 N(0, I), 100 steps of F with the input clamped at s[t], QR method; spectrum averaged
             over the 10 starts; largest exponent per (reach, t), median over (reach, t)
  le_drive   (a) the network alone driven by the inputs it received on its own reaches: h[t+1] = F(h[t], s[t]) with
             the recorded s[t], from h[0] = 0, QR method over steps 0..T (and 0..T_LONG); full 64-spectrum; mean over
             the 8 reaches. Check: two-trajectory estimate of the largest exponent (separation 1e-6 renormalized
             every step).
  le_cl      (b) the closed loop of network and arm: y = (h, joint angles, joint velocities, muscle activations),
             74 numbers; y[t+1] = (F(h, s(x, info[t])), arm step under u), info[t] (target, go cue, step) taken from
             the recorded reach; QR with autodiff Jacobians, which differentiate the branch taken at each step
             (muscle activation/deactivation switch, joint limits, activation clipped at 0 or 1); 74-spectrum.
             Check: two-trajectory estimate (nonlinear map only).
All exponents are per step (10 ms), natural log; multiply by 100 for per second.

    python scripts/exp36_spectra.py run --task center_out --cells base,base-sl --seeds 0 [--x64] [--tag TAG]
    python scripts/exp36_spectra.py collect [--suffix __f64]      (summary.json over the float64 runs)
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "results/motornet/exp36_spectra"
TASKS = {
    "center_out": dict(ckpt=ROOT / "checkpoints/motornet/2link_muscle_mn/train_center_out",
                       cells=["base", "varbody-u300", "base-sl", "varbody-sl", "base-noise-sl"],
                       T=300, T_LONG=800, FP_T=list(range(0, 300, 5))),
    "codol": dict(ckpt=ROOT / "checkpoints/motornet/2link_muscle_mn/codol_reach",
                  cells=["codol-sl", "codol-cn0.2-sl", "codol-cn0.4-sl", "codol-cn0.7-sl", "codol",
                         "codol-pinit-sl", "codol-cn0.2-pinit-sl", "codol-cn0.4-pinit-sl", "codol-cn0.7-pinit-sl",
                         "codol-pinit"],
                  T=500, T_LONG=1000, FP_T=list(range(0, 150, 5))),
}
N_PERT, SIGMA = 64, 0.05            # perturbed fixed-point starts per (reach, t) and their SD (paper)
LR, MAX_IT, TOL_Q = 1e-3, 80_000, 1e-6
N_NEWTON, TOL_Q_REFINED, R_UNIQUE = 20, 1e-10, 1e-3
N_LE_FP, LE_FP_STEPS = 10, 100      # paper: 10 perturbed starts, 100 steps
SLOW = 0.9
PERT_SEED = 0                       # offset of the random perturbations (--pert-seed; rerun check)


def run_name(cell, seed):
    from rnn_sysid.arm import REGIME_TAGS      # set name -> (regime, run tag), e.g. varbody-u300
    if cell in REGIME_TAGS:
        r, tag = REGIME_TAGS[cell]
        return f"2link_muscle_mn__gru64__{r}__s{seed}{tag}"
    return f"2link_muscle_mn__gru64__{cell}__s{seed}"


def parse_seeds(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


class Model:
    """Network, env and jitted pieces for one cell (params passed as arguments)."""

    def __init__(self, task, env, nets, dtype):
        import jax
        import jax.numpy as jp
        from rnn_sysid import mn_arm, stability as S
        self.task, self.env, self.nets, self.dtype = task, env, nets, dtype
        n = self.n = int(nets.rnn_hidden_size)
        apply, dist = nets.policy_network.apply, nets.parametric_action_distribution
        obs_fn = (lambda data, info: env._obs(data, info)["state"]) if task == "codol" else \
            (lambda data, info: env._task.get_obs(env, data, info)["state"])

        def F(params, h, s):
            return apply(params[0], params[1], {"state": s}, h)[1]

        def rollout(params, st0, T):
            def step(carry, _):
                s, h = carry
                obs = s.obs["state"]
                logits, h2 = apply(params[0], params[1], {"state": obs}, h)
                s2 = env.step(s, dist.mode(logits))
                # under float64 MTA's task returns some metrics in float32 (or the reverse): keep the carry's dtypes
                s2 = jax.tree_util.tree_map(lambda new, old: new.astype(old.dtype), s2, s)
                return (s2, h2), (h, obs, s.data, s.info, obs_fn(s.data, s.info))
            _, (h, obs, data, info, obs_re) = jax.lax.scan(step, (st0, jp.zeros(n, dtype)), None, length=T)
            return dict(h=h, obs=obs, data=data, info=info, obs_re=obs_re)

        self.rollout = jax.jit(jax.vmap(rollout, in_axes=(None, 0, None)), static_argnums=2)
        self.jac_h = jax.jit(jax.vmap(jax.jacfwd(F, argnums=1), in_axes=(None, 0, 0)))

        def le_drive(params, obs):
            f = lambda h, s: F(params, h, s)
            logs, hs = S.qr_lyapunov_logs(f, jp.zeros(n, dtype), obs)
            g = S.two_trajectory_largest(f, jp.zeros(n, dtype), obs, eps=1e-6)
            return logs, hs, g

        self.le_drive = jax.jit(jax.vmap(le_drive, in_axes=(None, 0)))

        def f_cl(params, y, inp):
            data, info = inp
            data = data.replace(qpos=y[n:n + 2], qvel=y[n + 2:n + 4], act=y[n + 4:])
            logits, h2 = apply(params[0], params[1], {"state": obs_fn(data, info)}, y[:n])
            a = mn_arm.step(env.arm, data.arm, dist.mode(logits), jp.zeros(2, dtype))
            return jp.concatenate([h2, a.q, a.qd, a.act])

        def le_cl(params, data, info):
            d0 = jax.tree_util.tree_map(lambda a: a[0], data)
            y0 = jp.concatenate([jp.zeros(n, dtype), d0.qpos, d0.qvel, d0.act])
            f = lambda y, inp: f_cl(params, y, inp)
            logs, ys = S.qr_lyapunov_logs(f, y0, (data, info))
            g = S.two_trajectory_largest(f, y0, (data, info), eps=1e-6)
            return logs, ys, g

        self.le_cl = jax.jit(jax.vmap(le_cl, in_axes=(None, 0, 0)))

        def fps(params, h0, s, group, n_groups):
            f = lambda h, x: F(params, h, x)
            h, q, iters = S.find_fixed_points(f, h0, s, group, n_groups, lr=LR, max_iters=MAX_IT, tol_q=TOL_Q)
            hr, qr = S.newton_refine(f, h, s, n_iter=N_NEWTON)
            return h, q, iters, hr, qr

        self.fps = jax.jit(fps, static_argnums=4)

        def le_fp(params, hstar, s, key):
            f = lambda h, x: F(params, h, x)
            h0 = hstar + SIGMA * jax.random.normal(key, (N_LE_FP, n), dtype)
            inp = jp.broadcast_to(s, (LE_FP_STEPS,) + s.shape)
            logs = jax.vmap(lambda x0: S.qr_lyapunov_logs(f, x0, inp)[0])(h0)       # [10, 100, n]
            return logs.mean(1).mean(0)                                                 # spectrum, mean over starts

        self.le_fp = jax.jit(jax.vmap(le_fp, in_axes=(None, 0, 0, 0)))


def start_states(task, env, dtype):
    """Initial env states of the 8 test reaches (batched pytree)."""
    import jax
    import jax.numpy as jp
    from rnn_sysid import mn_arm
    angles = np.deg2rad(np.arange(8) * 45.0)
    if task == "center_out":
        D = float(env._task.center_out_distance)

        def make(angle):
            st = env.reset(jax.random.PRNGKey(0))
            tgt = st.info["start_xy"] + D * jp.array([jp.cos(angle), jp.sin(angle), 0.0])
            return st.replace(info={**st.info, "final_target_xy": tgt})
        sts = jax.vmap(make)(jp.asarray(angles))
    else:
        import codol_measure as cm

        def make(target):
            st = env.reset(jax.random.PRNGKey(0))
            s = mn_arm.rest_state(env.arm, jp.asarray(cm.Q_CENTER))
            data = st.data.replace(qpos=s.q, qvel=s.qd, act=s.act)
            info = {**st.info, "start_xy": env.hand_xy(data), "target_xy": target}
            return st.replace(data=data, info=info, obs=env._obs(data, info))
        c = make(jp.zeros(2)).info["start_xy"]
        sts = jax.vmap(make)(jp.asarray(np.asarray(c)[None] + cm.CO_DIST * cm.push_dirs()))
    cast = lambda t: jax.tree_util.tree_map(lambda a: a.astype(dtype) if jp.issubdtype(a.dtype, jp.floating) else a, t)
    return sts.replace(data=cast(sts.data), obs=cast(sts.obs))      # info, metrics, reward keep the env's dtypes


def eig_summary(J):
    """J [..., n, n] -> (largest modulus [...], fraction of moduli > SLOW [...], moduli [..., n])."""
    m = np.abs(np.linalg.eigvals(np.asarray(J, np.float64)))
    return m.max(-1), (m > SLOW).mean(-1), np.sort(m, -1)[..., ::-1]


def n_clusters(X, r):
    """Greedy count of clusters of radius r among the rows of X."""
    left, k = np.asarray(X), 0
    while len(left):
        k += 1
        left = left[np.linalg.norm(left - left[0], axis=1) > r]
    return k


def network(task, cell, seed, models, dtype, out_dir):
    import jax
    import jax.numpy as jp
    from rnn_sysid import mn_env
    cfg = TASKS[task]
    name = run_name(cell, seed)
    t0 = time.time()
    (norm, pol, _), nets, env, _ = mn_env.load_checkpoint(cfg["ckpt"] / name)
    cast = lambda t: jax.tree_util.tree_map(
        lambda a: jp.asarray(a, dtype) if jp.issubdtype(jp.asarray(a).dtype, jp.floating) else a, t)
    params = (cast(norm), cast(pol))
    if cell not in models:
        models[cell] = Model(task, env, nets, dtype)
    M = models[cell]
    T, TL = cfg["T"], cfg["T_LONG"]
    st0 = start_states(task, env, dtype)
    ro = M.rollout(params, st0, TL)
    ro_np = {k: np.asarray(ro[k]) for k in ("h", "obs", "obs_re")}
    res = dict(run=name, task=task, cell=cell, seed=seed, dtype=str(np.dtype(dtype)), T=T, T_LONG=TL,
               check_obs_fn_max_abs=float(np.abs(ro_np["obs"] - ro_np["obs_re"]).max()))
    rep = np.asarray(M.rollout(params, st0, TL)["h"])
    res["check_repeat_rollout_max_abs"] = float(np.abs(rep - ro_np["h"]).max())
    timing = {"rollout": time.time() - t0}

    # --- Jacobians along the reaches (steps 0..T-1)
    t1 = time.time()
    H, OBS = ro["h"][:, :T], ro["obs"][:, :T]
    J = M.jac_h(params, H.reshape(-1, M.n), OBS.reshape(-1, OBS.shape[-1]))
    rho, frac, mods = eig_summary(J)
    rho, frac = rho.reshape(8, T), frac.reshape(8, T)
    res.update(jac_traj_rho_median=float(np.median(rho)), jac_traj_frac09=float(frac.mean()),
               jac_traj_rho_max=float(rho.max()))
    timing["jac_traj"] = time.time() - t1

    # --- Lyapunov exponents: network alone driven by its recorded inputs; closed loop with the arm
    t1 = time.time()
    logs_d, hs_d, g_d = (np.asarray(a, np.float64) for a in M.le_drive(params, ro["obs"]))
    res["check_drive_orbit_max_abs"] = float(np.abs(hs_d[:, :TL] - ro_np["h"]).max())
    logs_c, ys_c, g_c = (np.asarray(a, np.float64) for a in M.le_cl(params, ro["data"], ro["info"]))
    res["check_cl_orbit_max_abs"] = float(np.abs(ys_c[:, :TL, :M.n] - ro_np["h"]).max())
    for key, logs, g in (("drive", logs_d, g_d), ("cl", logs_c, g_c)):
        for lab, a, b in (("", 0, T), ("_long", 0, TL), ("_late", T // 2, T)):
            spec = np.sort(logs[:, a:b].mean(1), -1)[:, ::-1]            # [8 reaches, n]
            res[f"le_{key}{lab}_max"] = float(spec[:, 0].mean())
            res[f"le_{key}{lab}_max_per_reach"] = spec[:, 0].tolist()
            res[f"le_{key}{lab}_2traj_max"] = float(g[:, a:b].mean())
            res[f"le_{key}{lab}_n_pos"] = float((spec > 0).sum(1).mean())
            if lab == "":
                res[f"le_{key}_spectrum"] = spec.mean(0).tolist()
    timing["le"] = time.time() - t1

    # --- fixed points with the input clamped at s[t]
    t1 = time.time()
    fp_t = np.asarray(cfg["FP_T"])
    G = 8 * len(fp_t)
    h_t = ro_np["h"][:, fp_t].reshape(G, M.n)                             # group g = reach * len(fp_t) + k
    s_t = ro_np["obs"][:, fp_t].reshape(G, -1)
    noise = SIGMA * np.random.default_rng(seed + 1000 + 7919 * PERT_SEED).standard_normal((G, N_PERT, M.n))
    starts = np.concatenate([h_t[:, None], h_t[:, None] + noise], 1)        # [G, 65, n], index 0 unperturbed
    B = G * (N_PERT + 1)
    group = np.repeat(np.arange(G), N_PERT + 1)
    h, q, iters, hr, qr = M.fps(params, jp.asarray(starts.reshape(B, M.n), dtype),
                                jp.asarray(np.repeat(s_t, N_PERT + 1, 0), dtype), jp.asarray(group), G)
    h, q, hr, qr = (np.asarray(a, np.float64).reshape(G, N_PERT + 1, *np.shape(a)[1:]) for a in (h, q, hr, qr))
    iters = np.asarray(iters)
    conv, conv_r = q < TOL_Q, qr < TOL_Q_REFINED
    d_start = np.linalg.norm(noise, axis=-1)                                # [G, 64]
    spread, spread_r, ndist = [], [], []
    for g in range(G):
        ok = conv[g, 1:] & conv[g, 0]
        if ok.sum() >= 8:
            spread.append(np.median(np.linalg.norm(h[g, 1:][ok] - h[g, 0], axis=-1)) / np.median(d_start[g][ok]))
        ok = conv_r[g, 1:] & conv_r[g, 0]
        if ok.sum() >= 8:
            spread_r.append(np.median(np.linalg.norm(hr[g, 1:][ok] - hr[g, 0], axis=-1)) / np.median(d_start[g][ok]))
            ndist.append(n_clusters(hr[g][conv_r[g]], R_UNIQUE))
    res.update(fp_conv_frac=float(conv.mean()), fp_conv_frac_unperturbed=float(conv[:, 0].mean()),
               fp_groups_hit_max_iters=int((iters >= MAX_IT).sum()), fp_iters_median=float(np.median(iters)),
               fp_iters_max=int(iters.max()), fp_refined_conv_frac=float(conv_r.mean()),
               fp_refined_move_median=float(np.median(np.linalg.norm(hr - h, axis=-1))),
               fp_dist_from_h_t_median=float(np.median(np.linalg.norm(h[:, 0] - h_t, axis=-1))),
               fp_spread_median=float(np.median(spread)) if spread else float("nan"),
               fp_spread_refined_median=float(np.median(spread_r)) if spread_r else float("nan"),
               fp_n_distinct_refined_median=float(np.median(ndist)) if ndist else float("nan"),
               fp_n_distinct_refined_mean=float(np.mean(ndist)) if ndist else float("nan"),
               fp_n_groups_spread=len(spread), fp_n_groups_spread_refined=len(spread_r))
    timing["fixed_points"] = time.time() - t1

    # Jacobian at the unperturbed fixed points (Adam point) and the paper's Lyapunov exponents there
    t1 = time.time()
    okg = conv[:, 0]
    Jfp = M.jac_h(params, jp.asarray(h[okg, 0], dtype), jp.asarray(s_t[okg], dtype))
    rho_fp, frac_fp, mods_fp = eig_summary(Jfp)
    res.update(jac_fp_rho_median=float(np.median(rho_fp)), jac_fp_frac09=float(frac_fp.mean()),
               jac_fp_rho_max=float(rho_fp.max()), jac_fp_n=int(okg.sum()))
    keys = jax.random.split(jax.random.PRNGKey(seed + 2000 + 7919 * PERT_SEED), int(okg.sum()))
    spec_fp = np.asarray(M.le_fp(params, jp.asarray(h[okg, 0], dtype), jp.asarray(s_t[okg], dtype), keys),
                         np.float64)
    spec_fp = np.sort(spec_fp, -1)[:, ::-1]
    res.update(le_fp_max_median=float(np.median(spec_fp[:, 0])), le_fp_max_mean=float(spec_fp[:, 0].mean()),
               le_fp_spectrum=np.median(spec_fp, 0).tolist())
    timing["fp_jac_le"] = time.time() - t1
    res["timing_s"] = timing
    res["time_s"] = time.time() - t0

    tag = ("" if np.dtype(dtype) == np.float32 else "__f64") + (f"__p{PERT_SEED}" if PERT_SEED else "")
    np.savez_compressed(out_dir / f"{name}{tag}.npz", jac_traj_rho=rho.astype(np.float32),
                        jac_traj_frac09=frac.astype(np.float32), jac_traj_mod_mean=mods.reshape(8, T, -1).mean(1),
                        fp_t=fp_t, fp_ok=okg, jac_fp_rho=rho_fp, jac_fp_mods=mods_fp, le_fp_spectra=spec_fp,
                        fp_q=q.astype(np.float32), fp_q_refined=qr.astype(np.float32), fp_iters=iters,
                        le_drive_logs_mean=logs_d.mean(0), le_cl_logs_mean=logs_c.mean(0))
    (out_dir / f"{name}{tag}.json").write_text(json.dumps(res, indent=1))
    return res


def run(a):
    global PERT_SEED
    PERT_SEED = a.pert_seed
    import jax
    if a.x64:
        jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_default_matmul_precision", "highest")
    import jax.numpy as jp
    dtype = jp.float64 if a.x64 else jp.float32
    out_dir = Path(a.out) / a.task
    out_dir.mkdir(parents=True, exist_ok=True)
    cells = a.cells.split(",") if a.cells else TASKS[a.task]["cells"]
    seeds = parse_seeds(a.seeds)
    print(json.dumps(dict(stage="exp36_spectra", task=a.task, cells=cells, seeds=seeds, x64=a.x64,
                          pert_seed=a.pert_seed,
                          out=str(out_dir), **{k: v for k, v in TASKS[a.task].items() if k not in ("ckpt", "cells")},
                          N_PERT=N_PERT, SIGMA=SIGMA, LR=LR, MAX_IT=MAX_IT, TOL_Q=TOL_Q, N_NEWTON=N_NEWTON,
                          TOL_Q_REFINED=TOL_Q_REFINED, R_UNIQUE=R_UNIQUE, N_LE_FP=N_LE_FP, LE_FP_STEPS=LE_FP_STEPS,
                          jax=jax.__version__, devices=[str(d) for d in jax.devices()],
                          python=platform.python_version(), host=platform.node(),
                          matmul_precision=str(jax.config.jax_default_matmul_precision),
                          slurm_job=os.environ.get("SLURM_JOB_ID"))), flush=True)
    models, t_all = {}, time.time()
    for cell in cells:
        for seed in seeds:
            r = network(a.task, cell, seed, models, dtype, out_dir)
            print(f"{r['run']} [{r['dtype']}] {r['time_s']:.0f} s {json.dumps({k: round(v, 1) for k, v in r['timing_s'].items()})}"
                  f" | checks obs {r['check_obs_fn_max_abs']:.1e} rep {r['check_repeat_rollout_max_abs']:.1e} "
                  f"orbit drive {r['check_drive_orbit_max_abs']:.1e} cl {r['check_cl_orbit_max_abs']:.1e}"
                  f" | jac traj rho {r['jac_traj_rho_median']:.4f} frac09 {r['jac_traj_frac09']:.3f}"
                  f" | fp rho {r['jac_fp_rho_median']:.4f} frac09 {r['jac_fp_frac09']:.3f} conv {r['fp_conv_frac']:.3f}"
                  f" iters med {r['fp_iters_median']:.0f} max {r['fp_iters_max']} spread {r['fp_spread_median']:.3f}"
                  f" refined {r['fp_spread_refined_median']:.3f} (conv {r['fp_refined_conv_frac']:.3f}) n_distinct "
                  f"{r['fp_n_distinct_refined_median']:.1f}"
                  f" | LE/step drive {r['le_drive_max']:+.4f} (2traj {r['le_drive_2traj_max']:+.4f}, long "
                  f"{r['le_drive_long_max']:+.4f}, late {r['le_drive_late_max']:+.4f})"
                  f" cl {r['le_cl_max']:+.4f} (2traj {r['le_cl_2traj_max']:+.4f}, long {r['le_cl_long_max']:+.4f},"
                  f" late {r['le_cl_late_max']:+.4f}) fp {r['le_fp_max_median']:+.4f}", flush=True)
    print(f"done in {time.time() - t_all:.0f} s", flush=True)


SUMMARY_KEYS = ["le_drive_max", "le_cl_max", "le_fp_max_median", "jac_traj_rho_median", "jac_traj_frac09",
                "jac_fp_rho_median", "jac_fp_frac09", "fp_spread_median", "fp_spread_refined_median",
                "fp_n_distinct_refined_median", "fp_conv_frac", "le_drive_long_max", "le_cl_long_max",
                "le_drive_2traj_max", "le_cl_2traj_max", "le_drive_n_pos", "le_cl_n_pos"]


def collect(a):
    out = {}
    for task, cfg in TASKS.items():
        out[task] = {}
        for cell in cfg["cells"]:
            rows = []
            for seed in range(16):
                p = Path(a.out) / task / f"{run_name(cell, seed)}{a.suffix}.json"
                if p.exists():
                    rows.append(json.loads(p.read_text()))
            if not rows:
                continue
            d = {"n": len(rows), "seeds": [r["seed"] for r in rows]}
            for k in SUMMARY_KEYS:
                v = np.array([r[k] for r in rows], float)
                d[k] = dict(median=float(np.nanmedian(v)), q25=float(np.nanpercentile(v, 25)),
                            q75=float(np.nanpercentile(v, 75)), min=float(np.nanmin(v)), max=float(np.nanmax(v)),
                            values=v.tolist())
            out[task][cell] = d
    out["files"] = f"<task>/<run>{a.suffix}.json"
    out["units"] = "Lyapunov exponents per step of 10 ms (natural log); x100 for per second"
    path = Path(a.out) / "summary.json"
    path.write_text(json.dumps(out, indent=1))
    for task in TASKS:
        for cell, d in out[task].items():
            print(f"{task:10s} {cell:22s} n={d['n']:2d} " + " ".join(
                f"{k}={d[k]['median']:.4f}[{d[k]['q25']:.4f},{d[k]['q75']:.4f}]" for k in SUMMARY_KEYS[:9]))
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--task", required=True, choices=list(TASKS))
    r.add_argument("--cells", default="")
    r.add_argument("--seeds", default="0-15")
    r.add_argument("--x64", action="store_true")
    r.add_argument("--pert-seed", type=int, default=0)
    r.add_argument("--out", default=str(OUT))
    c = sub.add_parser("collect")
    c.add_argument("--out", default=str(OUT))
    c.add_argument("--suffix", default="__f64", help="file suffix of the runs to collect (float64 runs: __f64)")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else collect(a)


if __name__ == "__main__":
    main()
