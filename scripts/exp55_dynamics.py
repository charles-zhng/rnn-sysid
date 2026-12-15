"""exp_55 dynamics: hold fixed points and closed-loop Lyapunov exponents of the round-5 networks (6 groups x 8
networks: SL / RL at 0, 10, 30 ms sensory delay). Exploratory (collaborator's question: do the 30 ms supervised networks
shift toward the RL range?); nothing here tests a prediction. Float64 throughout.

Closed loop: rnn_sysid.closed_loop.ClosedLoop (GRU + arm + muscles + delay buffer of the last d mechanical states;
arm Jacobian by central differences). Trials, shared by all networks, starts and targets read from the round's
recordings (results/motornet/exp55/r2/d<d>/<run>.npz, identical across networks):
    co    the 8 centre-out reaches (10 cm from the central posture)
    rand  the first N_RAND of the 256 evaluation reaches
Per trial:
    rollout       closed loop from z[0] for T_LE steps; check: h against the recording (first 150 steps, float32)
    fixed point   Newton (40 steps) on the constant-buffer map from the state at step T_LE; residual |y - g(y)|_inf;
                  A = dF/dh at (h*, obs(x*)) (network recurrence alone) and J = df/dz at z* (dim 74 + 4d), eigenvalues;
                  J also with the arm Jacobian taken on the all-rise / all-decay activation branch (u = act +- 1e-9,
                  autodiff), since the activation time constant switches at u = act, exactly where the equilibrium is
                  (rise ~5 ms, decay ~75 ms at these activations: the closed loop is piecewise linear there and no
                  single Jacobian describes it). Hence also an effective contraction rho_eff from the nonlinear map:
                  16 random perturbations of size 1e-6, distance from z* (max over them) at steps 100 and 400
    Lyapunov      QR method along the rollout with the arm differentiated by autodiff on the branch the orbit is on,
                  N_EXP exponents, random orthonormal initial frame (seed 0, same for all networks); cumulative
                  estimate over steps [0, T) for T in T_CHECK; two-trajectory estimate of the largest (separation 1e-7
                  renormalized each step, nonlinear map: robust to the switch once the orbit sits at the equilibrium)
All exponents in 1/s (per-step natural log / 0.01 s).

    python scripts/exp55_dynamics.py run --groups sl0,rl0 [--seeds 100-107]
    python scripts/exp55_dynamics.py analyze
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
CKPT = ROOT / "checkpoints/motornet/2link_muscle_mn/codol_reach"
REC = ROOT / "results/motornet/exp55/r2"
OUT = REC / "dynamics"
GROUPS = {   # key: (label, learner, delay steps, cell)
    "sl0": ("SL 0 ms", "sl", 0, "codol-u60k-sl"), "rl0": ("RL 0 ms", "rl", 0, "codol-ent4x"),
    "sl10": ("SL 10 ms", "sl", 1, "codol-d1-u60k-sl"), "rl10": ("RL 10 ms", "rl", 1, "codol-d1-ent4x"),
    "sl30": ("SL 30 ms", "sl", 3, "codol-d3-sl"), "rl30": ("RL 30 ms", "rl", 3, "codol-d3-ent4x"),
}
SEEDS = list(range(100, 108))
DT = 0.01
N_RAND, T_LE, N_EXP = 32, 1000, 8
T_CHECK = (50, 100, 150, 200, 300, 500, 1000)
T_MAIN = 150          # the 1.5 s the recordings keep
N_TOP = 6
SLOW = 0.9
BRANCH_DU = 1e-9
TWO_TRAJ_EPS = 1e-7
N_PERT, PERT_SIZE, PERT_STEPS, PERT_FIT = 16, 1e-6, 400, (100, 400)   # rate = log(d[400] / d[100]) / 300 steps


def run_name(cell, seed):
    return f"2link_muscle_mn__gru64__{cell}__s{seed}"


def parse_seeds(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def eig_info(J):
    """Eigenvalues of J sorted by modulus: rho, top N_TOP (re, im, |.|, Hz), n_slow, tau of the leading (s)."""
    lam = np.linalg.eigvals(np.asarray(J, np.float64))
    lam = lam[np.argsort(-np.abs(lam))]
    rho = float(np.abs(lam[0]))
    return dict(rho=rho, n_slow=int((np.abs(lam) > SLOW).sum()),
                tau_s=float(-DT / np.log(rho)) if rho < 1 else float("inf"),
                freq_hz=float(abs(np.angle(lam[0])) / (2 * np.pi * DT)),
                top=[[float(z.real), float(z.imag), float(abs(z)), float(abs(np.angle(z)) / (2 * np.pi * DT))]
                     for z in lam[:N_TOP]])


class Model:
    def __init__(self, env, nets, d):
        import jax
        import jax.numpy as jp
        from rnn_sysid import stability as S
        from rnn_sysid.closed_loop import ClosedLoop, N_ARM
        CL = self.CL = ClosedLoop(env, nets, d)
        n = CL.n

        def per_trial(params, x0, start, target, Q0, Dpert):
            ctx = (start, target)
            z0 = CL.z0(x0, x0.dtype)
            gos = CL.gos(T_LE).astype(x0.dtype)
            # QR: tangent map with the arm differentiated by autodiff on the branch the trajectory itself is on
            # (sign of u - act along the orbit); two-trajectory: nonlinear map, finite separation (switch-robust)
            f_ad = lambda z, go: CL.step(params, z, go, ctx, plant=CL.P_raw)
            logs, zs = S.qr_lyapunov_logs(f_ad, z0, gos, n_exp=N_EXP, Q0=Q0)
            g2 = S.two_trajectory_largest(f_ad, z0, gos, eps=TWO_TRAJ_EPS)
            # hold equilibrium from the last state
            zT = zs[-1]
            y0 = zT[:n + N_ARM]
            ys, res = CL.fixed_point(params, y0, ctx)
            zstar = CL.full_state(ys)
            one = jp.ones((), x0.dtype)
            A = jax.jacfwd(lambda h: CL.F(params, h, CL.obs(ys[n:n + 4], one, ctx)))(ys[:n])
            J = CL.jacobian(params, zstar, one, ctx)
            Jb = [jax.jacfwd(lambda zz: CL.step(params, zz, one, ctx,
                                                plant=lambda x, u: CL.P_raw(x, u + sgn * BRANCH_DU)))(zstar)
                  for sgn in (1.0, -1.0)]
            step_fp = jp.max(jp.abs(CL.step(params, zstar, one, ctx) - zstar))
            # nonlinear local test: N_PERT random perturbations of size PERT_SIZE, distance from z* (max over them)
            def roll(z):
                def body(z, _):
                    z2 = CL.step(params, z, one, ctx, plant=CL.P_raw)
                    return z2, jp.linalg.norm(z2 - zstar)
                return jax.lax.scan(body, z, None, length=PERT_STEPS)[1]
            pert = jax.vmap(roll)(zstar[None] + Dpert[:, :zstar.shape[0]])               # [N_PERT, PERT_STEPS]
            return dict(logs=logs, h=zs[:, :n], g2=g2, ystar=ys, res=res, step_fp=step_fp,
                        dist_T=jp.max(jp.abs(zT[:n + N_ARM] - ys)), move_T=jp.max(jp.abs(zs[-1] - zs[-2])),
                        A=A, J=J, J_rise=Jb[0], J_decay=Jb[1], pert=pert.max(0))

        self.run = jax.jit(jax.vmap(per_trial, in_axes=(None, 0, 0, 0, None, None)))


def trials(d, run):
    """Start arm states [N, 10], starts, targets, recorded h [N, 151, 64] (co then the first N_RAND rand)."""
    z = np.load(REC / f"d{d}" / f"{run}.npz")
    out = {}
    for k, m in (("co", 8), ("rand", N_RAND)):
        x = z[f"{k}__x"][:m, 0].astype(np.float64)                     # (q, qd) after 0 steps
        out[k] = dict(x0=np.concatenate([x, np.zeros((m, 6))], 1),       # rest: act = min_act = 0
                      start=z[f"{k}__start"][:m].astype(np.float64), target=z[f"{k}__target"][:m].astype(np.float64),
                      h=z[f"{k}__h"][:m])
    return out


def network(key, seed, models, out_dir):
    import jax
    import jax.numpy as jp
    from rnn_sysid import mn_env
    label, learner, d, cell = GROUPS[key]
    name = run_name(cell, seed)
    t0 = time.time()
    (norm, pol, _), nets, env, _ = mn_env.load_checkpoint(CKPT / name)
    assert int(getattr(env, "delay", 0)) == d, (name, getattr(env, "delay", 0))
    cast = lambda t: jax.tree_util.tree_map(
        lambda a: jp.asarray(a, jp.float64) if jp.issubdtype(jp.asarray(a).dtype, jp.floating) else a, t)
    params = (cast(norm), cast(pol))
    if key not in models:
        models[key] = Model(env, nets, d)
    M = models[key]
    tr = trials(d, name)
    cat = lambda f: np.concatenate([tr["co"][f], tr["rand"][f]], 0)
    Q0 = np.linalg.qr(np.random.default_rng(0).standard_normal((M.CL.dim, N_EXP)))[0]
    Dp = np.random.default_rng(1).standard_normal((N_PERT, M.CL.dim))
    Dp = PERT_SIZE * Dp / np.linalg.norm(Dp, axis=1, keepdims=True)
    o = M.run(params, jp.asarray(cat("x0")), jp.asarray(cat("start")), jp.asarray(cat("target")), jp.asarray(Q0),
              jp.asarray(Dp))
    o = jax.tree_util.tree_map(lambda a: np.asarray(a, np.float64), o)
    h_rec = cat("h")
    res = dict(run=name, group=key, label=label, learner=learner, delay_steps=d, seed=seed, dim=M.CL.dim,
               n_co=8, n_rand=N_RAND, T_LE=T_LE, N_EXP=N_EXP,
               check_h_vs_recording_max_abs=float(np.abs(o["h"][:, :h_rec.shape[1]] - h_rec).max()),
               check_h_vs_recording_max_abs_first100=float(np.abs(o["h"][:, :101] - h_rec[:, :101]).max()),
               fp_residual_max=float(o["res"].max()), fp_step_residual_max=float(o["step_fp"].max()),
               fp_dist_from_T_max=float(o["dist_T"].max()), fp_dist_from_T_median=float(np.median(o["dist_T"])),
               traj_last_step_move_max=float(o["move_T"].max()))
    ok = (o["res"] < 1e-8)
    res["fp_converged_frac"] = float(ok.mean())
    per = {"A": [], "J": [], "J_rise": [], "J_decay": []}
    for i in range(len(ok)):
        for k in per:
            per[k].append(eig_info(o[k][i]))
    for k, lst in per.items():
        rho = np.array([e["rho"] for e in lst])
        res[f"fp_{k}_rho_per_trial"] = rho.tolist()
        for part, sl in (("co", slice(0, 8)), ("rand", slice(8, None)), ("all", slice(None))):
            m = ok[sl]
            res[f"fp_{k}_rho_{part}_median"] = float(np.median(rho[sl][m])) if m.any() else float("nan")
        res[f"fp_{k}_n_slow_co_median"] = float(np.median([e["n_slow"] for e in lst[:8]]))
        res[f"fp_{k}_top_co"] = [e["top"] for e in lst[:8]]
    a_, b_ = PERT_FIT
    rate = np.log(o["pert"][:, b_ - 1] / o["pert"][:, a_ - 1]) / (b_ - a_)            # per step
    res["fp_pert_rho_eff_per_trial"] = np.exp(rate).tolist()
    for part, sl in (("co", slice(0, 8)), ("rand", slice(8, None)), ("all", slice(None))):
        res[f"fp_pert_rho_eff_{part}_median"] = float(np.median(np.exp(rate[sl])))
    res["fp_pert_final_dist_max"] = float(o["pert"][:, -1].max())
    # Lyapunov exponents (1/s)
    logs = o["logs"]                                                    # [N, T_LE, N_EXP]
    for T in T_CHECK:
        spec = np.sort(logs[:, :T].mean(1), -1)[:, ::-1] / DT           # [N, N_EXP]
        for part, sl in (("co", slice(0, 8)), ("rand", slice(8, None)), ("all", slice(None))):
            res[f"le_T{T}_{part}_mean"] = spec[sl].mean(0).tolist()     # spectrum, mean over trials
        res[f"le1_T{T}_per_trial"] = spec[:, 0].tolist()
        res[f"le1_2traj_T{T}_all_mean"] = float(o["g2"][:, :T].mean() / DT)
    res["le1_late500_1000_per_trial"] = (np.sort(logs[:, 500:].mean(1), -1)[:, ::-1][:, 0] / DT).tolist()
    res["le1_2traj_late500_1000_per_trial"] = (o["g2"][:, 500:].mean(1) / DT).tolist()
    res["log_rho_eff_over_dt_per_trial"] = (rate / DT).tolist()
    res["time_s"] = time.time() - t0
    (out_dir / f"{name}.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(out_dir / f"{name}.npz", logs_mean_co=logs[:8].mean(0), logs_mean_rand=logs[8:].mean(0),
                        ystar=o["ystar"], fp_res=o["res"], g2_mean=o["g2"].mean(0))
    return res


def run(a):
    import jax
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_default_matmul_precision", "highest")
    OUT.mkdir(parents=True, exist_ok=True)
    keys, seeds = a.groups.split(","), parse_seeds(a.seeds)
    print(json.dumps(dict(stage="exp55_dynamics run", groups=keys, seeds=seeds, N_RAND=N_RAND, T_LE=T_LE,
                          N_EXP=N_EXP, jax=jax.__version__, devices=[str(x) for x in jax.devices()],
                          host=platform.node(), slurm_job=os.environ.get("SLURM_JOB_ID"))), flush=True)
    models = {}
    for key in keys:
        for seed in seeds:
            r = network(key, seed, models, OUT)
            print(f"{r['run']} {r['time_s']:.0f} s | check h {r['check_h_vs_recording_max_abs']:.1e} "
                  f"(first 100 {r['check_h_vs_recording_max_abs_first100']:.1e}) fp res {r['fp_residual_max']:.1e} "
                  f"conv {r['fp_converged_frac']:.2f} dist_T {r['fp_dist_from_T_max']:.1e} | rho A co "
                  f"{r['fp_A_rho_co_median']:.4f} J co {r['fp_J_rho_co_median']:.4f} (rise {r['fp_J_rise_rho_co_median']:.4f}"
                  f" decay {r['fp_J_decay_rho_co_median']:.4f}) eff {r['fp_pert_rho_eff_co_median']:.4f} | LE1 T150 {np.mean(r['le1_T150_per_trial']):+.2f}/s "
                  f"T1000 {np.mean(r['le1_T1000_per_trial']):+.2f}/s 2traj T150 {r['le1_2traj_T150_all_mean']:+.2f}/s "
                  f"T1000 {r['le1_2traj_T1000_all_mean']:+.2f}/s",
                  flush=True)


# ---------------------------------------------------------------- analysis
METRICS = {  # name: (description, extractor from the per-network JSON)
    "rho_A": ("spectral radius of dF/dh at the hold fixed point (median over the 8 centre-out targets)",
              lambda r: r["fp_A_rho_co_median"]),
    "rho_J": ("spectral radius of the closed-loop Jacobian at the hold fixed point (median over the 8 centre-out "
              "targets; arm by central differences)", lambda r: r["fp_J_rho_co_median"]),
    "rho_J_rise": ("as rho_J, arm on the all-rise activation branch", lambda r: r["fp_J_rise_rho_co_median"]),
    "rho_J_decay": ("as rho_J, arm on the all-decay activation branch", lambda r: r["fp_J_decay_rho_co_median"]),
    "rho_eff": ("effective closed-loop contraction per step at the hold fixed point: exp(rate) of the distance from "
                "z* of 16 random 1e-6 perturbations (max over them), steps 100-400, nonlinear map (median over the 8 "
                "centre-out targets)", lambda r: r["fp_pert_rho_eff_co_median"]),
    "rho_J_rand": ("as rho_J, median over the 32 random-reach targets", lambda r: r["fp_J_rho_rand_median"]),
    "le1_T150": ("largest closed-loop Lyapunov exponent over steps 0-150 (1/s), mean over 40 reaches",
                 lambda r: float(np.mean(r["le1_T150_per_trial"]))),
    "le2_T150": ("second closed-loop Lyapunov exponent over steps 0-150 (1/s), mean spectrum over 40 reaches",
                 lambda r: r["le_T150_all_mean"][1]),
    "le1_T100": ("largest exponent over steps 0-100 (1/s)", lambda r: float(np.mean(r["le1_T100_per_trial"]))),
    "le1_T500": ("largest exponent over steps 0-500 (1/s)", lambda r: float(np.mean(r["le1_T500_per_trial"]))),
    "le1_T1000": ("largest exponent over steps 0-1000 (1/s)", lambda r: float(np.mean(r["le1_T1000_per_trial"]))),
    "le1_2traj_T150": ("two-trajectory estimate of the largest exponent, steps 0-150 (1/s)",
                       lambda r: r["le1_2traj_T150_all_mean"]),
    "le1_2traj_T1000": ("two-trajectory estimate, steps 0-1000 (1/s)", lambda r: r["le1_2traj_T1000_all_mean"]),
    "hold_rho_recorded": ("existing recording feature: spectral radius of dF/dh at the visited mid-hold state "
                          "(codol_measure, mean over random reaches)", None),
}


def analyze(a):
    rows = {}
    for key, (label, learner, d, cell) in GROUPS.items():
        rows[key] = []
        for s in SEEDS:
            p = OUT / f"{run_name(cell, s)}.json"
            if p.exists():
                r = json.loads(p.read_text())
                r["hold_rho_recorded"] = json.loads((REC / f"d{d}" / f"{run_name(cell, s)}.json").read_text())["hold_rho"]
                rows[key].append(r)
    summ = {"groups": {k: dict(label=v[0], learner=v[1], delay_ms=10 * v[2], cell=v[3], n=len(rows[k]))
                       for k, v in GROUPS.items()}, "metrics": {}, "checks": {}}
    for m, (desc, fx) in METRICS.items():
        fx = fx or (lambda r, m=m: r[m])
        per = {k: np.array([fx(r) for r in rows[k]], float) for k in GROUPS}
        ent = {"description": desc}
        for k, v in per.items():
            if len(v):
                ent[k] = dict(median=float(np.median(v)), min=float(v.min()), max=float(v.max()), values=v.tolist())
        # where do the 30 ms SL networks fall: inside each reference group's [min, max]; pooled RL and SL ranges
        if len(per["sl30"]):
            x = per["sl30"]
            rl = np.concatenate([per[k] for k in ("rl0", "rl10", "rl30")])
            sl = np.concatenate([per[k] for k in ("sl0", "sl10")])
            ent["sl30_inside"] = {k: int(((x >= per[k].min()) & (x <= per[k].max())).sum())
                                  for k in GROUPS if k != "sl30" and len(per[k])}
            ent["sl30_inside_rl_pooled"] = int(((x >= rl.min()) & (x <= rl.max())).sum())
            ent["sl30_inside_sl_pooled"] = int(((x >= sl.min()) & (x <= sl.max())).sum())
            ent["sl30_vs_pooled"] = dict(rl_range=[float(rl.min()), float(rl.max())],
                                         sl_range=[float(sl.min()), float(sl.max())])
        summ["metrics"][m] = ent
    allr = [r for k in GROUPS for r in rows[k]]
    summ["checks"] = dict(
        n_networks=len(allr),
        h_vs_recording_max_abs=float(max(r["check_h_vs_recording_max_abs"] for r in allr)),
        h_vs_recording_first100_max_abs=float(max(r["check_h_vs_recording_max_abs_first100"] for r in allr)),
        fp_residual_max=float(max(r["fp_residual_max"] for r in allr)),
        fp_step_residual_max=float(max(r["fp_step_residual_max"] for r in allr)),
        fp_converged_frac_min=float(min(r["fp_converged_frac"] for r in allr)),
        fp_dist_from_T_max=float(max(r["fp_dist_from_T_max"] for r in allr)),
        traj_last_step_move_max=float(max(r["traj_last_step_move_max"] for r in allr)),
        le1_2traj_late_vs_log_rho_eff_max_abs=float(max(np.max(np.abs(
            np.array(r["le1_2traj_late500_1000_per_trial"]) - np.array(r["log_rho_eff_over_dt_per_trial"])))
            for r in allr)),
        fp_J_rho_above_1_networks={k: int(sum(r["fp_J_rho_co_median"] > 1 for r in rows[k])) for k in GROUPS},
        fp_pert_final_dist_max=float(max(r["fp_pert_final_dist_max"] for r in allr)))
    # leading closed-loop eigenvalues, median network per group (target 0)
    summ["leading_eigs_J_target0"] = {k: [r["fp_J_top_co"][0][:3] for r in rows[k]] for k in GROUPS}
    summ["leading_eigs_A_target0"] = {k: [r["fp_A_top_co"][0][:3] for r in rows[k]] for k in GROUPS}
    summ["units"] = "spectral radius per 10 ms step; Lyapunov exponents 1/s"
    path = OUT / "summary.json"
    path.write_text(json.dumps(summ, indent=1))
    for m, ent in summ["metrics"].items():
        print(f"\n{m}: {ent['description']}")
        for k in GROUPS:
            if k in ent:
                print(f"  {GROUPS[k][0]:9s} median {ent[k]['median']:+.4f} range [{ent[k]['min']:+.4f}, {ent[k]['max']:+.4f}]")
        if "sl30_inside" in ent:
            print(f"  SL 30 ms inside ranges: {ent['sl30_inside']}  pooled RL {ent['sl30_inside_rl_pooled']}/8, "
                  f"pooled SL(0,10) {ent['sl30_inside_sl_pooled']}/8")
    print("\nchecks", json.dumps(summ["checks"], indent=1))
    print(f"wrote {path}")
    if not a.no_fig:
        figure(summ)


def figure(summ):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = ["sl0", "sl10", "sl30", "rl0", "rl10", "rl30"]
    col = {"sl": "#1f77b4", "rl": "#d62728"}
    panels = [("rho_A", "A  network dF/dh at hold:\nspectral radius"),
              ("rho_J", "B  closed loop at hold, linearized\n(central diff.): spectral radius"),
              ("rho_eff", "C  closed loop at hold, nonlinear:\ncontraction per 10 ms"),
              ("le1_T150", "D  closed-loop top Lyapunov\nexponent over 0-1.5 s (1/s)")]
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.5))
    rng = np.random.default_rng(0)
    for ax, (m, ttl) in zip(axs, panels):
        ent = summ["metrics"][m]
        for i, k in enumerate(order):
            if k not in ent:
                continue
            v = np.array(ent[k]["values"])
            lr = summ["groups"][k]["learner"]
            hi = k == "sl30"
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=22 if hi else 14, color=col[lr],
                       edgecolor="k" if hi else "none", linewidth=0.6, zorder=3, alpha=0.9)
            ax.hlines(ent[k]["median"], i - 0.25, i + 0.25, color="k", lw=1.2, zorder=4)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([summ["groups"][k]["label"].replace(" ", "\n", 1) for k in order], fontsize=8)
        ax.set_title(ttl, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    axs[1].axhline(1.0, color="0.5", lw=0.8, ls="--", zorder=1)
    fig.suptitle("30 ms supervised networks (outlined): network recurrence at hold moves into the RL range (A), the "
                 "linearized hold loop has rho > 1 only in this group (B; ill-defined at the activation switch), the "
                 "nonlinear hold\ncontraction does not separate learners (C), and the reach-time top exponent is the "
                 "least negative of all groups (D). Points: networks (8 per group); bars: medians.", fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    p = OUT / "exp55_dynamics.png"
    fig.savefig(p, dpi=200)
    print(f"wrote {p}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--groups", default=",".join(GROUPS))
    r.add_argument("--seeds", default="100-107")
    c = sub.add_parser("analyze")
    c.add_argument("--no-fig", action="store_true")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else analyze(a)


if __name__ == "__main__":
    main()
