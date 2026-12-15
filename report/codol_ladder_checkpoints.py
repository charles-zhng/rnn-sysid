"""exp_43 follow-up: position of three learners on the supervised (0) to RL (1) scale at checkpoints across training.
Same pipeline, same reference sets (final `codol-sl` and `codol` networks) and same rule as report/codol_ladder.py
(imported): pos = d_S / (d_S + d_R), medians over pairs of different seeds; 95 % bootstrap over the learner's 16
networks (codol_ladder.boot_position); nearest-RL count among 16 RL + 16 supervised networks (same seed excluded).

Learners and checkpoints (training fractions FRACTIONS, nearest saved checkpoint; the final point is the existing
measured run, so its positions must equal ladder_nocritic_project.json, asserted):
  codol-fs0.2-pglin     no learned critic          params_step_<update>.pkl, 93,500 updates x 512,000 env steps
  codol-fs0.2-a2c-lam1  critic as baseline only    params_step_<env step>.pkl, 6.008e9 env steps
  codol-fs0.2-a2c       critic                     params_step_<env step>.pkl, 6.008e9 env steps

Stage gpu: for each checkpoint, a run folder results/motornet/codol/ladder_ckpt/runs/<run> with symlinks
(config.json, params_init.pkl, params_final.pkl -> the checkpoint); test evaluation on the 256 fixed reaches
(scripts/codol_pilot_eval.py rollout/measures, written as <run>/codol_eval.json without the training-curve fields),
then scripts/codol_measure.network -> results/motornet/codol/ladder_ckpt/<run>.{npz,json}.
Stage cpu: signatures (codol_compare.compute_signatures, cached in ladder_ckpt/sig), positions for geometry, DSA,
fb_filter -> results/motornet/codol/ladder_checkpoints_project.json, report/exp43_figs/ladder_checkpoints_project.png.
    python report/codol_ladder_checkpoints.py --stage gpu|cpu [--replot]

exp_46 (--set long): the critic-as-baseline learner trained for 48e9 env steps (`codol-fs0.2-a2c-lam1-48e9`), at the
saved checkpoints nearest the env steps LONG_TARGETS plus the final run (no reference values to assert; the final
run is measured by jobs/codol_measure.sbatch first). Same reference sets, rule and work folder. Writes
results/motornet/codol/critic_long_project.json (with the no-critic and 6e9 critic-as-baseline lines copied from
ladder_checkpoints_project.json) and report/exp46_figs/critic_long_project.png (x = env steps).
    python report/codol_ladder_checkpoints.py --set long --stage gpu|cpu [--replot]

exp_50 (--set exp50): the same env-step targets (LONG_TARGETS plus the final run) for `codol-fs0.2-pgcritic`
(train_pg.py, checkpoints in updates of 512,000 env steps; the targets are converted to updates in `plan`) and
`codol-fs0.2-a2c-lam1-lr1e-3-48e9` (env steps). Same reference sets, rule and work folder. Writes
results/motornet/exp50/positions_along_training.json (with the no-critic and 48e9 critic-as-baseline lines copied from
critic_long_project.json) and report/exp50_figs/positions_along_training.png.
    python report/codol_ladder_checkpoints.py --set exp50 --stage gpu|cpu [--replot]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "report"))
import codol_ladder as cl  # noqa: E402  (puts report/, experiments/, scripts/ on the path)
from codol_ladder import a36, c2, cc, cp  # noqa: E402

LEARNERS = {  # cell -> (plain label, env steps per checkpoint unit)
    "codol-fs0.2-pglin": ("no critic", 512_000),
    "codol-fs0.2-a2c-lam1": ("critic as baseline only", 1),
    "codol-fs0.2-a2c": ("critic", 1),
}
FRACTIONS = (0.1, 0.25, 0.5, 0.75, 0.9)
MEASURES = ("DSA", "geometry", "fb_filter")
TITLES = {"DSA": "neural dynamics (DSA)", "geometry": "neural activity patterns", "fb_filter": "feedback filter"}
WORK = cl.RES / "ladder_ckpt"
RUNS = WORK / "runs"
OUT = cl.RES / "ladder_checkpoints_project.json"
FIG = ROOT / "report/exp43_figs/ladder_checkpoints_project.png"
LONG = "codol-fs0.2-a2c-lam1-48e9"   # exp_46
LONG_LEARNERS = {LONG: ("critic as baseline, 48e9 steps", 1)}
LONG_TARGETS = (4.6e9, 6e9, 12e9, 24e9, 36e9, 43e9)   # env steps (the final run is added)
LONG_OUT = cl.RES / "critic_long_project.json"
LONG_FIG = ROOT / "report/exp46_figs/critic_long_project.png"
LONG_REFS = {"codol-fs0.2-pglin": "no critic", "codol-fs0.2-a2c-lam1": "critic as baseline, 6e9 steps"}
EXP50_LEARNERS = {  # exp_50
    "codol-fs0.2-pgcritic": ("train_pg with learned critic (pgcritic), 48e9 steps", 512_000),
    "codol-fs0.2-a2c-lam1-lr1e-3-48e9": ("critic as baseline, lr 1e-3, 48e9 steps", 1),
}
EXP50_REFS = ("codol-fs0.2-pglin", LONG)   # lines copied from critic_long_project.json
EXP50_OUT = ROOT / "results/motornet/exp50/positions_along_training.json"
EXP50_FIG = ROOT / "report/exp50_figs/positions_along_training.png"


def total_units(run_dir):
    """Length of training in checkpoint units: updates (train_pg.py, summary.json) or env steps (checkpoints.json)."""
    if (run_dir / "checkpoints.json").exists():
        return int(json.loads((run_dir / "checkpoints.json").read_text())["effective_total_env_steps"])
    return int(json.loads((run_dir / "summary.json").read_text())["final"]["update"])


def pick_checkpoints(files, total, fractions=FRACTIONS):
    """For each fraction, the saved step (from names params_step_<n>.pkl) nearest to fraction x total (ties -> the
    earlier step). Returns sorted unique steps; the final checkpoint is not included."""
    steps = sorted(int(m.group(1)) for f in files if (m := re.fullmatch(r"params_step_(\d+)\.pkl", Path(f).name)))
    steps = [s for s in steps if s < total]
    return sorted({min(steps, key=lambda s: (abs(s / total - f), s)) for f in fractions})


def tag(cell, step):
    return f"{cell}-ck{step}"


def plan(learners=LEARNERS, targets=None):
    """{cell: [(step, fraction, tag or None for the final run)]}, checked to be the same steps for all 16 seeds.
    Checkpoints nearest FRACTIONS of the total, or nearest the env steps `targets` (converted to the cell's checkpoint
    units with its env steps per unit, learners[cell][1])."""
    out = {}
    for cell in learners:
        unit = learners[cell][1]
        per_seed = []
        for s in cl.SEEDS:
            d = cl.CK / cc.run_name(cell, s)
            total = total_units(d)
            fr = FRACTIONS if targets is None else tuple(t / (total * unit) for t in targets)
            per_seed.append((total, pick_checkpoints([p.name for p in d.glob("params_step_*.pkl")], total, fr)))
        assert all(p == per_seed[0] for p in per_seed), cell
        total, steps = per_seed[0]
        out[cell] = [(st, st / total, tag(cell, st)) for st in steps] + [(total, 1.0, None)]
    return out


def make_run(cell, step, seed):
    src = cl.CK / cc.run_name(cell, seed)
    dst = RUNS / cc.run_name(tag(cell, step), seed)
    dst.mkdir(parents=True, exist_ok=True)
    for name, target in (("config.json", "config.json"), ("params_init.pkl", "params_init.pkl"),
                         ("params_final.pkl", f"params_step_{step}.pkl")):
        link = dst / name
        assert (src / target).exists(), src / target
        if not link.is_symlink():
            link.symlink_to(src / target)
        assert link.resolve() == (src / target).resolve()
    return dst


def stage_gpu(pl):
    import jax
    import codol_measure as cm
    import codol_pilot_eval as pe
    from rnn_sysid import mn_env
    cm.CKPT = RUNS
    print(json.dumps(dict(stage="gpu", plan={c: [(s, round(f, 4), t) for s, f, t in v] for c, v in pl.items()},
                          jax=jax.__version__, devices=[str(d) for d in jax.devices()],
                          matmul_precision=str(jax.config.jax_default_matmul_precision),
                          slurm_job=os.environ.get("SLURM_JOB_ID"))), flush=True)
    forces, base, _ = cm.build_trials()
    runners = {}
    for cell, pts in pl.items():
        for step, frac, tg in pts:
            if tg is None:
                continue
            for seed in cl.SEEDS:
                t0 = time.time()
                d = make_run(cell, step, seed)
                (norm, pol, _), nets, env, _ = mn_env.load_checkpoint(d)
                ev = pe.measures(pe.rollout(env, nets, norm, pol))
                ev.update(run=d.name, source_cell=cell, source_file=f"params_step_{step}.pkl", step=step,
                          fraction=frac)
                (d / "codol_eval.json").write_text(json.dumps(ev, indent=2))
                if cell in runners:
                    runners[tg] = runners[cell]
                r = cm.network(tg, seed, runners, forces, base, WORK)
                runners.setdefault(cell, runners[tg])
                (WORK / f"{r['run']}.json").write_text(json.dumps(r, indent=1))
                print(f"{d.name}: eval reward {ev['episode_reward']:.4f} ended {ev['ended']:.3f} | measure reward "
                      f"{r['episode_reward']:.4f} (diff {r['eval_reward_diff']:.1e}) repeat {r['repeat_max_abs']:.1e}"
                      f" | {time.time() - t0:.1f} s", flush=True)


def signatures(cell_or_tag, ckpt):
    """16 signature dicts; checkpoint runs are read from / cached in ladder_ckpt (codol_compare's cache rule)."""
    if not ckpt:
        return [cc.load_signatures(cc.run_name(cell_or_tag, s)) for s in cl.SEEDS]
    res, sig = cc.RES, cc.SIG
    cc.RES, cc.SIG = WORK, WORK / "sig"
    try:
        return [cc.load_signatures(cc.run_name(cell_or_tag, s)) for s in cl.SEEDS]
    finally:
        cc.RES, cc.SIG = res, sig


def rewards(cell, tg):
    d = [(cl.CK / cc.run_name(cell, s)) if tg is None else (RUNS / cc.run_name(tg, s)) for s in cl.SEEDS]
    ev = [json.loads((x / "codol_eval.json").read_text()) for x in d]
    rw = np.array([e["episode_reward"] for e in ev])
    en = np.array([e["ended"] for e in ev])
    return dict(mean=float(rw.mean()), min=float(rw.min()), max=float(rw.max()), n_all_ended=int((en >= 0.95).sum()),
                per_seed=rw.tolist())


def header(ref43):
    """Rules and the positions of the end sets themselves (asserted equal to exp_43's)."""
    npz = np.load(cl.RES / "distances_project.npz")
    out = {"ends": {"supervised": "codol-sl (final)", "RL": "codol (final)"},
           "rule_position": "pos = d_S / (d_S + d_R), medians over pairs of different seeds; ci95 = bootstrap over "
                            "the learner's 16 networks (report/codol_ladder.py boot_position, 2000 draws)",
           "rule_nearest": "nearest of 16 RL + 16 plain supervised (final networks), same seed excluded",
           "end_positions": {}, "learners": {}}
    for m in MEASURES:
        M = cp.matrices(npz, m)
        ss, rs = np.median(c2.vals(M[("sl", "sl")], True)), np.median(c2.vals(M[("rl", "sl")], False))
        rr = np.median(c2.vals(M[("rl", "rl")], True))
        out["end_positions"][m] = {"supervised": float(ss / (ss + rs)), "RL": float(rs / (rs + rr))}
        assert np.isclose(out["end_positions"][m]["supervised"], ref43["position"][m]["supervised"], rtol=1e-9)
    return out


def stage_cpu_long():
    """exp_46: the 48e9-step critic-as-baseline learner; reference lines copied from ladder_checkpoints_project.json."""
    ref43 = json.loads((cl.RES / "ladder_nocritic_project.json").read_text())
    ck43 = json.loads(OUT.read_text())
    out = header(ref43)
    out["env_steps_requested"] = list(LONG_TARGETS)
    out["learners"] = learners(plan(LONG_LEARNERS, LONG_TARGETS), LONG_LEARNERS, None)
    for cell, lab in LONG_REFS.items():
        out["learners"][cell] = {**ck43["learners"][cell], "label": lab,
                                 "source": "ladder_checkpoints_project.json (exp_43)"}
    LONG_OUT.write_text(json.dumps(out, indent=1, default=float))
    print("wrote", LONG_OUT, flush=True)
    figure_long(out)


def stage_cpu_exp50():
    """exp_50: the two new learners at the env steps LONG_TARGETS; reference lines copied from critic_long_project.json."""
    ref43 = json.loads((cl.RES / "ladder_nocritic_project.json").read_text())
    ck46 = json.loads(LONG_OUT.read_text())
    out = header(ref43)
    out["env_steps_requested"] = list(LONG_TARGETS)
    out["learners"] = learners(plan(EXP50_LEARNERS, LONG_TARGETS), EXP50_LEARNERS, None)
    for cell in EXP50_REFS:
        out["learners"][cell] = {**ck46["learners"][cell], "source": "critic_long_project.json (exp_46)"}
    EXP50_OUT.parent.mkdir(parents=True, exist_ok=True)
    EXP50_OUT.write_text(json.dumps(out, indent=1, default=float))
    print("wrote", EXP50_OUT, flush=True)
    figure_exp50(out)


def stage_cpu():
    ref43 = json.loads((cl.RES / "ladder_nocritic_project.json").read_text())
    out = header(ref43)
    out["fractions_requested"] = list(FRACTIONS)
    out["learners"] = learners(plan(), LEARNERS, ref43)
    OUT.write_text(json.dumps(out, indent=1, default=float))
    print("wrote", OUT, flush=True)
    figure(out)


def learners(pl, labels, ref43):
    """Rows per checkpoint; with ref43, the final point is asserted equal to ladder_nocritic_project.json."""
    refs = {"rl": signatures("codol", False), "sl": signatures("codol-sl", False)}
    rng = np.random.default_rng(0)
    ref_rung = {r["cell"]: k for k, r in ref43["rungs"].items()} if ref43 else {}
    res = {}
    for cell, pts in pl.items():
        lab, unit = labels[cell]
        rows = []
        for step, frac, tg in pts:
            sig = signatures(tg if tg else cell, tg is not None)
            row = dict(step=step, env_steps=step * unit, fraction=frac, run_tag=tg or cell, reward=rewards(cell, tg),
                       position={}, position_ci95={}, nearest_rl={})
            for m in MEASURES:
                Mr = c2.cross(sig, refs["rl"], m, False)
                Ms = c2.cross(sig, refs["sl"], m, False)
                dS, dR = np.median(c2.vals(Ms, False)), np.median(c2.vals(Mr, False))
                row["position"][m] = float(dS / (dS + dR))
                row["position_ci95"][m] = cl.boot_position(Ms, Mr, rng)
                sc = a36.score(np.concatenate([Mr, Ms], 1), ["x"] * 16, ["rl"] * 16 + ["sl"] * 16, cl.SEEDS,
                               cl.SEEDS * 2, assigned_to="rl")
                row["nearest_rl"][m] = int(sc["correct"])
                if tg is None and ref43:   # the final point is the existing measured run: same numbers as exp_43
                    r = ref_rung[cell]
                    assert np.isclose(row["position"][m], ref43["position"][m][r], rtol=1e-9), (cell, m)
                    assert row["nearest_rl"][m] == ref43["percent_nearest_rl"][m][r]["correct"], (cell, m)
            print(f"{lab:24s} {frac:5.3f} ({step}) reward {row['reward']['mean']:.3f} | " + " | ".join(
                f"{m} {row['position'][m]:.3f} [{row['position_ci95'][m][0]:.3f}, {row['position_ci95'][m][1]:.3f}]"
                f" ({row['nearest_rl'][m]}/16)" for m in MEASURES), flush=True)
            rows.append(row)
        res[cell] = {"label": lab, "checkpoint_unit": "update" if unit > 1 else "env step",
                     "env_steps_per_unit": unit, "points": rows}
    return res


def figure(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    cols = {"codol-fs0.2-pglin": "#009E73", "codol-fs0.2-a2c-lam1": "#CC79A7", "codol-fs0.2-a2c": "#56B4E9"}
    marks = {"codol-fs0.2-pglin": "o", "codol-fs0.2-a2c-lam1": "s", "codol-fs0.2-a2c": "^"}
    off = {"codol-fs0.2-pglin": -0.008, "codol-fs0.2-a2c-lam1": 0.0, "codol-fs0.2-a2c": 0.008}
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.8), sharey=True)
    for ax, m in zip(axes, MEASURES):
        e = out["end_positions"][m]
        ax.axhline(e["supervised"], color="#0072B2", ls="--", lw=1.2, label="supervised set")
        ax.axhline(e["RL"], color="#D55E00", ls="--", lw=1.2, label="RL set")
        for cell, L in out["learners"].items():
            x = np.array([p["fraction"] for p in L["points"]]) + off[cell]
            y = np.array([p["position"][m] for p in L["points"]])
            ci = np.array([p["position_ci95"][m] for p in L["points"]])
            ax.errorbar(x, y, yerr=[y - ci[:, 0], ci[:, 1] - y], color=cols[cell], marker=marks[cell], ms=5,
                        lw=1.4, capsize=2.5, label=L["label"])
        ax.set_title(TITLES[m], fontsize=9.5)
        ax.set_xlim(0, 1.05)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel("training steps (fraction of the learner's total)")
    axes[0].set_ylabel("position (0 = supervised, 1 = RL)")
    axes[0].set_ylim(0, 1)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Position between the supervised and RL sets across training (bars: 95 % bootstrap over 16 networks)",
                 fontsize=9.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=200, bbox_inches="tight")
    print("wrote", FIG, flush=True)


def figure_long(out):
    """exp_46: position against absolute env steps (billions) for the three learners in critic_long_project.json."""
    style = {"codol-fs0.2-pglin": ("#009E73", "o", -0.35), "codol-fs0.2-a2c-lam1": ("#CC79A7", "s", 0.0),
             LONG: ("#7B3294", "D", 0.35)}
    figure_env_steps(out, style, LONG_FIG)


def figure_exp50(out):
    """exp_50: the two new learners and the exp_46 reference lines against absolute env steps."""
    style = {"codol-fs0.2-pglin": ("#009E73", "o", -0.45), LONG: ("#7B3294", "D", -0.15),
             "codol-fs0.2-pgcritic": ("#E69F00", "^", 0.15), "codol-fs0.2-a2c-lam1-lr1e-3-48e9": ("#56B4E9", "s", 0.45)}
    figure_env_steps(out, style, EXP50_FIG)


def figure_env_steps(out, style, path):
    """Position against absolute env steps (billions); style = {cell: (colour, marker, x offset)} in drawing order."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.8), sharey=True)
    for ax, m in zip(axes, MEASURES):
        e = out["end_positions"][m]
        ax.axhline(e["supervised"], color="#0072B2", ls="--", lw=1.2, label="supervised set")
        ax.axhline(e["RL"], color="#D55E00", ls="--", lw=1.2, label="RL set")
        for cell, (col, mk, dx) in style.items():
            L = out["learners"][cell]
            x = np.array([p["env_steps"] for p in L["points"]]) / 1e9 + dx
            y = np.array([p["position"][m] for p in L["points"]])
            ci = np.array([p["position_ci95"][m] for p in L["points"]])
            ax.errorbar(x, y, yerr=[y - ci[:, 0], ci[:, 1] - y], color=col, marker=mk, ms=4.5, lw=1.4, capsize=2.5,
                        label=L["label"])
        ax.set_title(TITLES[m], fontsize=9.5)
        ax.set_xlim(0, 50)
        ax.set_xticks([0, 6, 12, 24, 36, 48])
        ax.set_xlabel("env steps (billions)")
    axes[0].set_ylabel("position (0 = supervised, 1 = RL)")
    axes[0].set_ylim(0, 1)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Position between the supervised and RL sets across training (bars: 95 % bootstrap over 16 networks)",
                 fontsize=9.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print("wrote", path, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("gpu", "cpu"))
    ap.add_argument("--set", choices=("exp43", "long", "exp50"), default="exp43")
    ap.add_argument("--replot", action="store_true")
    a = ap.parse_args()
    if a.set == "exp50":
        if a.replot:
            return figure_exp50(json.loads(EXP50_OUT.read_text()))
        return stage_gpu(plan(EXP50_LEARNERS, LONG_TARGETS)) if a.stage == "gpu" else stage_cpu_exp50()
    long = a.set == "long"
    if a.replot:
        return figure_long(json.loads(LONG_OUT.read_text())) if long else figure(json.loads(OUT.read_text()))
    if a.stage == "gpu":
        stage_gpu(plan(LONG_LEARNERS, LONG_TARGETS) if long else plan())
    else:
        stage_cpu_long() if long else stage_cpu()


if __name__ == "__main__":
    main()
