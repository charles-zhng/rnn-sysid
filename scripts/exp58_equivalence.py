"""Experiment 58: are networks from the seed-batched trainer (rnn_sysid.ppo_vmap, cell `codol-vmap`) statistically the
same as brax-trained `codol` networks? Exploratory equivalence check, no hypothesis test.

Groups
  brax      codol s0-7 (Figure 2 RL; the training curves), and s0-15 where a measure exists for all 16
  brax_diag codol s0-7 retrained by brax with --log-policy-change (tag _diag): the only brax runs with approx_kl /
            clip_frac; also a determinism check against the originals (same seed, same code)
  vmap      codol-vmap s100-107 (one ppo_vmap job, 8 seeds)

Stages
  curves    training curves against env steps (metrics_history.pkl): eval/episode_reward, training/
            policy_dist_mean_std, training/kl_mean, training/approx_kl, training/clip_frac, training/v_loss, entropy
            loss. Per eval point: brax min-max band, mean +- 2 SD; count of vmap seeds inside the brax band; per-run
            average over the logged points (log-scale for reward magnitude) compared by a Mann-Whitney U test and a
            bootstrap 95 % CI of the difference of group means.
  perf      codol_eval.json (256 fixed test reaches): test reward, % reaches completed; recording JSON: hold
            co-contraction, hold activation, peak speed. Medians, ranges, bootstrap CI of the median difference.
  measure   recordings + signatures of the vmap networks (scripts/codol_measure.py via exp56 measure) ->
            results/motornet/exp58/x1/
  nearest   report/codol_compare.py signatures and distances (fb_filter, push, geometry, DSA): each vmap network's
            nearest network among RL codol s0-15 and supervised codol-sl s0-15 (correct = RL), and a leave-one-out
            test of whether vmap networks can be told apart from brax RL networks (codol s0-15 vs codol-vmap).

    python scripts/exp58_equivalence.py curves|perf|nearest        (CPU)
    python scripts/exp58_equivalence.py measure                    (GPU)
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
CKPT = ROOT / "checkpoints/motornet/2link_muscle_mn/codol_reach"
OUT = ROOT / "results/motornet/exp58"
VMAP_CELL, VMAP_SEEDS = "codol-vmap", list(range(100, 108))
BRAX_SEEDS = list(range(8))
CURVES = ("eval/episode_reward", "training/policy_dist_mean_std", "training/kl_mean", "training/approx_kl",
          "training/clip_frac", "training/v_loss", "training/entropy_loss", "training/policy_loss")
RNG = np.random.default_rng(0)


def run_name(cell, seed, tag=""):
    return f"2link_muscle_mn__gru64__{cell}__s{seed}{tag}"


def history(run):
    p = CKPT / run / "metrics_history.pkl"
    return pickle.loads(p.read_bytes()) if p.exists() else None


def series(hist, key):
    rows = [(m["step"], m[key]) for m in hist if key in m]
    return np.array([r[0] for r in rows], float), np.array([r[1] for r in rows], float)


def boot_diff(a, b, stat=np.mean, n=10000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = [stat(RNG.choice(a, len(a))) - stat(RNG.choice(b, len(b))) for _ in range(n)]
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def mwu(a, b):
    from scipy.stats import mannwhitneyu
    return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)


def group_curves(runs, key):
    out = {}
    for r in runs:
        h = history(r)
        if h is None:
            continue
        x, y = series(h, key)
        if len(x):
            out[r] = (x, y)
    return out


def curves():
    groups = {"brax": [run_name("codol", s) for s in BRAX_SEEDS],
              "brax_diag": [run_name("codol", s, "_diag") for s in BRAX_SEEDS],
              "vmap": [run_name(VMAP_CELL, s) for s in VMAP_SEEDS]}
    res = {"groups": groups, "metrics": {}}
    for key in CURVES:
        g = {k: group_curves(v, key) for k, v in groups.items()}
        ref_name = "brax" if len(g["brax"]) == len(groups["brax"]) else "brax_diag"
        ref, new = g[ref_name], g["vmap"]
        if not ref or not new:
            print(f"{key}: missing ({ref_name} {len(ref)}, vmap {len(new)})")
            continue
        steps = next(iter(ref.values()))[0]
        R = np.stack([y for x, y in ref.values() if len(y) == len(steps)])
        V = np.stack([y for x, y in new.values() if len(y) == len(steps)])
        lo, hi, mu, sd = R.min(0), R.max(0), R.mean(0), R.std(0, ddof=1)
        inside = ((V >= lo) & (V <= hi)).mean(0)
        inside2 = ((V >= mu - 2 * sd) & (V <= mu + 2 * sd)).mean(0)
        sl = slice(1, None) if key.startswith("eval/") else slice(None)   # step 0: untrained network, identical init
        transform = (lambda z: np.log10(-z)) if key == "eval/episode_reward" else (lambda z: z)
        ra, va = transform(R[:, sl]).mean(1), transform(V[:, sl]).mean(1)
        late = slice(-6, None)                                     # last 20 % of training
        rl_, vl_ = R[:, late].mean(1), V[:, late].mean(1)
        out = dict(reference=ref_name, n_ref=len(R), n_vmap=len(V), steps=steps.tolist(),
                   ref_min=lo.tolist(), ref_max=hi.tolist(), ref_mean=mu.tolist(), ref_sd=sd.tolist(),
                   vmap_mean=V.mean(0).tolist(), vmap_min=V.min(0).tolist(), vmap_max=V.max(0).tolist(),
                   frac_vmap_inside_ref_range=inside.tolist(), frac_vmap_inside_ref_2sd=inside2.tolist(),
                   mean_frac_inside_range=float(inside[sl].mean()), mean_frac_inside_2sd=float(inside2[sl].mean()),
                   curve_average=dict(transform="log10(-reward)" if key == "eval/episode_reward" else "none",
                                      ref=ra.tolist(), vmap=va.tolist(), diff_ci95=boot_diff(va, ra), mwu_p=mwu(va, ra)),
                   last_20pct=dict(ref=rl_.tolist(), vmap=vl_.tolist(), diff_ci95=boot_diff(vl_, rl_),
                                   mwu_p=mwu(vl_, rl_)))
        res["metrics"][key] = out
        print(f"{key:32s} ref {ref_name:9s} n {len(R)}/{len(V)} | vmap inside brax range {100 * out['mean_frac_inside_range']:.0f} %"
              f" (2 SD {100 * out['mean_frac_inside_2sd']:.0f} %) | curve avg brax {ra.mean():.4g} vmap {va.mean():.4g}"
              f" diff CI [{out['curve_average']['diff_ci95'][0]:.3g}, {out['curve_average']['diff_ci95'][1]:.3g}]"
              f" p {out['curve_average']['mwu_p']:.2f} | last 20 % brax {rl_.mean():.4g} vmap {vl_.mean():.4g} "
              f"p {out['last_20pct']['mwu_p']:.2f}", flush=True)
    res["determinism"] = determinism()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "curves.json").write_text(json.dumps(res, indent=1))
    fig_curves(res)


def determinism():
    """brax codol s<k> against its _diag rerun (same seed and code; ppo_diag only adds metrics)."""
    out = {}
    for s in BRAX_SEEDS:
        a, b = CKPT / run_name("codol", s), CKPT / run_name("codol", s, "_diag")
        if not (b / "params_final.pkl").exists():
            continue
        import jax
        pa, pb = pickle.loads((a / "params_final.pkl").read_bytes()), pickle.loads((b / "params_final.pkl").read_bytes())
        d = max(float(np.max(np.abs(np.asarray(x) - np.asarray(y)))) for x, y in zip(jax.tree.leaves(pa[1]),
                                                                                 jax.tree.leaves(pb[1])))
        ra, rb = series(history(a.name), "eval/episode_reward")[1], series(history(b.name), "eval/episode_reward")[1]
        out[f"s{s}"] = dict(final_policy_max_abs_diff=d, eval_reward_equal=bool(np.array_equal(ra, rb)),
                            first_eval_reward_diff_index=int(np.argmax(ra != rb)) if not np.array_equal(ra, rb) else None)
        print(f"determinism s{s}: final policy max |diff| {d:.3g}, eval curve equal {out[f's{s}']['eval_reward_equal']}")
    return out


def fig_curves(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [k for k in CURVES if k in res["metrics"]]
    fig, axes = plt.subplots(2, (len(keys) + 1) // 2, figsize=(4 * ((len(keys) + 1) // 2), 7))
    for ax, k in zip(axes.ravel(), keys):
        m = res["metrics"][k]
        x = np.array(m["steps"]) / 1e9
        ax.fill_between(x, m["ref_min"], m["ref_max"], color="#D55E00", alpha=0.25, lw=0,
                        label=f"{m['reference']} range (n={m['n_ref']})")
        ax.plot(x, m["ref_mean"], color="#D55E00", lw=1.5, label=f"{m['reference']} mean")
        for r in res["groups"]["vmap"]:
            h = history(r)
            if h is not None:
                xx, yy = series(h, k)
                ax.plot(xx / 1e9, yy, color="#0072B2", lw=0.6, alpha=0.7)
        ax.plot([], [], color="#0072B2", lw=0.6, label=f"ppo_vmap (n={m['n_vmap']})")
        if k == "eval/episode_reward":
            ax.set_yscale("symlog", linthresh=1)
        ax.set_title(k, fontsize=9)
        ax.set_xlabel("env steps (1e9)")
    axes.ravel()[0].legend(fontsize=7, frameon=False)
    for ax in axes.ravel()[len(keys):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "curves.png", dpi=130)
    print(f"wrote {OUT / 'curves.png'}")


# ------------------------------------------------------------------------------------------------ measurements
def exp56():
    import exp56_fig2_retrained as e56
    e56.OUT = OUT                              # new recordings / signatures go to results/motornet/exp58/x1
    return e56


def measure():
    exp56().measure(VMAP_CELL, VMAP_SEEDS, 1.0)


def perf():
    e56 = exp56()
    keys = ("reward", "pct_reaches_completed", "plateau_ckpt_pct", "cocontraction_hold", "u_hold", "peak_speed_cm_s")
    groups = {"brax s0-7": ("codol", BRAX_SEEDS), "brax s0-15": ("codol", list(range(16))),
              "vmap s100-107": (VMAP_CELL, VMAP_SEEDS)}
    vals = {}
    for g, (cell, seeds) in groups.items():
        rows = []
        for s in seeds:
            run = run_name(cell, s)
            ev = json.loads((CKPT / run / "codol_eval.json").read_text())
            d = e56.locate(run)
            rj = json.loads((d / f"{run}.json").read_text())
            rows.append(dict(reward=ev["episode_reward"], pct_reaches_completed=100 * ev["ended"],
                             plateau_ckpt_pct=ev.get("plateau_ckpt_pct", np.nan),
                             cocontraction_hold=rj["cocontraction_hold"], u_hold=rj["u_hold"],
                             peak_speed_cm_s=rj["peak_speed_cm_s"]))
        vals[g] = {k: [r[k] for r in rows] for k in keys}
    out = {"groups": {g: list(v) for g, v in groups.items()}, "values": vals, "compare": {}}
    for ref in ("brax s0-7", "brax s0-15"):
        for k in keys:
            a, b = np.array(vals["vmap s100-107"][k]), np.array(vals[ref][k])
            c = dict(vmap_median=float(np.median(a)), vmap_range=[float(a.min()), float(a.max())],
                     ref_median=float(np.median(b)), ref_range=[float(b.min()), float(b.max())],
                     median_diff_ci95=boot_diff(a, b, np.median), mwu_p=mwu(a, b),
                     vmap_inside_ref_range=int(((a >= b.min()) & (a <= b.max())).sum()))
            out["compare"][f"{k} vs {ref}"] = c
            print(f"{k:22s} vmap {c['vmap_median']:9.4g} [{c['vmap_range'][0]:.4g}, {c['vmap_range'][1]:.4g}] | "
                  f"{ref} {c['ref_median']:9.4g} [{c['ref_range'][0]:.4g}, {c['ref_range'][1]:.4g}] | median diff CI "
                  f"[{c['median_diff_ci95'][0]:.3g}, {c['median_diff_ci95'][1]:.3g}] p {c['mwu_p']:.2f} | vmap inside "
                  f"range {c['vmap_inside_ref_range']}/8", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "perf.json").write_text(json.dumps(out, indent=1))


def nearest():
    e56 = exp56()
    S16 = list(range(16))
    nets = e56.build([("SL", "sl", "codol-sl", S16), ("RL brax", "rl", "codol", S16),
                      ("RL vmap", "rl", VMAP_CELL, VMAP_SEEDS)])
    Ds = e56.distance_matrices(nets)
    seeds = [n["seed"] for n in nets]
    groups = [n["group"] for n in nets]
    idx = {g: [i for i, x in enumerate(groups) if x == g] for g in dict.fromkeys(groups)}
    res = {"cells": {"SL": "codol-sl s0-15", "RL brax": "codol s0-15", "RL vmap": f"{VMAP_CELL} s100-107"},
           "measures": {}}
    for fk, D in Ds.items():
        # (1) each vmap network's nearest among brax RL + SL (the Figure 2 sets): correct if RL
        per = []
        for i in idx["RL vmap"]:
            j = e56.nearest(D, i, idx["SL"] + idx["RL brax"], seeds)
            per.append(dict(run=nets[i]["run"], nearest=nets[j]["run"], nearest_group=groups[j]))
        k = sum(p["nearest_group"] == "RL brax" for p in per)
        # (2) distance ratio: median distance to brax RL / to SL; and brax RL's own ratio (leave-one-out)
        def ratio(i):
            rl = [D[i, j] for j in idx["RL brax"] if j != i]
            sl = [D[i, j] for j in idx["SL"] if seeds[j] != seeds[i]]
            return float(np.median(rl) / np.median(sl))
        # (3) can vmap and brax RL be told apart? leave-one-out nearest among RL brax s0-15 + RL vmap: correct if
        # the nearest has the same trainer; chance = share of the other trainer's networks
        pool = idx["RL brax"] + idx["RL vmap"]
        loo = []
        for i in pool:
            j = e56.nearest(D, i, pool, seeds)
            loo.append(groups[j] == groups[i])
        kv = sum(loo[len(idx["RL brax"]):])
        kb = sum(loo[:len(idx["RL brax"])])
        # (4) mean distance within brax RL, within vmap, between
        def mean_d(a, b):
            v = [D[i, j] for i in a for j in b if i != j and seeds[i] != seeds[j]]
            return float(np.mean(v))
        r = dict(vmap_nearest_rl=k, n=len(per), pct=100 * k / len(per), ci95_pct=e56.cp(k, len(per)), per_network=per,
                 ratio_rl_over_sl=dict(vmap=[ratio(i) for i in idx["RL vmap"]],
                                       brax=[ratio(i) for i in idx["RL brax"]]),
                 trainer_loo=dict(vmap_nearest_vmap=kv, n_vmap=len(idx["RL vmap"]), brax_nearest_brax=kb,
                                  n_brax=len(idx["RL brax"]),
                                  chance_vmap=len(idx["RL vmap"]) - 1 and (len(idx["RL vmap"]) - 1) / (len(pool) - 1)),
                 mean_distance=dict(brax_brax=mean_d(idx["RL brax"], idx["RL brax"]),
                                    vmap_vmap=mean_d(idx["RL vmap"], idx["RL vmap"]),
                                    vmap_brax=mean_d(idx["RL vmap"], idx["RL brax"]),
                                    vmap_sl=mean_d(idx["RL vmap"], idx["SL"]),
                                    brax_sl=mean_d(idx["RL brax"], idx["SL"])))
        res["measures"][fk] = r
        rv, rb = r["ratio_rl_over_sl"]["vmap"], r["ratio_rl_over_sl"]["brax"]
        print(f"{fk:8s} vmap nearest RL {k}/{len(per)} ({r['pct']:.0f} %, CI [{r['ci95_pct'][0]:.0f}, "
              f"{r['ci95_pct'][1]:.0f}]) | median d(RL)/d(SL) vmap {np.median(rv):.3f} [{min(rv):.3f}, {max(rv):.3f}]"
              f" brax {np.median(rb):.3f} [{min(rb):.3f}, {max(rb):.3f}] | trainer LOO: vmap->vmap {kv}/8, brax->brax "
              f"{kb}/16 | mean d brax-brax {r['mean_distance']['brax_brax']:.4g} vmap-vmap "
              f"{r['mean_distance']['vmap_vmap']:.4g} vmap-brax {r['mean_distance']['vmap_brax']:.4g} "
              f"vmap-SL {r['mean_distance']['vmap_sl']:.4g} brax-SL {r['mean_distance']['brax_sl']:.4g}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "nearest.json").write_text(json.dumps(res, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("curves", "perf", "measure", "nearest"))
    a = ap.parse_args()
    {"curves": curves, "perf": perf, "measure": measure, "nearest": nearest}[a.stage]()


if __name__ == "__main__":
    main()
