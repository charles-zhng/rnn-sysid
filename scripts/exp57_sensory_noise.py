"""Experiment 57: task 2 networks trained with sensory noise on the arm-state channels (rnn_sysid.sensory_noise), both
learners, compared with Figure 3A's motor-noise networks. Exploratory.

Stages
  obs_sd           per-channel SD of the raw observation over clean reaches of the 16 Figure 2 supervised networks
                   (codol-sl s0-15; the 256 fixed test reaches of scripts/codol_pilot_eval.py; pooled over networks,
                   reaches and the steps of each reach up to its end) -> results/motornet/exp57/obs_sd.json
  eval_noisy DIRS  the 256 fixed test reaches with the run's TRAINING noise on (sensory: its level and SD file from
                   config.json study; motor: its --command-noise, u = sigmoid(mean + s * eps), eps redrawn every step;
                   commands otherwise deterministic), plus the same reaches clean (check against codol_eval.json)
                   -> results/motornet/exp57/noisy_eval/<run>.json
  levels           reward cost (median noisy test reward minus the clean codol-sl median) of the pilot levels and of
                   the motor-noise targets; picks the sensory levels whose cost matches motor noise 0.2 / 0.4 / 0.7
                   (linear interpolation in log level) -> results/motornet/exp57/levels.json
  analyze          performance table, Figure 3A positions (+ push split), percent tests -> results/motornet/exp57/summary.json

Position (report/paper_figs/fig3.py): pos = d_S / (d_S + d_R), d_S / d_R the median distances of a group's networks to
the 16 codol-sl / 16 codol networks (same seed excluded); the sets' own positions pos_S = d_SS / (d_SS + d_RS),
pos_R = d_RS / (d_RS + d_RR); plotted p = (pos - pos_S) / (pos_R - pos_S). 95 % interval: fig3.boot_position (the
group's 16 networks resampled, 2000 draws, rng default_rng(0), reference sets fixed).
Percent tests (analyze_exp36.score; same seed excluded; Clopper-Pearson 95 %):
  to_rl        each network of a group: nearest among 16 codol + 16 codol-sl; % nearest RL (codol_percent "noise_to_rl")
  rl_vs_sl     at one sensory level, the 32 networks of codol-sn<L>[-ent4x] and codol-sn<L>-sl: nearest other network;
               % same learner (Figure 2A rule); chance 50 %
    python scripts/exp57_sensory_noise.py obs_sd
    python scripts/exp57_sensory_noise.py eval_noisy RUN_DIR [RUN_DIR ...]
    python scripts/exp57_sensory_noise.py levels --pilot 0.03,0.1,...
    python scripts/exp57_sensory_noise.py analyze --levels a,b,c [--rl-suffix -ent4x]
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
for sub in ("scripts", "report", "experiments", "report/paper_figs"):
    sys.path.insert(0, str(ROOT / sub))
OUT = ROOT / "results/motornet/exp57"
REC = OUT / "rec"
LIB = ROOT / "results/motornet/codol"          # Figure 2 / 3 recordings and signatures (read only)
CKPT = ROOT / "checkpoints/motornet/2link_muscle_mn/codol_reach"
SD_FILE = "results/motornet/exp57/obs_sd.json"  # relative to ROOT (as passed to the trainers)
SEEDS = list(range(16))
MOTOR = (0.2, 0.4, 0.7)
N_TEST, T = 256, 500
MOTOR_KEY = 57_057
CORE = {"filter": "fb_filter", "push": "push", "activity": "geometry", "dsa": "DSA"}
SPLIT = ("push_hand", "push_cmd")
N_BOOT = 2000


def run_name(cell, seed, tag=""):
    return f"2link_muscle_mn__gru64__{cell}__s{seed}{tag}"


def fmt(x, n=3):
    return "nan" if x is None or not np.isfinite(x) else f"{x:.{n}f}"


# ------------------------------------------------------------------------------------------------ rollouts
def training_noise(cfg):
    """(sensory level, sd file, motor SD) a run was trained with, from config.json study."""
    st = cfg.get("study") or {}
    if isinstance(st, str):
        st = json.loads(st)
    level = float(st.get("sensory_noise_level", st.get("sn", 0.0)) or 0.0)
    sd_file = st.get("sensory_noise_sd_file", st.get("sn_sd"))
    motor = float(st.get("command_noise_std", 0.0) or 0.0)
    return level, sd_file, motor


_RUNNERS = {}


def rollout(env, nets, norm, pol, motor=0.0, cache_key=None):
    """The 256 fixed test reaches (keys split from PRNGKey(0), as codol_pilot_eval); deterministic command, or with
    motor > 0 sigmoid(mean + motor * eps), eps ~ N(0, 1) per reach, step and muscle (key from MOTOR_KEY, the same for
    every network). Returns numpy arrays [reach, step, ...]. With cache_key, the compiled rollout (params as
    arguments) is reused for every network of that key (all GRU-64 networks of task 2 share one architecture)."""
    import jax
    import jax.numpy as jp
    from rnn_sysid import mn_arm
    if cache_key is None or cache_key not in _RUNNERS:
        dist = nets.parametric_action_distribution
        n = int(nets.rnn_hidden_size)

        def trial(norm_, pol_, key, eps):
            def step(carry, e):
                s, h = carry
                logits, h = nets.policy_network.apply(norm_, pol_, {"state": s.obs["state"]}, h)
                u = dist.postprocess(logits[:6] + e) if motor > 0 else dist.mode(logits)
                s2 = env.step(s, u)
                _, v = mn_arm.hand(env.arm, s2.data.qpos, s2.data.qvel)
                return (s2, h), dict(reward=s2.reward, done=s2.done, obs=s.obs["state"], speed=jp.linalg.norm(v))
            return jax.lax.scan(step, (env.reset(key), jp.zeros(n)), eps)[1]

        fn = jax.jit(jax.vmap(trial, in_axes=(None, None, 0, 0)))
        if cache_key is None:
            run = fn
        else:
            _RUNNERS[cache_key] = run = fn
    else:
        run = _RUNNERS[cache_key]
    keys = jax.random.split(jax.random.PRNGKey(0), N_TEST)
    eps = motor * jax.random.normal(jax.random.PRNGKey(MOTOR_KEY), (N_TEST, T, 6))
    out = run(norm, pol, keys, eps)
    return {k: np.asarray(v) for k, v in out.items()}


def live_mask(o):
    ended = o["done"].max(1) > 0.5
    end = np.where(ended, np.argmax(o["done"] > 0.5, 1), T - 1)
    return np.arange(T)[None] <= end[:, None], ended


def obs_sd():
    import jax
    from rnn_sysid import mn_env, sensory_noise
    OUT.mkdir(parents=True, exist_ok=True)
    s1, s2, cnt, per_net = np.zeros(19), np.zeros(19), 0, {}
    for seed in SEEDS:
        d = CKPT / run_name("codol-sl", seed)
        (norm, pol, _), nets, env, cfg = mn_env.load_checkpoint(d)
        assert type(env).__name__ == "CodolReachEnv", type(env)
        o = rollout(env, nets, norm, pol, cache_key="clean")
        live, ended = live_mask(o)
        x = o["obs"][live].astype(np.float64)                     # [n live steps, 19]
        s1 += x.sum(0)
        s2 += (x ** 2).sum(0)
        cnt += len(x)
        per_net[f"s{seed}"] = dict(sd=x.std(0).tolist(), n_steps=int(len(x)), ended=float(ended.mean()),
                                   episode_reward=float(o["reward"].sum(1).mean()))
        ev = json.loads((d / "codol_eval.json").read_text())["episode_reward"]
        assert abs(per_net[f"s{seed}"]["episode_reward"] - ev) < 1e-4, (seed, per_net[f"s{seed}"]["episode_reward"], ev)
        print(f"s{seed}: {len(x)} steps, reward {per_net[f's{seed}']['episode_reward']:.4f} (eval {ev:.4f})", flush=True)
    mean = s1 / cnt
    sd = np.sqrt(s2 / cnt - mean ** 2)
    names = (["go cue", "hand x (m)", "hand y (m)", "start x", "start y", "target x", "target y"]
             + [f"muscle {i} length / optimal" for i in range(6)] + [f"muscle {i} velocity / vmax" for i in range(6)])
    res = dict(sd=sd.tolist(), mean=mean.tolist(), channels=names, noisy_channels=list(sensory_noise.NOISY_CHANNELS),
               n_steps=int(cnt), networks=[run_name("codol-sl", s) for s in SEEDS],
               rule="raw obs['state'] of the 256 fixed test reaches (PRNGKey(0) split 256), deterministic policy, "
                    "steps of each reach up to its end (env done, else step 499), pooled over the 16 networks",
               per_network=per_net, jax=jax.__version__, host=platform.node(), slurm_job=os.environ.get("SLURM_JOB_ID"))
    (OUT / "obs_sd.json").write_text(json.dumps(res, indent=1))
    for i, (nm, v) in enumerate(zip(names, sd)):
        print(f"{i:2d} {nm:28s} sd {v:.5f} mean {mean[i]:.5f}" + (" (noisy)" if i in sensory_noise.NOISY_CHANNELS else ""))


def eval_noisy(dirs):
    from rnn_sysid import mn_env, sensory_noise
    out = OUT / "noisy_eval"
    out.mkdir(parents=True, exist_ok=True)
    for d in map(Path, dirs):
        t0 = time.time()
        (norm, pol, _), nets, env, cfg = mn_env.load_checkpoint(d)
        assert type(env).__name__ == "CodolReachEnv", (d.name, type(env))     # evaluation env is clean
        level, sd_file, motor = training_noise(cfg)
        clean = rollout(env, nets, norm, pol, cache_key="clean")
        if level:
            noisy = rollout(sensory_noise.wrap(env, level, ROOT / sd_file), nets, norm, pol,
                            cache_key=("sensory", level, sd_file))
        else:
            noisy = rollout(env, nets, norm, pol, motor=motor, cache_key=("motor", motor))
        r = dict(run=d.name, sensory_level=level, sensory_sd_file=sd_file, motor_sd=motor)
        for k, o in (("clean", clean), ("noisy", noisy)):
            live, ended = live_mask(o)
            r[f"{k}_episode_reward"] = float(o["reward"].sum(1).mean())
            r[f"{k}_ended"] = float(ended.mean())
            r[f"{k}_peak_speed_cm_s"] = float(100 * np.median(np.where(live, o["speed"], 0).max(1)))
        ev = d / "codol_eval.json"
        if ev.exists():
            r["codol_eval_episode_reward"] = json.loads(ev.read_text())["episode_reward"]
            r["clean_vs_codol_eval_diff"] = r["clean_episode_reward"] - r["codol_eval_episode_reward"]
        r["time_s"] = time.time() - t0
        (out / f"{d.name}.json").write_text(json.dumps(r, indent=1))
        print(json.dumps(r), flush=True)


# ------------------------------------------------------------------------------------------------ levels
def noisy_rewards(cell, seeds, tag=""):
    v = {}
    for s in seeds:
        p = OUT / "noisy_eval" / f"{run_name(cell, s, tag)}.json"
        if p.exists():
            v[s] = json.loads(p.read_text())
    return v


def clean_sl_median():
    v = [json.loads((CKPT / run_name("codol-sl", s) / "codol_eval.json").read_text())["episode_reward"] for s in SEEDS]
    return float(np.median(v)), v


def levels(pilot, seeds, tag):
    base, base_all = clean_sl_median()
    res = {"clean_codol_sl_median": base, "clean_codol_sl_range": [min(base_all), max(base_all)],
           "rule": "cost = median over networks of the test reward with the network's own training noise on, minus "
                   "the clean codol-sl median (256 fixed test reaches; reward = mean summed reward per reach)",
           "targets": {}, "pilot": {}}
    for lv in MOTOR:
        e = noisy_rewards(f"codol-cn{lv}-sl", SEEDS)
        rn = [x["noisy_episode_reward"] for x in e.values()]
        rc = [x["clean_episode_reward"] for x in e.values()]
        res["targets"][str(lv)] = dict(n=len(rn), noisy_median=float(np.median(rn)), clean_median=float(np.median(rc)),
                                       cost=float(np.median(rn) - base), ended_noisy_mean=float(np.mean(
                                           [x["noisy_ended"] for x in e.values()])))
    for lv in pilot:
        e = noisy_rewards(f"codol-sn{lv:g}-sl", seeds, tag)
        if not e:
            continue
        rn = [x["noisy_episode_reward"] for x in e.values()]
        rc = [x["clean_episode_reward"] for x in e.values()]
        res["pilot"][f"{lv:g}"] = dict(n=len(rn), noisy_median=float(np.median(rn)), clean_median=float(np.median(rc)),
                                       cost=float(np.median(rn) - base), clean_cost=float(np.median(rc) - base),
                                       noisy_range=[min(rn), max(rn)],
                                       ended_noisy_mean=float(np.mean([x["noisy_ended"] for x in e.values()])),
                                       ended_clean_mean=float(np.mean([x["clean_ended"] for x in e.values()])))
    # interpolation: cost (negative) against log level, on the pilot levels in increasing order
    L = sorted(float(k) for k in res["pilot"])
    c = [res["pilot"][f"{x:g}"]["cost"] for x in L]
    res["chosen"] = {}
    for lv, t in res["targets"].items():
        pick = None
        for i in range(len(L) - 1):
            a, b = c[i], c[i + 1]
            if (a - t["cost"]) * (b - t["cost"]) <= 0 and a != b:
                f = (t["cost"] - a) / (b - a)
                pick = float(np.exp(np.log(L[i]) + f * (np.log(L[i + 1]) - np.log(L[i]))))
                break
        res["chosen"][lv] = pick
    (OUT / "levels.json").write_text(json.dumps(res, indent=1))
    print(f"clean codol-sl median {base:.4f}")
    for lv, t in res["targets"].items():
        print(f"motor {lv}: noisy median {t['noisy_median']:.4f} cost {t['cost']:+.4f} (clean {t['clean_median']:.4f}, "
              f"ended {100 * t['ended_noisy_mean']:.1f} %) -> sensory level {res['chosen'][lv]}")
    for lv, p in res["pilot"].items():
        print(f"sensory {lv}: n {p['n']} noisy median {p['noisy_median']:.4f} cost {p['cost']:+.4f} clean cost "
              f"{p['clean_cost']:+.4f} ended noisy {100 * p['ended_noisy_mean']:.1f} % clean {100 * p['ended_clean_mean']:.1f} %")


# ------------------------------------------------------------------------------------------------ analysis
def groups_for(levels_, rl_suffix):
    """name -> (cell, learner kind, recording/signature folder)."""
    g = {"sl": ("codol-sl", "ref", LIB), "rl": ("codol", "ref", LIB)}
    for lv in MOTOR:
        g[f"motor {lv}"] = (f"codol-cn{lv}-sl", "motor", LIB)
    for lv in levels_:
        g[f"SL sensory {lv:g}"] = (f"codol-sn{lv:g}-sl", "sensory SL", REC)
        g[f"RL sensory {lv:g}"] = (f"codol-sn{lv:g}{rl_suffix}", "sensory RL", REC)
    return g


def signature(folder, run):
    import codol_compare as cc
    import exp53_push_split as ps
    import codol_measure as cm
    if folder == LIB:
        sig = dict(np.load(LIB / "sig" / f"{run}.npz"))
    else:
        src, dst = REC / f"{run}.npz", REC / "sig" / f"{run}.npz"
        if dst.exists() and dst.stat().st_mtime > src.stat().st_mtime:
            sig = dict(np.load(dst))
        else:
            sig = cc.compute_signatures(np.load(src))
            dst.parent.mkdir(parents=True, exist_ok=True)
            np.savez(dst, **sig)
    sig["push_hand"], sig["push_cmd"] = ps.split_push(sig["push"], cm.RESP)
    return sig


def dist(m, a, b):
    import codol_compare as cc
    import exp5_discrimination as e5
    if m in SPLIT:
        return e5.d_euclid(a[m], b[m])
    return cc.distance(m, a, b)


def matrix(m, A, B, same):
    M = np.full((16, 16), np.nan)
    for i in SEEDS:
        for j in SEEDS:
            if i == j or (same and j < i):
                continue
            M[i, j] = dist(m, A[i], B[j])
            if same:
                M[j, i] = M[i, j]
    return M


def offdiag(M):
    v = M[np.isfinite(M)]
    return v


def perf_row(cell, folder, noisy_dir=True):
    rows = {}
    for s in SEEDS:
        run = run_name(cell, s)
        ev_p = CKPT / run / "codol_eval.json"
        rec_p = folder / f"{run}.json"
        ny_p = OUT / "noisy_eval" / f"{run}.json"
        r = {}
        if ev_p.exists():
            ev = json.loads(ev_p.read_text())
            r.update(ended=ev["ended"], episode_reward=ev["episode_reward"], plateau_ckpt_pct=ev.get("plateau_ckpt_pct"))
        if rec_p.exists():
            rc = json.loads(rec_p.read_text())
            r.update(cocontraction_hold=rc["cocontraction_hold"], peak_speed_cm_s=rc["peak_speed_cm_s"],
                     u_hold=rc["u_hold"], rec_reward=rc["episode_reward"])
        if ny_p.exists():
            ny = json.loads(ny_p.read_text())
            r.update(noisy_episode_reward=ny["noisy_episode_reward"], noisy_ended=ny["noisy_ended"])
        rows[s] = r

    def med(k):
        v = [r[k] for r in rows.values() if r.get(k) is not None]
        return (float(np.median(v)), float(min(v)), float(max(v)), len(v)) if v else None
    out = {k: med(k) for k in ("episode_reward", "noisy_episode_reward", "plateau_ckpt_pct", "cocontraction_hold",
                               "peak_speed_cm_s", "u_hold")}
    e = [r["ended"] for r in rows.values() if "ended" in r]
    out["reaches_pct_mean"] = 100 * float(np.mean(e)) if e else None
    out["reaches_pct_min"] = 100 * float(np.min(e)) if e else None
    out["n_ge_99pct"] = int(sum(x >= 0.99 for x in e))
    pl = [r["plateau_ckpt_pct"] for r in rows.values() if r.get("plateau_ckpt_pct") is not None]
    out["n_plateau_le_3pct"] = int(sum(abs(x) <= 3 for x in pl))
    out["per_network"] = rows
    return out


def analyze(levels_, rl_suffix):
    import analyze_exp36 as a36
    import fig3
    G = groups_for(levels_, rl_suffix)
    present = {}
    for g, (cell, kind, folder) in G.items():
        src = (LIB / "sig") if folder == LIB else REC
        if all((src / f"{run_name(cell, s)}.npz").exists() for s in SEEDS):
            present[g] = (cell, kind, folder)
        else:
            print(f"SKIP group {g} ({cell}): not all 16 recordings exist", flush=True)
    sigs = {g: [signature(f, run_name(c, s)) for s in SEEDS] for g, (c, _, f) in present.items()}
    base, _ = clean_sl_median()
    res = {"levels": [float(x) for x in levels_], "rl_suffix": rl_suffix, "groups": {g: v[0] for g, v in present.items()},
           "doc": __doc__, "performance": {}, "positions": {}, "to_rl": {}, "rl_vs_sl": {}, "distance_medians": {}}
    for g, (cell, _, folder) in G.items():
        p = perf_row(cell, folder)
        nr = p["noisy_episode_reward"]
        p["reward_cost_noisy"] = (nr[0] - base) if nr else None
        res["performance"][g] = p
    fig3_A = json.loads((ROOT / "report/paper_figs/fig3_numbers.json").read_text())["panel_A"]["measures"]
    lab = ["rl"] * 16 + ["sl"] * 16
    for k, m in list(CORE.items()) + [(s, s) for s in SPLIT]:
        t0 = time.time()
        SS = matrix(m, sigs["sl"], sigs["sl"], True)
        RR = matrix(m, sigs["rl"], sigs["rl"], True)
        RS = matrix(m, sigs["rl"], sigs["sl"], False)
        dSS, dRR, dRS = np.median(offdiag(SS)), np.median(offdiag(RR)), np.median(offdiag(RS))
        ends = (dSS / (dSS + dRS), dRS / (dRS + dRR))
        rec = {"ends_raw": {"supervised": ends[0], "RL": ends[1]}, "groups": {}}
        res["distance_medians"][k] = {"SL-SL": dSS, "RL-RL": dRR, "RL-SL": dRS}
        Ms = {}
        for g in present:
            if g in ("sl", "rl"):
                continue
            Mgs, Mgr = matrix(m, sigs[g], sigs["sl"], False), matrix(m, sigs[g], sigs["rl"], False)
            Ms[g] = (Mgs, Mgr)
            raw = fig3.position_from(Mgs, Mgr)
            ci = fig3.boot_position(Mgs, Mgr, np.random.default_rng(0))
            p = float((raw - ends[0]) / (ends[1] - ends[0]))
            pci = [float((x - ends[0]) / (ends[1] - ends[0])) for x in ci]
            sc = a36.score(np.concatenate([Mgr, Mgs], 1), ["sl"] * 16, lab, SEEDS, SEEDS * 2, assigned_to="rl")
            rec["groups"][g] = dict(position=p, ci95=pci, position_raw=float(raw), ci95_raw=ci,
                                    d_to_SL=float(np.nanmedian(Mgs)), d_to_RL=float(np.nanmedian(Mgr)))
            res["to_rl"].setdefault(k, {})[g] = {x: sc[x] for x in ("correct", "n", "pct", "ci95_pct")}
            res["to_rl"][k][g]["nearest"] = [f"{lab[j]}_s{(SEEDS * 2)[j]}" for j in sc["nearest"]]
            # check: the motor-noise rows reproduce Figure 3A (fig3_numbers.json)
            if g.startswith("motor") and k in fig3_A:
                f = fig3_A[k]["groups"][{"motor 0.2": "sup0.2", "motor 0.4": "sup0.4", "motor 0.7": "sup0.7"}[g]]
                chk = dict(position_diff=float(abs(f["position"] - p)),
                           ci95_diff=float(np.max(np.abs(np.array(f["ci95"]) - pci))),
                           nearest_rl_fig3=f["nearest_rl"], nearest_rl_here=f"{sc['correct']} of {sc['n']}")
                rec["groups"][g]["fig3_check"] = chk
                if chk["position_diff"] > 1e-9 or chk["ci95_diff"] > 1e-9 or chk["nearest_rl_fig3"] != chk["nearest_rl_here"]:
                    print(f"WARNING fig3 check {k} {g}: {chk}", flush=True)
        if k in fig3_A:
            rec["fig3_ends_diff"] = [float(fig3_A[k]["end_positions_raw"]["supervised"] - ends[0]),
                                     float(fig3_A[k]["end_positions_raw"]["RL"] - ends[1])]
        res["positions"][k] = rec
        # RL against supervised at the same sensory level (Figure 2A rule)
        for lv in levels_:
            a, b = f"RL sensory {lv:g}", f"SL sensory {lv:g}"
            if a in present and b in present:
                AA = matrix(m, sigs[a], sigs[a], True)
                BB = matrix(m, sigs[b], sigs[b], True)
                AB = matrix(m, sigs[a], sigs[b], False)
                full = np.block([[AA, AB], [AB.T, BB]])
                sc = a36.score(full, lab, lab, SEEDS * 2, SEEDS * 2)
                res["rl_vs_sl"].setdefault(k, {})[f"{lv:g}"] = {x: sc[x] for x in ("correct", "n", "pct", "ci95_pct")}
                res["rl_vs_sl"][k][f"{lv:g}"]["per_learner"] = {
                    "RL": int(sum(lab[j] == "rl" for j in sc["nearest"][:16])),
                    "SL": int(sum(lab[j] == "sl" for j in sc["nearest"][16:]))}
        print(f"{k:9s} ({time.time() - t0:.0f} s) ends {fmt(ends[0])} {fmt(ends[1])} | " + " | ".join(
            f"{g}: {fmt(v['position'], 2)} [{fmt(v['ci95'][0], 2)}, {fmt(v['ci95'][1], 2)}] "
            f"RL {res['to_rl'][k][g]['correct']}/16" for g, v in rec["groups"].items()), flush=True)
        for lv, v in res["rl_vs_sl"].get(k, {}).items():
            print(f"   RL vs SL at sensory {lv}: {v['correct']}/{v['n']} {v['pct']:.0f} % [{v['ci95_pct'][0]:.0f}, "
                  f"{v['ci95_pct'][1]:.0f}] (RL {v['per_learner']['RL']}/16, SL {v['per_learner']['SL']}/16)", flush=True)
    res["clean_codol_sl_median"] = base
    (OUT / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    print("\nperformance (median [range]): reward clean | reward noisy (cost) | reaches mean (min) | n>=99 % | 80->end | "
          "n<=3 % | co-contraction hold | peak speed")
    for g, p in res["performance"].items():
        f = lambda t, n=3: "-" if t is None else f"{t[0]:.{n}f} [{t[1]:.{n}f}, {t[2]:.{n}f}]"
        print(f"{g:16s} {f(p['episode_reward'])} | {f(p['noisy_episode_reward'])} ({fmt(p['reward_cost_noisy'])}) | "
              f"{fmt(p['reaches_pct_mean'], 1)} ({fmt(p['reaches_pct_min'], 1)}) | {p['n_ge_99pct']} | "
              f"{f(p['plateau_ckpt_pct'], 1)} | {p['n_plateau_le_3pct']} | {f(p['cocontraction_hold'], 4)} | "
              f"{f(p['peak_speed_cm_s'], 0)}", flush=True)
    print("wrote", OUT / "summary.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["obs_sd", "eval_noisy", "levels", "analyze"])
    ap.add_argument("dirs", nargs="*")
    ap.add_argument("--pilot", default="0.03,0.1,0.2,0.3,0.5,1,2")
    ap.add_argument("--pilot-seeds", default="0-3")
    ap.add_argument("--pilot-tag", default="_pilot")
    ap.add_argument("--levels", default="")
    ap.add_argument("--rl-suffix", default="")
    a = ap.parse_args()
    import jax
    jax.config.update("jax_default_matmul_precision", "highest")     # as scripts/codol_pilot_eval.py
    if a.stage == "obs_sd":
        obs_sd()
    elif a.stage == "eval_noisy":
        eval_noisy(a.dirs)
    elif a.stage == "levels":
        lo, _, hi = a.pilot_seeds.partition("-")
        levels([float(x) for x in a.pilot.split(",")], list(range(int(lo), int(hi or lo) + 1)), a.pilot_tag)
    else:
        analyze([float(x) for x in a.levels.split(",")], a.rl_suffix)


if __name__ == "__main__":
    main()
