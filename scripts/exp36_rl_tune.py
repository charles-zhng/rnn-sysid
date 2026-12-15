"""exp_36 RL tuning on varied bodies (RL-tuning agent 2, 2026-11-23): why do RL `varbody` networks reach slower than
supervised ones? Writes results/motornet/exp36_rl_tune/.

  noisescore <tag> <rl_run>:<sl_run> ...
      Training distribution (`train_center_out`, a body draw per episode as in `mn_env.BodyVariationEnv`), N_EP episodes
      with the same keys and the same standard-normal draws eps[t, muscle] for every network and condition. Command
      u = sigmoid(loc + scale * eps), loc = the network's mean head. Conditions: det (scale 0); rlnoise (scale = the
      std head of the RL network of the pair, run as a shadow on the same observations the controlling network sees, so
      for the RL network itself this is its own sampled policy); fixed scale 0.1; fixed scale 0.35. Per episode: total
      reward, reward before the go cue, in the first 50 steps after the go cue (movement) and after that (final hold;
      catch trials have only the first part), peak hand speed after the go cue, body draw. Prints means with standard
      errors over episodes, RL-minus-supervised paired differences, and the breakdown by body-draw terciles.
  kin <tag> <run> ...
      `exp36_kinematics.py` measures (deterministic, nominal body, 8 test reaches) for the given runs; npz and
      summary go to results/motornet/exp36_rl_tune/kin/ (the original script's output files are not touched).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "checkpoints/motornet/2link_muscle_mn/train_center_out"
OUT = ROOT / "results/motornet/exp36_rl_tune"
N_EP, T, MOVE = 4096, 300, 50
CONDS = (("det", 0.0, 0.0), ("rlnoise", 1.0, 0.0), ("fixed0.1", 0.0, 0.1), ("fixed0.35", 0.0, 0.35))


def noisescore(tag, pairs):
    import jax
    import jax.numpy as jp
    from rnn_sysid import mn_arm, mn_env
    jax.config.update("jax_default_matmul_precision", "highest")

    keys = jax.random.split(jax.random.PRNGKey(20261123), N_EP)
    res = {}
    for pair in pairs:
        rl_run, sl_run = pair.split(":")
        (norm_r, pol_r, _), nets_r, _, cfg_r = mn_env.load_checkpoint(CKPT / rl_run)
        env = mn_env.BodyVariationEnv(mn_env.MotorNetReachingEnv(
            "train_center_out", config_overrides=dict(cfg_r.get("env_overrides", {})) or None))
        for run in (rl_run, sl_run):
            (norm_c, pol_c, _), nets_c, _, cfg_c = mn_env.load_checkpoint(CKPT / run)
            assert cfg_c.get("env_overrides") == cfg_r.get("env_overrides"), (run, cfg_c.get("env_overrides"))
            dist = nets_c.parametric_action_distribution
            n_c, n_r = int(nets_c.rnn_hidden_size), int(nets_r.rnn_hidden_size)

            @jax.jit
            def evaluate(pc, pr, w_rl, sigma):
                def episode(key):
                    st = env.reset(key)
                    eps = jax.random.normal(jax.random.fold_in(key, 777), (T, 6))

                    def step(carry, e):
                        s, h, hr = carry
                        logits, h = nets_c.policy_network.apply(pc[0], pc[1], {"state": s.obs["state"]}, h)
                        lr_, hr = nets_r.policy_network.apply(pr[0], pr[1], {"state": s.obs["state"]}, hr)
                        rl_scale = dist.create_dist(lr_).scale
                        scale = w_rl * rl_scale + sigma
                        u = jax.nn.sigmoid(dist.create_dist(logits).loc + scale * e)
                        s = env.step(s, u)
                        _, v = mn_arm.hand(env.arm, s.data.qpos, s.data.qvel)
                        go = (s.info["step_count"] >= s.info["go_step"]) & (~s.info["is_catch"])
                        return (s, h, hr), dict(r=s.reward, go=go, speed=jp.linalg.norm(v), scale=jp.mean(rl_scale),
                                                u=jp.mean(jp.clip(u, env.arm.min_act, 1.0)))
                    _, o = jax.lax.scan(step, (st, jp.zeros(n_c), jp.zeros(n_r)), eps)
                    return o, st.info["is_catch"], st.info["body"]
                return jax.vmap(episode)(keys)

            out = {}
            for name, w_rl, sigma in CONDS:
                o, catch, body = evaluate((norm_c, pol_c), (norm_r, pol_r), w_rl, sigma)
                o = {k: np.asarray(v) for k, v in o.items()}
                catch = np.asarray(catch)
                r, go = o["r"], o["go"]
                csum = np.cumsum(go, axis=1)
                move = go & (csum <= MOVE)
                final = go & (csum > MOVE)
                pre = ~go
                ep = dict(total=r.sum(1), prego=(r * pre).sum(1), move=(r * move).sum(1), final=(r * final).sum(1),
                          peak_speed=100 * np.where(go, o["speed"], 0).max(1),
                          u_prego=(o["u"] * pre).sum(1) / np.maximum(pre.sum(1), 1),
                          scale_prego=(o["scale"] * pre).sum(1) / np.maximum(pre.sum(1), 1),
                          scale_move=(o["scale"] * move).sum(1) / np.maximum(move.sum(1), 1))
                out[name] = {k: v.astype(np.float32) for k, v in ep.items()}
                out[name]["catch"] = catch
                b = {k: np.asarray(v) for k, v in body.items()}
            out["body"] = dict(inertia=b["inertia_scale"], damping=b["damping"],
                               strength=np.exp(np.log(b["f0_scale"]).mean(1)))
            res[run] = out
            nc = ~out["det"]["catch"]
            print(run, " ".join(f"{c}: total {out[c]['total'].mean():.2f}+-{out[c]['total'].std() / np.sqrt(N_EP):.2f} "
                                f"peak {out[c]['peak_speed'][nc].mean():.1f}" for c, _, _ in CONDS), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"noisescore_{tag}.npz",
                        **{f"{run}|{c}|{k}": v for run, o in res.items() for c, d in o.items() for k, v in d.items()})
    report(res, pairs, tag)


def mse(x):
    return f"{x.mean():.2f} +- {x.std(ddof=1) / np.sqrt(len(x)):.2f}"


def report(res, pairs, tag):
    lines = []
    P = lines.append
    P(f"# noisescore {tag}: N = {N_EP} training episodes (body draws), same episodes and noise draws everywhere")
    for c, _, _ in CONDS:
        P(f"\n## condition {c}")
        P("run | total | pre-go (all eps) | movement (non-catch) | final hold (non-catch) | catch total | "
          "peak speed cm/s (non-catch) | mean u pre-go")
        diffs = []
        for pair in pairs:
            rl, sl = pair.split(":")
            for run in (rl, sl):
                d = res[run][c]
                nc = ~d["catch"]
                P(f"{run} | {mse(d['total'])} | {mse(d['prego'])} | {mse(d['move'][nc])} | {mse(d['final'][nc])} | "
                  f"{mse(d['total'][d['catch']])} | {d['peak_speed'][nc].mean():.1f} | {d['u_prego'].mean():.3f}")
            dd = {k: res[rl][c][k] - res[sl][c][k] for k in ("total", "prego", "move", "final")}
            nc = ~res[rl][c]["catch"]
            P(f"  RL - SL paired: total {mse(dd['total'])}; pre-go {mse(dd['prego'])}; movement {mse(dd['move'][nc])}; "
              f"final {mse(dd['final'][nc])}")
            diffs.append(dd["total"].mean())
        P(f"  mean over pairs of RL - SL total: {np.mean(diffs):.2f} (per pair {np.round(diffs, 2).tolist()})")
    rl0 = pairs[0].split(":")[0]
    P("\n## RL's own std head (pre-sigmoid), on its own sampled episodes (rlnoise condition)")
    for pair in pairs:
        rl = pair.split(":")[0]
        d = res[rl]["rlnoise"]
        nc = ~d["catch"]
        P(f"{rl}: pre-go {d['scale_prego'].mean():.3f}, movement (non-catch) {d['scale_move'][nc].mean():.3f}")
    # body breakdown
    body = res[rl0]["body"]
    bins = dict(inertia=(np.log(body["inertia"]), np.log(0.5) + np.log(4) * np.array([1 / 3, 2 / 3]), ("light", "mid", "heavy")),
                damping=(body["damping"], np.array([0.1, 0.2]), ("low", "mid", "high")),
                strength=(np.log(body["strength"]), np.quantile(np.log(body["strength"]), [1 / 3, 2 / 3]), ("weak", "mid", "strong")))
    P("\n## by body draw (terciles; non-catch episodes): total reward, movement reward, peak speed; RL - SL paired total")
    for c in ("det", "rlnoise", "fixed0.35"):
        P(f"\n### condition {c}")
        for fac, (x, edges, labels) in bins.items():
            idx = np.digitize(x, edges)
            row = []
            for i, lab in enumerate(labels):
                sel = (idx == i)
                vals = []
                for alg in (0, 1):
                    tot = np.mean([res[p.split(":")[alg]][c]["total"][sel & ~res[p.split(":")[alg]][c]["catch"]].mean() for p in pairs])
                    mov = np.mean([res[p.split(":")[alg]][c]["move"][sel & ~res[p.split(":")[alg]][c]["catch"]].mean() for p in pairs])
                    pk = np.mean([res[p.split(":")[alg]][c]["peak_speed"][sel & ~res[p.split(":")[alg]][c]["catch"]].mean() for p in pairs])
                    vals.append((tot, mov, pk))
                row.append(f"{lab}: RL {vals[0][0]:.1f}/{vals[0][1]:.1f}/{vals[0][2]:.0f} SL {vals[1][0]:.1f}/{vals[1][1]:.1f}/"
                           f"{vals[1][2]:.0f} diff {vals[0][0] - vals[1][0]:+.1f}")
            P(f"{fac}: " + " | ".join(row))
    text = "\n".join(lines)
    print(text, flush=True)
    (OUT / f"noisescore_{tag}.txt").write_text(text)


def kin(tag, runs):
    sys.path.insert(0, str(ROOT / "scripts"))
    import exp36_kinematics as K
    K.OUT = OUT / "kin"
    K.OUT.mkdir(parents=True, exist_ok=True)
    rows = {}
    for r in runs:
        z = K.rollout(r)
        z = dict(np.load(K.OUT / f"{r}.npz"))
        m = K.metrics_one(z)
        rows[r] = {k: float(np.nanmean(v)) for k, v in m.items()}
        rows[r]["n_t_enter_missing"] = int(np.isnan(m["t_enter_ms"]).sum())
        print(f"{r}: peak {rows[r]['peak_speed_cm_s']:.1f} cm/s, t_enter {rows[r]['t_enter_ms']:.1f} ms, u_pre_go "
              f"{rows[r]['u_pre_go']:.3f}, end {rows[r]['end_dist_cm']:.3f} cm, path {rows[r]['path_ratio']:.3f}", flush=True)
    keys = ("peak_speed_cm_s", "t_enter_ms", "u_pre_go", "end_dist_cm", "path_ratio")
    summ = {k: dict(mean=float(np.mean([v[k] for v in rows.values()])), min=float(np.min([v[k] for v in rows.values()])),
                    max=float(np.max([v[k] for v in rows.values()]))) for k in keys}
    print(tag, json.dumps({k: {a: round(b, 3) for a, b in v.items()} for k, v in summ.items()}), flush=True)
    (OUT / "kin" / f"summary_{tag}.json").write_text(json.dumps(dict(per_network=rows, summary=summ), indent=1))


def ckpt(runs, every=3, n_ep=1024):
    """Over training: for every `every`-th params_step_*.pkl of each run, the deterministic test kinematics (peak
    speed, time to enter, mean command in the 0.5 s before go; nominal body, 8 reaches) and the training-distribution
    reward under the network's own sampled policy (n_ep episodes, body draws): total, pre-go, movement, std head."""
    import pickle
    import re
    import jax
    import jax.numpy as jp
    from rnn_sysid import mn_arm, mn_env
    sys.path.insert(0, str(ROOT / "scripts"))
    import exp36_kinematics as K
    jax.config.update("jax_default_matmul_precision", "highest")
    keys = jax.random.split(jax.random.PRNGKey(20261123), n_ep)
    out = {}
    for run in runs:
        files = sorted((CKPT / run).glob("params_step_*.pkl"), key=lambda p: int(re.findall(r"\d+", p.name)[0]))
        files = files[::-1][::every][::-1] + [CKPT / run / "params_final.pkl"]
        _, nets, tenv, cfg = mn_env.load_checkpoint(CKPT / run)
        env = mn_env.BodyVariationEnv(mn_env.MotorNetReachingEnv(
            "train_center_out", config_overrides=dict(cfg.get("env_overrides", {})) or None))
        if "varbody" not in run:
            env = env.env
        dist = nets.parametric_action_distribution
        n = int(nets.rnn_hidden_size)
        D = float(tenv._task.center_out_distance)

        @jax.jit
        def kin(norm, pol):
            def trial(angle):
                st = tenv.reset(jax.random.PRNGKey(0))
                tgt = st.info["start_xy"] + D * jp.array([jp.cos(angle), jp.sin(angle), 0.0])
                st = st.replace(info={**st.info, "final_target_xy": tgt})
                def step(c, _):
                    s, h = c
                    lg, h = nets.policy_network.apply(norm, pol, {"state": s.obs["state"]}, h)
                    u = dist.mode(lg)
                    s = tenv.step(s, u)
                    hand, v = mn_arm.hand(tenv.arm, s.data.qpos, s.data.qvel)
                    return (s, h), dict(hand=hand, hand_vel=v, u_clipped=jp.clip(u, tenv.arm.min_act, 1.0))
                o = jax.lax.scan(step, (st, jp.zeros(n)), None, length=T)[1]
                o["target"], o["start"] = tgt[:2], st.info["start_xy"][:2]
                return o
            return jax.vmap(trial)(jp.deg2rad(jp.arange(8) * 45.0))

        @jax.jit
        def score(norm, pol):
            def episode(key):
                st = env.reset(key)
                def step(c, k):
                    s, h = c
                    lg, h = nets.policy_network.apply(norm, pol, {"state": s.obs["state"]}, h)
                    u = dist.sample(lg, k)
                    s = env.step(s, u)
                    go = (s.info["step_count"] >= s.info["go_step"]) & (~s.info["is_catch"])
                    return (s, h), dict(r=s.reward, go=go, scale=jp.mean(dist.create_dist(lg).scale))
                return jax.lax.scan(step, (st, jp.zeros(n)), jax.random.split(jax.random.fold_in(key, 777), T))[1]
            return jax.vmap(episode)(keys)

        rows = []
        for f in files:
            norm, pol, _ = pickle.load(open(f, "rb"))
            z = {k: np.asarray(v) for k, v in kin(norm, pol).items()}
            z["success_radius"] = float(tenv._success_radius)
            m = K.metrics_one(z)
            o = {k: np.asarray(v) for k, v in score(norm, pol).items()}
            go = o["go"]
            move = go & (np.cumsum(go, 1) <= MOVE)
            row = dict(file=f.name, peak=float(m["peak_speed_cm_s"].mean()), t_enter=float(np.nanmean(m["t_enter_ms"])),
                       u_pre_go=float(m["u_pre_go"].mean()), R_own=float(o["r"].sum(1).mean()),
                       R_prego=float((o["r"] * ~go).sum(1).mean()), R_move=float((o["r"] * move).sum(1).mean()),
                       scale_prego=float((o["scale"] * ~go).sum() / (~go).sum()),
                       scale_move=float((o["scale"] * move).sum() / move.sum()))
            rows.append(row)
            print(run, " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        out[run] = rows
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"ckpt__{runs[0]}.json").write_text(json.dumps(out, indent=1))


def hstats(runs):
    """Deterministic 8 test reaches (nominal body): mean h^2 and mean (h_t - h_{t-1})^2 over the trial (the two activity
    penalties, as averaged by both trainers), loc (pre-sigmoid mean command) before the go cue, and the loc half of the
    output bias of the policy head."""
    import jax
    import jax.numpy as jp
    from rnn_sysid import mn_env
    jax.config.update("jax_default_matmul_precision", "highest")
    for run in runs:
        (norm, pol, _), nets, env, _ = mn_env.load_checkpoint(CKPT / run)
        dist = nets.parametric_action_distribution
        n = int(nets.rnn_hidden_size)
        D = float(env._task.center_out_distance)

        def trial(angle):
            st = env.reset(jax.random.PRNGKey(0))
            tgt = st.info["start_xy"] + D * jp.array([jp.cos(angle), jp.sin(angle), 0.0])
            st = st.replace(info={**st.info, "final_target_xy": tgt})
            def step(c, _):
                s, h = c
                lg, h = nets.policy_network.apply(norm, pol, {"state": s.obs["state"]}, h)
                s = env.step(s, dist.mode(lg))
                return (s, h), dict(h=h, loc=dist.create_dist(lg).loc)
            return jax.lax.scan(step, (st, jp.zeros(n)), None, length=T)[1]
        o = {k: np.asarray(v) for k, v in jax.jit(jax.vmap(trial))(jp.deg2rad(jp.arange(8) * 45.0)).items()}
        h = o["h"]
        leaves = jax.tree_util.tree_leaves_with_path(pol)
        biases = [(jax.tree_util.keystr(k), np.asarray(v)) for k, v in leaves if np.asarray(v).ndim == 1 and np.asarray(v).shape[0] == 12]
        b = biases[-1][1][:6] if biases else np.full(6, np.nan)
        print(f"{run}: h2 {np.mean(h ** 2):.4f} dh2 {np.mean(np.diff(h, axis=1) ** 2):.5f} h2_prego {np.mean(h[:, 50:99] ** 2):.4f} "
              f"h2_move {np.mean(h[:, 99:150] ** 2):.4f} loc_prego {np.round(o['loc'][:, 50:99].mean((0, 1)), 2).tolist()} "
              f"out_bias_loc {np.round(b, 2).tolist()} ({biases[-1][0] if biases else 'none'})", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "noisescore":
        noisescore(sys.argv[2], sys.argv[3:])
    elif sys.argv[1] == "hstats":
        hstats(sys.argv[2:])
    elif sys.argv[1] == "ckpt":
        ckpt(sys.argv[2:])
    elif sys.argv[1] == "kin":
        kin(sys.argv[2], sys.argv[3:])
    else:
        raise SystemExit(sys.argv[1])
