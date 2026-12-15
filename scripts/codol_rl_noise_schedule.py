"""RL action-noise schedule of the 16 task-2 RL networks (`codol`, project init, 6e9 steps), for supervised training
under RL's noise (`train_supervised.py --noise-schedule`; exp_36 plan step 3).

For every saved checkpoint of every run (params_init + params_step_*, every 2e8 env steps), 256 random reaches
(keys from PRNGKey(0), the codol_pilot_eval test set) are run twice: with SAMPLED actions (the policy's own noise,
u = sigmoid(mean + std * eps), i.e. the states RL visits in training) and deterministically (u = sigmoid(mean), as
scripts/codol_rl_std_schedule.py). Recorded per step: the pre-sigmoid SD of the sampling distribution per muscle
(state-dependent: softplus(head) + 0.001) and the command variance it produces (Gauss-Hermite). Steps up to each
trial's end (the env's done; RL resets there). Phase: before the go cue = steps k < GO_STEP (the observation's
go-cue channel is 0), after = k >= GO_STEP.

Per run and checkpoint: RMS (sqrt of the mean variance) and median of the SD over trials and steps, per phase and
muscle; RMS per 10-step bin of the trial (all muscles); command variance per phase. Writes
  results/motornet/codol_rlnoise/per_run/<run>.json
  results/motornet/codol_rlnoise/rl_noise_schedule.json  ({"progress": [K], "std": [K][2][6], ...}: the median over
      runs of the per-run RMS SD of the sampled rollouts; the table train_supervised.py reads)

    python scripts/codol_rl_noise_schedule.py [--seeds 0-15] [--cell codol]
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np

from rnn_sysid import mn_codol, mn_env

jax.config.update("jax_default_matmul_precision", "highest")
ROOT = Path(__file__).resolve().parents[1]
CK = ROOT / "checkpoints/motornet/2link_muscle_mn/codol_reach"
OUT = ROOT / "results/motornet/codol_rlnoise"
N_TEST, T, GO = 256, mn_codol.EPISODE_STEPS, mn_codol.GO_STEP
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(21)
GH_W = GH_W / GH_W.sum()
BIN = 10


def make_rollout(env, nets):
    dist = nets.parametric_action_distribution
    n = int(nets.rnn_hidden_size)

    def trial(norm, policy, key, sample):
        k_env, k_eps = jax.random.split(key)
        eps = jax.random.normal(k_eps, (T, 6)) * sample

        def step(carry, e):
            s, h = carry
            logits, h = nets.policy_network.apply(norm, policy, {"state": s.obs["state"]}, h)
            loc, scale = logits[:6], dist.create_dist(logits).scale
            u = jax.nn.sigmoid(loc + scale * e)
            s2 = env.step(s, u)
            x = loc[:, None] + scale[:, None] * jp.asarray(GH_X)[None]
            m1 = jax.nn.sigmoid(x) @ jp.asarray(GH_W)
            var_u = jax.nn.sigmoid(x) ** 2 @ jp.asarray(GH_W) - m1 ** 2
            return (s2, h), dict(done=s2.done, std=scale, var_u=var_u, go_obs=s.obs["state"][0], reward=s2.reward)
        return jax.lax.scan(step, (env.reset(k_env), jp.zeros(n)), eps)[1]

    keys = jax.random.split(jax.random.PRNGKey(0), N_TEST)
    f = jax.jit(jax.vmap(trial, in_axes=(None, None, 0, None)))
    return lambda norm, pol, sample: {k: np.asarray(v) for k, v in f(norm, pol, keys, float(sample)).items()}


def summarize(o):
    ended = o["done"].max(1) > 0.5
    end = np.where(ended, np.argmax(o["done"] > 0.5, 1), T - 1)
    live = np.arange(T)[None] <= end[:, None]
    k = np.arange(T)[None]
    pre = live & (k < GO)
    post = live & (k >= GO)
    assert np.all(o["go_obs"][:, :GO] == 0) and np.all(o["go_obs"][:, GO:] == 1)
    r = {}
    for name, sel in (("pre_go", pre), ("after_go", post)):
        s = o["std"][sel]                                     # [n, 6]
        r[f"rms_std_{name}"] = np.sqrt(np.mean(s ** 2, 0)).tolist()
        r[f"median_std_{name}"] = np.median(s, 0).tolist()
        r[f"var_u_{name}"] = float(np.mean(o["var_u"][sel]))
        r[f"median_var_u_{name}"] = float(np.median(o["var_u"][sel]))
    bins = []
    for b in range(0, T, BIN):
        sel = live[:, b:b + BIN]
        v = o["std"][:, b:b + BIN][sel]
        bins.append(float(np.sqrt(np.mean(v ** 2))) if v.size else float("nan"))
    r["rms_std_bins"] = bins
    r["live_frac_bins"] = [float(live[:, b:b + BIN].mean()) for b in range(0, T, BIN)]
    r["episode_reward"] = float(o["reward"].sum(1).mean())
    r["ended"] = float(ended.mean())
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-15")
    ap.add_argument("--cell", default="codol")
    args = ap.parse_args()
    lo, _, hi = args.seeds.partition("-")
    seeds = list(range(int(lo), int(hi or lo) + 1))
    (OUT / "per_run").mkdir(parents=True, exist_ok=True)
    rollout, per = None, {}
    for s in seeds:
        d = CK / f"2link_muscle_mn__gru64__{args.cell}__s{s}"
        files = {int(f.stem.split("_")[-1]): f.name for f in d.glob("params_step_*.pkl")}
        files[0] = "params_init.pkl"
        rows = []
        for step in sorted(files):
            (norm, pol, _), nets, env, _ = mn_env.load_checkpoint(d, params_file=files[step])
            if rollout is None:
                rollout = make_rollout(env, nets)
            row = {"step": step, "progress": step / max(files)}
            row["sampled"] = summarize(rollout(norm, pol, 1.0))
            row["deterministic"] = summarize(rollout(norm, pol, 0.0))
            rows.append(row)
            print(d.name, step, "post rms", np.round(row["sampled"]["rms_std_after_go"], 3).tolist(),
                  "pre rms", np.round(row["sampled"]["rms_std_pre_go"], 3).tolist(),
                  "R", round(row["sampled"]["episode_reward"], 3), flush=True)
        out = {"run": d.name, "last_step": max(files), "rows": rows}
        (OUT / "per_run" / f"{d.name}.json").write_text(json.dumps(out, indent=1))
        per[s] = rows
    # aggregate: every run has the same checkpoint steps
    steps = [r["step"] for r in per[seeds[0]]]
    assert all([r["step"] for r in per[s]] == steps for s in seeds)
    K = len(steps)
    tab = {}
    for mode in ("sampled", "deterministic"):
        for stat in ("rms_std", "median_std"):
            arr = np.array([[[per[s][i][mode][f"{stat}_{ph}"] for ph in ("pre_go", "after_go")] for i in range(K)]
                            for s in seeds])                                   # [seed, K, 2, 6]
            tab[f"{mode}_{stat}"] = arr
    std = np.median(tab["sampled_rms_std"], 0)
    sched = {
        "description": "median over RL runs of the per-run RMS pre-sigmoid SD of the policy's sampling distribution "
                       "on sampled rollouts (256 test reaches, steps up to each trial's end), per checkpoint "
                       "(progress = env steps / last checkpoint step), phase (0: k < go step, 1: k >= go step) and muscle",
        "cell": args.cell, "seeds": seeds, "steps": steps,
        "progress": [s / steps[-1] for s in steps], "std": std.tolist(),
        "seed_q25": np.quantile(tab["sampled_rms_std"], 0.25, 0).tolist(),
        "seed_q75": np.quantile(tab["sampled_rms_std"], 0.75, 0).tolist(),
        **{f"median_over_runs_{k}": np.median(v, 0).tolist() for k, v in tab.items()},
        "var_u": {mode: {ph: np.median([[per[s][i][mode][f"var_u_{ph}"] for i in range(K)] for s in seeds], 0).tolist()
                         for ph in ("pre_go", "after_go")} for mode in ("sampled", "deterministic")},
        "rms_std_bins_sampled": np.median([[per[s][i]["sampled"]["rms_std_bins"] for i in range(K)] for s in seeds],
                                          0).tolist(),
        "episode_reward_sampled": np.median([[per[s][i]["sampled"]["episode_reward"] for i in range(K)] for s in seeds],
                                            0).tolist(),
    }
    (OUT / "rl_noise_schedule.json").write_text(json.dumps(sched, indent=1))
    print("schedule progress", np.round(sched["progress"], 3).tolist())
    print("post-go (mean over muscles)", np.round(std[:, 1].mean(1), 3).tolist())
    print("pre-go  (mean over muscles)", np.round(std[:, 0].mean(1), 3).tolist())


if __name__ == "__main__":
    main()
