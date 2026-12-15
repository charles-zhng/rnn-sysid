"""Task 2 (Codol random reaches) measurement pipeline: direct, noise-free, full-state recordings of trained GRU-64
networks and per-network features. Deterministic policy (command = sigmoid(mean head)), nominal arm
(`mn_codol.CODOL_ARM`), the same trials for every network. Exploratory: nothing here tests a prediction.

Sensory delay (exp_55): a run trained with `sensory_delay_steps` d is loaded by `mn_env.load_checkpoint` with the
trainers' delay wrapper, so at step k the network reads obs[max(k - d, 0)]; the saved `obs` is what the network read,
everything else (hand, x, u, h) is as below. d = 0 for every earlier run (unchanged).

Index convention (as `scripts/codol_pilot_eval.py`): at step k the network reads obs[k] (the state after k steps),
h[k+1] = F(h[k], obs[k]), u[k] = sigmoid(mean head(h[k+1])), and the arm moves from state k to k+1 under u[k] and the
hand force f[k]. h[0] = 0; hand[k], q[k] = state after k steps (hand[0] = start).

Trials (all rolled out for the full 5 s = 500 steps; the env keeps simulating after the 800 ms hold ends the episode:
`done` stays 1 and the reward is 0, the arm and network keep running; recordings are saved for the first T_SAVE steps):
  rand        the 256 evaluation reaches of scripts/codol_pilot_eval.py (env.reset on PRNGKey(0) split 256), no force
  co          centre-out: 8 targets at CO_DIST from the central posture Q_CENTER (joint-limit midpoints), no force
  co_push     co x 8 push directions x 2 phases: a PUSH_N force pulse for PUSH_STEPS steps, starting at step
              PUSH_ON["start"] (start hold, before the go cue at step 20) or PUSH_ON["hold"] (hold in the target)
  rand_push   rand x 2 phases, push direction (index mod 8) x 45 deg; hand and commands saved only
  co_noise0/1 co x K_NOISE draws of white hand-force noise (NOISE_SD N per axis per 10 ms step, steps 0-499), two
              recordings with different draws (seeds NOISE_SEEDS); recording 0 is shared by every network

Features (per network, JSON inside the .npz and printed):
  behaviour   on rand, steps up to the end of each trial ("end" = the step the env's done turns on, else 499):
              ended, t_enter_ms (go cue to first entry, median), peak_speed_cm_s (median), path_ratio (path length
              from go to entry / straight distance, median), final_dist_cm (at the end, median), episode_reward (mean
              sum over 500 steps; must equal codol_eval.json), effort (mean over trials of sum of u^2 x 10 ms up to the
              end), u_hold / cocontraction_hold (last 0.5 s before the end, inside the 800 ms hold), u_pre_go /
              cocontraction_pre_go (steps 10-19); co-contraction = sum over the 3 antagonist pairs of
              min(flexor, extensor)
  push        on rand_push minus rand: peak hand displacement (cm) and peak |command change| (largest muscle) within
              RESP steps of pulse onset, median over trials; share of trials inside the target at hold-pulse onset
  noise       RMS hand deviation (cm) and command deviation from the unperturbed reach in W_HOLD, co_noise0
  activity    on rand: participation ratio of h over steps 20-60 (go to 400 ms after) pooled, and over all steps up to
              the end; mean |h| and mean |h[k+1] - h[k]| up to the end
  dynamics    at the visited state in the middle of the 800 ms hold (step end - 40, ended trials of rand):
              A = dF/dh: spectral radius, modes with |eigenvalue| > 0.9, largest frequency among those (Hz), slowest
              time constant (s); B = dF/ds through the observation function, with respect to the arm state
              (joint angles at 0.02 rad, joint velocities at 0.2 rad/s, as task 1's probe sizes) and the target
              position (1 cm): Frobenius norm (all, arm-state part, target part); means over trials
  weights     exp36_features.weight_features (params_init.pkl -> params_final.pkl, policy only)
  checks      repeat_max_abs (whole batch rolled out twice), eval_reward_diff (vs codol_eval.json)

    python scripts/codol_measure.py --cells codol-sl,codol-pinit --seeds 0-15 [--out DIR] [--tag TAG]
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
CKPT = ROOT / "checkpoints/motornet/2link_muscle_mn/codol_reach"
OUT = ROOT / "results/motornet/codol"

T, T_SAVE, GO, DT = 500, 150, 20, 0.01
N_RAND = 256
Q_CENTER = (float(np.deg2rad(67.5)), float(np.deg2rad(77.5)))      # midpoints of the joint limits
CO_DIST = 0.10                                                   # m
PUSH_N, PUSH_STEPS, RESP = 10.0, 5, 25                           # N, steps (50 ms), response window (250 ms)
PUSH_ON = {"start": 8, "hold": 60}                               # pulse onsets (step); go cue at step 20
K_NOISE, NOISE_SD, NOISE_SEEDS = 16, 2.0, (11, 12)               # draws per target, N per axis per step
W_HOLD = (40, 100)                                               # hold in the target, before the episode ends
MOVE = (GO, GO + 40)
SLOW = 0.9
X_SCALE = np.array([0.02, 0.02, 0.2, 0.2])                       # joint angle (rad), joint velocity (rad/s)
TGT_SCALE = 0.01                                                 # m
PAIRS = ((0, 1), (2, 3), (4, 5))                                 # shoulder, elbow, biarticular (flexor, extensor)


def run_name(cell, seed):
    return f"2link_muscle_mn__gru64__{cell}__s{seed}"


def parse_seeds(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def push_dirs():
    a = np.deg2rad(np.arange(8) * 45.0)
    return np.stack([np.cos(a), np.sin(a)], 1)


def build_trials():
    """Force arrays [N, T, 2] and trial index layout (start states are built on the GPU from `layout`)."""
    dirs = push_dirs()
    f = {}
    f["rand"] = np.zeros((N_RAND, T, 2))
    f["co"] = np.zeros((8, T, 2))
    co_push, meta_co = [], []
    for ph, on in PUSH_ON.items():
        for tgt in range(8):
            for d in range(8):
                x = np.zeros((T, 2)); x[on:on + PUSH_STEPS] = PUSH_N * dirs[d]
                co_push.append(x); meta_co.append((ph, tgt, d))
    f["co_push"] = np.stack(co_push)
    rp = []
    for ph, on in PUSH_ON.items():
        for i in range(N_RAND):
            x = np.zeros((T, 2)); x[on:on + PUSH_STEPS] = PUSH_N * dirs[i % 8]
            rp.append(x)
    f["rand_push"] = np.stack(rp)
    for r, sd in enumerate(NOISE_SEEDS):
        f[f"co_noise{r}"] = NOISE_SD * np.random.default_rng(sd).standard_normal((8 * K_NOISE, T, 2))
    # which start state each trial uses: ("rand", i) or ("co", target)
    base = {"rand": [("rand", i) for i in range(N_RAND)], "co": [("co", t) for t in range(8)],
            "co_push": [("co", t) for _, t, _ in meta_co],
            "rand_push": [("rand", i) for _ in PUSH_ON for i in range(N_RAND)]}
    for r in range(len(NOISE_SEEDS)):
        base[f"co_noise{r}"] = [("co", t) for t in np.repeat(np.arange(8), K_NOISE)]
    return f, base, np.array(meta_co, dtype=object)


class Runner:
    """Jitted batch rollout with the params as an argument (one compilation per cell)."""

    def __init__(self, env, nets):
        import jax
        import jax.numpy as jp
        from rnn_sysid import mn_arm
        self.env, self.nets = env, nets
        n = int(nets.rnn_hidden_size)
        dist = nets.parametric_action_distribution

        def trial(params, st0, force):
            norm, pol = params

            def step(carry, f):
                s, h = carry
                s = s.replace(data=s.data.replace(hand_force=f))
                logits, h2 = nets.policy_network.apply(norm, pol, {"state": s.obs["state"]}, h)
                u = dist.mode(logits)
                s2 = env.step(s, u)
                pos, vel = mn_arm.hand(env.arm, s2.data.qpos, s2.data.qvel)
                return (s2, h2), dict(h=h2, obs=s.obs["state"], u=u, hand=pos, hand_vel=vel,
                                      x=jp.concatenate([s2.data.qpos, s2.data.qvel]), reward=s2.reward,
                                      done=s2.done, dist=s2.metrics["objective_distance"])
            return jax.lax.scan(step, (st0, jp.zeros(n)), force)[1]

        self.run = jax.jit(jax.vmap(trial, in_axes=(None, 0, 0)))

        def make_co(target):
            st = env.reset(jax.random.PRNGKey(0))
            s = mn_arm.rest_state(env.arm, jp.asarray(Q_CENTER))
            data = st.data.replace(qpos=s.q, qvel=s.qd, act=s.act)
            info = {**st.info, "start_xy": env.hand_xy(data), "target_xy": target}
            obs = env._obs(data, info)
            if "obs_buf" in info:   # delayed run (exp_55): the delay buffer starts filled with this trial's first obs
                info["obs_buf"] = jp.broadcast_to(obs["state"], info["obs_buf"].shape)
            return st.replace(data=data, info=info, obs=obs)

        self.make_co = jax.jit(jax.vmap(make_co))
        self.reset = jax.jit(jax.vmap(env.reset))

        def F_phys(params, h, x, tgt, start, k):
            """h[k+1] as a function of h[k], the arm state x = (q, qd) at step k and the target position."""
            norm, pol = params
            st = env.reset(jax.random.PRNGKey(0))
            data = st.data.replace(qpos=x[:2], qvel=x[2:])
            info = {**st.info, "start_xy": start, "target_xy": tgt, "step_count": k}
            obs = env._obs(data, info)["state"]
            return nets.policy_network.apply(norm, pol, {"state": obs}, h)[1]

        jac = jax.jacfwd(F_phys, argnums=(1, 2, 3))
        self.jac = jax.jit(jax.vmap(jac, in_axes=(None, 0, 0, 0, 0, 0)))


def start_states(R):
    import jax
    import jax.numpy as jp
    rand = R.reset(jax.random.split(jax.random.PRNGKey(0), N_RAND))
    c = np.asarray(R.env.hand_xy(jax.tree_util.tree_map(lambda a: a[0], R.make_co(jp.zeros((1, 2)))).data))
    targets = c[None] + CO_DIST * push_dirs()
    co = R.make_co(jp.asarray(targets, jp.float32))
    return rand, co, targets, c


def gather(rand, co, lst):
    import jax
    import jax.numpy as jp
    r_idx = np.array([i for s, i in lst if s == "rand"])
    c_idx = np.array([i for s, i in lst if s == "co"])
    assert len(r_idx) == 0 or len(c_idx) == 0
    tree, ix = (rand, r_idx) if len(r_idx) else (co, c_idx)
    return jax.tree_util.tree_map(lambda a: a[jp.asarray(ix)], tree)


def participation_ratio(X):
    X = X.reshape(-1, X.shape[-1]).astype(np.float64)
    ev = np.clip(np.linalg.eigvalsh(np.cov(X.T)), 0, None)
    return float(ev.sum() ** 2 / (ev ** 2).sum())


def eig_features(A):
    lam = np.linalg.eigvals(A)
    mod = np.abs(lam)
    rho = float(mod.max())
    slow = mod > SLOW
    osc = slow & (np.abs(lam.imag) > 1e-9)
    freq = np.abs(np.angle(lam[osc])) / (2 * np.pi * DT)
    return dict(rho=rho, n_slow=int(slow.sum()), slow_max_freq_hz=float(freq.max()) if osc.any() else 0.0,
                tau_slowest_s=float(-DT / np.log(rho)) if rho < 1 else float("inf"))


def ik_ok(arm, xy):
    """True when the hand position xy is reachable inside the joint limits."""
    import jax.numpy as jp
    from rnn_sysid import mn_arm
    q = np.asarray(mn_arm.inverse_kinematics(arm, jp.asarray(xy)))
    back = np.asarray(mn_arm.hand(arm, jp.asarray(q), jp.zeros(2))[0])
    return bool(np.all(q >= np.asarray(arm.q_lo)) and np.all(q <= np.asarray(arm.q_hi))
                and np.abs(back - xy).max() < 1e-5)


def behaviour(o, start, target):
    """Features of the unperturbed random reaches (arrays over the full 500 steps)."""
    done = o["done"] > 0.5
    ended = done.any(1)
    end = np.where(ended, np.argmax(done, 1), T - 1)                 # index k: state after k+1 steps
    k = np.arange(T)[None]
    live = k <= end[:, None]
    after_go = k >= GO - 1
    inside = (o["dist"] < 0.01) & after_go & live
    entered = inside.any(1)
    i_ent = np.argmax(inside, 1)
    res = dict(ended=float(ended.mean()), entered=float(entered.mean()))
    res["t_enter_ms"] = float(np.median((i_ent[entered] + 1 - GO) * 10.0))
    hand = o["hand_full"]                                            # [N, T+1, 2], hand[k] after k steps
    speed = np.linalg.norm(o["hand_vel"], axis=-1)                   # [N, T] after k+1 steps
    res["peak_speed_cm_s"] = float(100 * np.median(np.where(live, speed, 0).max(1)))
    ratios = []
    for i in np.where(entered)[0]:
        seg = hand[i, GO:i_ent[i] + 2]
        straight = np.linalg.norm(seg[-1] - seg[0])
        if straight > 0.02:
            ratios.append(np.linalg.norm(np.diff(seg, axis=0), axis=-1).sum() / straight)
    res["path_ratio"] = float(np.median(ratios))
    res["final_dist_cm"] = float(100 * np.median(o["dist"][np.arange(len(end)), end]))
    res["episode_reward"] = float(o["reward"].sum(1).mean())
    u = np.clip(o["u"], 0.0, 1.0)
    res["effort"] = float(np.mean([(u[i, :end[i] + 1] ** 2).sum() * DT for i in range(len(end))]))
    cc = sum(np.minimum(u[..., a], u[..., b]) for a, b in PAIRS)
    hold = [slice(max(end[i] - 49, 0), end[i] + 1) for i in range(len(end))]
    res["u_hold"] = float(np.mean([u[i, hold[i]].mean() for i in np.where(ended)[0]]))
    res["cocontraction_hold"] = float(np.mean([cc[i, hold[i]].mean() for i in np.where(ended)[0]]))
    res["u_pre_go"] = float(u[:, 10:GO].mean())
    res["cocontraction_pre_go"] = float(cc[:, 10:GO].mean())
    res["reach_dist_cm_median"] = float(100 * np.median(np.linalg.norm(target - start, axis=-1)))
    h = o["h_full"]                                                  # [N, T+1, n]
    res["pr_move"] = participation_ratio(h[:, MOVE[0] + 1:MOVE[1] + 1])
    res["pr_trial"] = participation_ratio(np.concatenate([h[i, 1:end[i] + 2] for i in range(len(end))]))
    res["mean_abs_h"] = float(np.mean([np.abs(h[i, 1:end[i] + 2]).mean() for i in range(len(end))]))
    res["mean_abs_dh"] = float(np.mean([np.abs(np.diff(h[i, :end[i] + 2], axis=0)).mean() for i in range(len(end))]))
    return res, end, ended


def push_features(o_push, o_base):
    """Peak hand displacement (cm) and peak |command change| within RESP steps of each pulse onset."""
    res = {}
    n = o_base["hand_full"].shape[0]
    for p, (ph, on) in enumerate(PUSH_ON.items()):
        sl = slice(p * n, (p + 1) * n)
        dh = o_push["hand_full"][sl, on + 1:on + RESP + 1] - o_base["hand_full"][:, on + 1:on + RESP + 1]
        du = o_push["u"][sl, on:on + RESP] - o_base["u"][:, on:on + RESP]
        res[f"push_{ph}_disp_cm"] = float(100 * np.median(np.linalg.norm(dh, axis=-1).max(1)))
        res[f"push_{ph}_du"] = float(np.median(np.abs(du).max((1, 2))))
        res[f"push_{ph}_inside_at_onset"] = float((o_base["dist"][:, on - 1] < 0.01).mean())
    return res


def dynamics(R, params, o, end, ended, start, target):
    import jax.numpy as jp
    idx = np.where(ended & (end >= 60))[0]
    if len(idx) == 0:   # no trial reaches the 800 ms hold (a network that fails the task): features undefined
        nan = float("nan")
        return {"hold_rho": nan, "hold_n_slow": nan, "hold_slow_max_freq_hz": nan, "hold_tau_slowest_s": nan,
                "hold_B_norm": nan, "hold_B_norm_arm": nan, "hold_B_norm_target": nan, "hold_n_trials": 0,
                "hold_eigs_first_trial": []}
    k = end[idx] - 40                                               # middle of the 800 ms hold
    h = o["h_full"][idx, k]                                          # h[k]
    d = int(getattr(R.env, "delay", 0))   # sensory delay (exp_55): at step k the network reads the state after k - d
    k = k - d
    x = o["x_full"][idx, k]                                          # arm state after k steps
    Jh, Jx, Jt = (np.asarray(a, np.float64) for a in R.jac(
        params, jp.asarray(h), jp.asarray(x), jp.asarray(target[idx], jp.float32),
        jp.asarray(start[idx], jp.float32), jp.asarray(k, jp.int32)))
    ef = [eig_features(A) for A in Jh]
    Bx = Jx * X_SCALE[None, None, :]
    Bt = Jt * TGT_SCALE
    res = {f"hold_{key}": float(np.mean([e[key] for e in ef])) for key in ("rho", "n_slow", "slow_max_freq_hz")}
    res["hold_tau_slowest_s"] = float(np.median([e["tau_slowest_s"] for e in ef]))
    res["hold_B_norm"] = float(np.mean(np.sqrt((Bx ** 2).sum((1, 2)) + (Bt ** 2).sum((1, 2)))))
    res["hold_B_norm_arm"] = float(np.mean(np.sqrt((Bx ** 2).sum((1, 2)))))
    res["hold_B_norm_target"] = float(np.mean(np.sqrt((Bt ** 2).sum((1, 2)))))
    res["hold_n_trials"] = int(len(idx))
    res["hold_eigs_first_trial"] = [[float(z.real), float(z.imag)] for z in np.linalg.eigvals(Jh[0])]
    return res


def network(cell, seed, runners, forces, base, out_dir):
    import jax
    import jax.numpy as jp
    from rnn_sysid import mn_env
    import exp36_features as f36

    name = run_name(cell, seed)
    run_dir = CKPT / name
    t0 = time.time()
    (norm, pol, _), nets, env, cfg = mn_env.load_checkpoint(run_dir)
    if cell not in runners:
        runners[cell] = Runner(env, nets)
    R = runners[cell]
    params = (norm, pol)
    rand, co, targets, center = start_states(R)
    # one batch: all trial groups concatenated
    names = list(forces)
    sts = [gather(rand, co, base[k]) for k in names]
    st0 = jax.tree_util.tree_map(lambda *a: jp.concatenate(a, 0), *sts)
    force = jp.asarray(np.concatenate([forces[k] for k in names], 0), jp.float32)
    o_all = jax.tree_util.tree_map(np.asarray, R.run(params, st0, force))
    o_rep = jax.tree_util.tree_map(np.asarray, R.run(params, st0, force))
    repeat = max(float(np.abs(o_all[k] - o_rep[k]).max()) for k in o_all)
    t_roll = time.time() - t0

    # split into groups; add the initial state (index 0) to h, hand and x
    h0 = np.zeros((force.shape[0], 1, o_all["h"].shape[-1]), np.float32)
    hand0 = np.asarray(jax.vmap(env.hand_xy)(st0.data))[:, None]
    x0 = np.concatenate([np.asarray(st0.data.qpos), np.asarray(st0.data.qvel)], -1)[:, None]
    o_all["h_full"] = np.concatenate([h0, o_all["h"]], 1)
    o_all["hand_full"] = np.concatenate([hand0, o_all["hand"]], 1)
    o_all["x_full"] = np.concatenate([x0, o_all["x"]], 1)
    starts = np.asarray(st0.info["start_xy"])
    tgts = np.asarray(st0.info["target_xy"])
    groups, i = {}, 0
    for k in names:
        n = forces[k].shape[0]
        groups[k] = {a: v[i:i + n] for a, v in o_all.items()}
        groups[k]["start"], groups[k]["target"] = starts[i:i + n], tgts[i:i + n]
        i += n

    g = groups["rand"]
    res = dict(run=name, cell=cell, seed=seed, n_hidden=int(nets.rnn_hidden_size))
    b, end, ended = behaviour(g, g["start"], g["target"])
    res.update(b)
    res.update(push_features(groups["rand_push"], g))
    res.update(dynamics(R, params, g, end, ended, g["start"], g["target"]))
    nz, co_g = groups["co_noise0"], groups["co"]
    ref = np.repeat(np.arange(8), K_NOISE)
    dhand = nz["hand_full"][:, W_HOLD[0]:W_HOLD[1]] - co_g["hand_full"][ref, W_HOLD[0]:W_HOLD[1]]
    du = nz["u"][:, W_HOLD[0]:W_HOLD[1]] - co_g["u"][ref, W_HOLD[0]:W_HOLD[1]]
    res["noise_hand_rms_cm"] = float(100 * np.sqrt((dhand ** 2).sum(-1).mean()))
    res["noise_du_rms"] = float(np.sqrt((du ** 2).mean()))
    co_b, _, co_ended = behaviour(co_g, co_g["start"], co_g["target"])
    res["co_ended"], res["co_t_enter_ms"] = co_b["ended"], co_b["t_enter_ms"]
    res["co_end_step_max"] = int(np.where(co_ended, np.argmax(co_g["done"] > 0.5, 1), T - 1).max())
    res["rand_end_step_median"] = float(np.median(end))
    res.update(f36.weight_features(run_dir))
    ev = json.loads((run_dir / "codol_eval.json").read_text())
    res["eval_episode_reward"] = ev["episode_reward"]
    res["eval_reward_diff"] = res["episode_reward"] - ev["episode_reward"]
    res["repeat_max_abs"] = repeat
    res["time_rollout_s"] = t_roll

    # save recordings (first T_SAVE steps) + features
    save = {"features_json": np.array(json.dumps(res)), "co_targets": targets, "co_center": center,
            "push_dirs": push_dirs()}
    keep_full = ("h_full", "obs", "u", "hand_full", "hand_vel", "x_full")
    for k in names:
        gk = groups[k]
        keys = ("hand_full", "u") if k == "rand_push" else keep_full
        for a in keys:
            arr = gk[a][:, :T_SAVE + 1] if a.endswith("_full") else gk[a][:, :T_SAVE]
            save[f"{k}__{a.replace('_full', '')}"] = arr.astype(np.float32)
        save[f"{k}__start"], save[f"{k}__target"] = gk["start"], gk["target"]
        if k.startswith("co_noise") or k.endswith("push"):
            save[f"{k}__force"] = forces[k][:, :T_SAVE].astype(np.float32)
    g = groups["rand"]
    save["rand__reward"], save["rand__done"], save["rand__dist"] = g["reward"], g["done"], g["dist"]
    np.savez_compressed(out_dir / f"{name}.npz", **save)
    res["time_s"] = time.time() - t0
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True)
    ap.add_argument("--seeds", default="0-15")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    import jax
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cells, seeds = a.cells.split(","), parse_seeds(a.seeds)
    from rnn_sysid import mn_codol, mn_env
    print(json.dumps(dict(stage="codol_measure", cells=cells, seeds=seeds, out=str(out_dir), T=T, T_SAVE=T_SAVE,
                          N_RAND=N_RAND, Q_CENTER_deg=np.rad2deg(Q_CENTER).tolist(), CO_DIST_m=CO_DIST,
                          PUSH_N=PUSH_N, PUSH_STEPS=PUSH_STEPS, PUSH_ON=PUSH_ON, RESP=RESP, K_NOISE=K_NOISE,
                          NOISE_SD_N=NOISE_SD, NOISE_SEEDS=NOISE_SEEDS, W_HOLD=W_HOLD, X_SCALE=X_SCALE.tolist(),
                          TGT_SCALE=TGT_SCALE, jax=jax.__version__, devices=[str(d) for d in jax.devices()],
                          python=platform.python_version(), host=platform.node(),
                          matmul_precision=str(jax.config.jax_default_matmul_precision),
                          JAX_DEFAULT_MATMUL_PRECISION=os.environ.get("JAX_DEFAULT_MATMUL_PRECISION"),
                          slurm_job=os.environ.get("SLURM_JOB_ID"))), flush=True)
    arm = mn_codol.CodolReachEnv().arm
    print(f"force radius at the central posture: {mn_env.force_radius_N(arm, np.asarray(Q_CENTER)):.1f} N; "
          f"push {PUSH_N} N x {PUSH_STEPS * 10} ms; noise SD {NOISE_SD} N per axis per step", flush=True)
    forces, base, _ = build_trials()
    runners, t_all = {}, time.time()
    for cell in cells:
        for seed in seeds:
            if not (CKPT / run_name(cell, seed) / "params_final.pkl").exists():
                print(f"SKIP {run_name(cell, seed)}: no params_final.pkl", flush=True)
                continue
            r = network(cell, seed, runners, forces, base, out_dir)
            if "co_checked" not in runners:      # centre-out targets reachable inside the joint limits
                z = np.load(out_dir / f"{r['run']}.npz")
                ok = [ik_ok(arm, t) for t in z["co_targets"]]
                print(f"centre-out centre {z['co_center']} targets reachable: {ok}", flush=True)
                runners["co_checked"] = True
            print(f"{r['run']}: {r['time_s']:.1f} s (rollout x2 {r['time_rollout_s']:.1f} s) | repeat max|diff| "
                  f"{r['repeat_max_abs']:.1e} | reward {r['episode_reward']:.4f} vs eval {r['eval_episode_reward']:.4f}"
                  f" (diff {r['eval_reward_diff']:.1e}) | ended {r['ended']:.3f} co {r['co_ended']:.2f} "
                  f"(co end step max {r['co_end_step_max']}, rand median {r['rand_end_step_median']:.0f}) | "
                  f"t_enter {r['t_enter_ms']:.0f} ms | push start {r['push_start_disp_cm']:.2f} cm / du "
                  f"{r['push_start_du']:.3f}, hold {r['push_hold_disp_cm']:.2f} cm / du {r['push_hold_du']:.3f} "
                  f"(inside {r['push_hold_inside_at_onset']:.2f}) | noise rms {r['noise_hand_rms_cm']:.3f} cm, du "
                  f"{r['noise_du_rms']:.4f} | hold rho {r['hold_rho']:.4f} n_slow {r['hold_n_slow']:.2f} B "
                  f"{r['hold_B_norm']:.3f} | PR {r['pr_move']:.2f} | w rec {r['w_change_recurrent']:.2f}",
                  flush=True)
            (out_dir / f"{r['run']}.json").write_text(json.dumps(r, indent=1))
    print(f"done in {time.time() - t_all:.0f} s", flush=True)


if __name__ == "__main__":
    main()
