"""Figure 1, panel A: example reaches of one matched-seed pair of task 2 networks (RL `codol`, supervised `codol-sl`),
undisturbed and with the push of the push-response measurement. No training, no new measurement.

Seed choice (from the saved push-response distances, results/motornet/codol/distances_project.npz, written by
report/codol_compare.py): for each network, the median push-response distance to the other 15 networks of its own
model set ("typicality"; low = close to the middle of its set). Each seed gets the larger of its two networks' ranks
within their sets (0 = most typical); the seed with the smallest such rank is used (ties: smaller sum of ranks).

Rollouts: scripts/codol_measure.py unchanged (its Runner trial loop, start states, deterministic policy, nominal arm,
10 ms steps, go cue at step 20). The centre-out trials ("co": 8 targets 10 cm from the central posture) and the pushed
centre-out trials ("co_push": the same 8 targets x 8 push directions x 2 onsets; PUSH_N = 10 N on the hand for
PUSH_STEPS = 5 steps = 50 ms, onset at step 8 = 120 ms before the go cue, or step 60 = 400 ms after it) are rolled out
for the full T = 500 steps, with the muscle activations recorded in addition to the commands. Check: the first
T_SAVE = 150 steps of hand and commands must equal the saved recordings results/motornet/codol/<run>.npz.

Writes results/motornet/paper_figs/fig1a_traces.npz.
    python scripts/fig1_example_reach.py
"""
from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import codol_measure as cm  # noqa: E402

DIST = ROOT / "results/motornet/codol/distances_project.npz"
REC = ROOT / "results/motornet/codol"
OUT = ROOT / "results/motornet/paper_figs/fig1a_traces.npz"
CELLS = {"rl": "codol", "sl": "codol-sl"}
SEEDS = list(range(16))


def within_matrix(npz, m, g):
    """16 x 16 symmetric matrix of measure m within group g (pairs stored once, i < j, row-major)."""
    v, M, k = npz[f"{m}|{g}|{g}"], np.full((16, 16), np.nan), 0
    for i in SEEDS:
        for j in SEEDS:
            if j <= i:
                continue
            M[i, j] = M[j, i] = v[k]
            k += 1
    assert k == len(v)
    return M


def choose_seed():
    npz = np.load(DIST)
    typ, rank = {}, {}
    for g in CELLS:
        M = within_matrix(npz, "push", g)
        typ[g] = np.nanmedian(M, 1)                             # median distance to the other 15
        rank[g] = np.argsort(np.argsort(typ[g]))                # 0 = most typical
    worst = np.maximum(rank["rl"], rank["sl"])
    order = sorted(SEEDS, key=lambda s: (worst[s], rank["rl"][s] + rank["sl"][s]))
    s = order[0]
    info = dict(seed=int(s), rule=__doc__.split("Seed choice")[1].split("Rollouts")[0].strip(),
                typicality={g: typ[g].tolist() for g in CELLS}, rank={g: rank[g].tolist() for g in CELLS},
                set_median_typicality={g: float(np.median(typ[g])) for g in CELLS})
    return s, info


def main():
    import jax
    import jax.numpy as jp
    from rnn_sysid import mn_arm, mn_env

    seed, info = choose_seed()
    print(json.dumps(dict(stage="fig1_example_reach", seed=seed, rank_rl=info["rank"]["rl"][seed],
                          rank_sl=info["rank"]["sl"][seed], PUSH_N=cm.PUSH_N, PUSH_STEPS=cm.PUSH_STEPS,
                          PUSH_ON=cm.PUSH_ON, GO=cm.GO, T=cm.T, jax=jax.__version__,
                          devices=[str(d) for d in jax.devices()], host=platform.node(),
                          matmul_precision=str(jax.config.jax_default_matmul_precision),
                          slurm_job=os.environ.get("SLURM_JOB_ID"))), flush=True)
    forces, base, meta = cm.build_trials()
    names = ["co", "co_push"]
    out = dict(seed=seed, push_N=cm.PUSH_N, push_steps=cm.PUSH_STEPS, push_on_start=cm.PUSH_ON["start"],
               push_on_hold=cm.PUSH_ON["hold"], go_step=cm.GO, dt_s=cm.DT, push_dirs=cm.push_dirs(),
               co_push_meta=np.array([f"{ph}|{t}|{d}" for ph, t, d in meta]),
               seed_choice_json=np.array(json.dumps(info)),
               muscle_pairs=np.array(cm.PAIRS))
    for g, cell in CELLS.items():
        run = cm.run_name(cell, seed)
        (norm, pol, _), nets, env, _ = mn_env.load_checkpoint(cm.CKPT / run)
        R = cm.Runner(env, nets)
        dist = nets.parametric_action_distribution
        n = int(nets.rnn_hidden_size)
        params = (norm, pol)

        def trial(params, st0, force):
            def step(carry, f):
                s, h = carry
                s = s.replace(data=s.data.replace(hand_force=f))
                logits, h2 = nets.policy_network.apply(params[0], params[1], {"state": s.obs["state"]}, h)
                u = dist.mode(logits)
                s2 = env.step(s, u)
                pos, _ = mn_arm.hand(env.arm, s2.data.qpos, s2.data.qvel)
                return (s2, h2), dict(u=u, act=s2.data.act, hand=pos, q=s2.data.qpos)
            return jax.lax.scan(step, (st0, jp.zeros(n)), force)[1]

        run_b = jax.jit(jax.vmap(trial, in_axes=(None, 0, 0)))
        rand, co, targets, center = cm.start_states(R)
        for k in names:
            st0 = cm.gather(rand, co, base[k])
            o = jax.tree_util.tree_map(np.asarray, run_b(params, st0, jp.asarray(forces[k], jp.float32)))
            hand0 = np.asarray(jax.vmap(env.hand_xy)(st0.data))[:, None]
            q0 = np.asarray(st0.data.qpos)[:, None]
            act0 = np.asarray(st0.data.act)[:, None]
            out[f"{g}__{k}__hand"] = np.concatenate([hand0, o["hand"]], 1).astype(np.float32)   # [N, T+1, 2] m
            out[f"{g}__{k}__q"] = np.concatenate([q0, o["q"]], 1).astype(np.float32)            # [N, T+1, 2] rad
            out[f"{g}__{k}__act"] = np.concatenate([act0, o["act"]], 1).astype(np.float32)      # [N, T+1, 6]
            out[f"{g}__{k}__u"] = o["u"].astype(np.float32)                                     # [N, T, 6]
            # check against the saved recordings of scripts/codol_measure.py
            z = np.load(REC / f"{run}.npz")
            dh = np.abs(out[f"{g}__{k}__hand"][:, :cm.T_SAVE + 1] - z[f"{k}__hand"]).max()
            du = np.abs(out[f"{g}__{k}__u"][:, :cm.T_SAVE] - z[f"{k}__u"]).max()
            out[f"check__{g}__{k}__max_abs_hand_m"], out[f"check__{g}__{k}__max_abs_u"] = dh, du
            print(f"{run} {k}: {o['u'].shape[0]} trials; vs saved recording max|d hand| {dh:.2e} m, "
                  f"max|d u| {du:.2e}", flush=True)
        out["co_targets"], out["co_center"] = np.asarray(targets), np.asarray(center)
        out[f"{g}__run"] = np.array(run)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **out)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
