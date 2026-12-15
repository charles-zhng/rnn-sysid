"""Experiment 48, figure 2 panel C helper (read only, CPU): the task 2 push-response signature (report/codol_compare.py
`push`: per centre-out push trial, hand displacement in cm [25 steps x 2] then command change [25 steps x 6], for
2 phases x 8 targets x 8 push directions) split into its time course, per network, on the training arm (model set,
results/motornet/codol/sig) and on each test arm (results/motornet/exp48/scale<S>/sig). Also the assignment counts
when only the hand part or only the command part is compared (same rule as scripts/exp48_task2_four_arms.py).

Writes results/motornet/exp48/task2_push_profiles.json.
    python scripts/exp48_task2_push_profiles.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for sub in ("scripts", "report", "experiments"):
    sys.path.insert(0, str(ROOT / sub))
import analyze_exp36 as a36  # noqa: E402
import codol_measure as cm  # noqa: E402
import exp48_task2_four_arms as x48  # noqa: E402

R = cm.RESP
PHASES = list(cm.PUSH_ON)        # start, hold (64 trials each, in this order)


def split(sig):
    """push signature -> hand [2 phases, 64 trials, R, 2] (cm), command change [2, 64, R, 6]."""
    v = sig["push"].reshape(2 * 64, R * 2 + R * 6)
    return v[:, :R * 2].reshape(2, 64, R, 2), v[:, R * 2:].reshape(2, 64, R, 6)


def profiles(sig):
    h, u = split(sig)
    out = {}
    for p, ph in enumerate(PHASES):
        out[f"{ph}_hand_cm"] = np.linalg.norm(h[p], axis=-1).mean(0).tolist()          # mean over trials of |dh|
        out[f"{ph}_command"] = np.linalg.norm(u[p], axis=-1).mean(0).tolist()           # mean over trials of |du|
    out["hand_rss"] = float(np.sqrt((h ** 2).sum()))
    out["command_rss"] = float(np.sqrt((u ** 2).sum()))
    return out


def main():
    nets = [(g, s) for g in x48.CELLS for s in x48.SEEDS]
    runs = [cm.run_name(x48.CELLS[g], s) for g, s in nets]
    labels, seeds = [g for g, _ in nets], [s for _, s in nets]
    cand = {r: dict(np.load(x48.NOMINAL_SIG / f"{r}.npz")) for r in runs}
    res = {"phases": PHASES, "resp_steps": R, "dt_ms": 10, "networks": runs, "learner": labels,
           "model_set_training_arm": {r: profiles(cand[r]) for r in runs}, "arms": {}}
    for s in x48.SCALES:
        tst = {r: dict(np.load(x48.scale_dir(s) / "sig" / f"{r}.npz")) for r in runs}
        arm = {"test": {r: profiles(tst[r]) for r in runs}, "confusion_by_part": {}}
        for part in ("hand", "command", "both"):
            D = np.full((32, 32), np.nan)
            for i, ri in enumerate(runs):
                hi, ui = split(tst[ri])
                for j, rj in enumerate(runs):
                    if seeds[i] == seeds[j]:
                        continue
                    hj, uj = split(cand[rj])
                    a = {"hand": hi, "command": ui, "both": tst[ri]["push"]}[part]
                    b = {"hand": hj, "command": uj, "both": cand[rj]["push"]}[part]
                    D[i, j] = a36.e5.d_euclid(a, b)
            j = a36.nearest(D, seeds, seeds)
            arm["confusion_by_part"][part] = {f"{t}->{a}": int(sum(1 for i in range(32) if labels[i] == t and
                                                                  labels[j[i]] == a)) for t in x48.CELLS for a in x48.CELLS}
        res["arms"][f"{s:g}"] = arm
        med = lambda g, k: float(np.median([arm["test"][r][k] for r, l in zip(runs, labels) if l == g]))
        print(f"s={s:g} by part {arm['confusion_by_part']} | hand rss RL {med('rl', 'hand_rss'):.2f} SL "
              f"{med('sl', 'hand_rss'):.2f} | command rss RL {med('rl', 'command_rss'):.2f} SL "
              f"{med('sl', 'command_rss'):.2f}", flush=True)
        for g in ("rl", "sl"):
            for k in ("start_hand_cm", "hold_hand_cm", "start_command", "hold_command"):
                v = np.median([arm["test"][r][k] for r, l in zip(runs, labels) if l == g], 0)
                print(f"    {g} {k:14s} {np.round(v, 3).tolist()}", flush=True)
    for g in ("rl", "sl"):
        for k in ("start_hand_cm", "hold_hand_cm", "start_command", "hold_command"):
            v = np.median([res["model_set_training_arm"][r][k] for r, l in zip(runs, labels) if l == g], 0)
            print(f"model set {g} {k:14s} {np.round(v, 3).tolist()}", flush=True)
    out = x48.OUT / "task2_push_profiles.json"
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
