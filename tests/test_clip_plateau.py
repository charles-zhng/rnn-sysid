"""exp_44: PPO clipping limits 0.1 and 0.03 trained longer.

1. The longer cells (`--total-steps L --regime-suffix=-clip<e>-<L>`) differ from `codol-fs0.2` s0 only in clip_eps
   and total_timesteps, and from the exp_42 cell `codol-fs0.2-clip0.03-12e9` s0 only in total_timesteps.
2. report/codol_clip_series.py: `draw` writes the figure to the path it is given (the one-panel plateau figure when
   out["old"] is set, the exp_42 two-panel figure otherwise), and the SERIES entries name the trained cells."""

import dataclasses
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CK = ROOT / "checkpoints/motornet/2link_muscle_mn/codol_reach"
sys.path.insert(0, str(ROOT / "tests"))
from test_clip_series import _capture  # noqa: E402

REF = "2link_muscle_mn__gru64__codol-fs0.2__s0"
REF12 = "2link_muscle_mn__gru64__codol-fs0.2-clip0.03-12e9__s0"


def argv(eps, steps, label):
    return ["--task", "codol", "--regime", "base", "--entropy-final", "0", "--codol-init", "project",
            "--fixed-std", "0.2", "--total-steps", str(steps), f"--regime-suffix=-clip{eps:g}-{label}",
            "--ppo", "entropy_final=0.001", f"clip_eps={eps:g}", "--seed", "0", "--log-policy-change"]


def _changed(cfg, ref):
    from motor_task_alignment import defaults
    saved = json.loads((CK / ref / "config.json").read_text())["ppo_kwargs"]
    res = defaults.resolve_ppo_kwargs(cfg.body_model, dataclasses.asdict(cfg.ppo))
    res["total_timesteps"] = cfg.total_timesteps          # the run's length is set outside cfg.ppo
    return {k for k, v in saved.items() if k != "seed" and res.get(k) != v}, res


@pytest.mark.parametrize("eps,steps,label", [(0.1, 12_000_000_000, "12e9"), (0.1, 24_000_000_000, "24e9"),
                                             (0.03, 24_000_000_000, "24e9"), (0.03, 48_000_000_000, "48e9")])
def test_long_cell_changes_only_clip_and_steps(monkeypatch, tmp_path, eps, steps, label):
    cfg = _capture(monkeypatch, tmp_path, argv(eps, steps, label))
    assert cfg.run_name == REF.replace("codol-fs0.2", f"codol-fs0.2-clip{eps:g}-{label}")
    changed, res = _changed(cfg, REF)
    assert changed == ({"total_timesteps"} if eps == 0.1 else {"total_timesteps", "clip_eps"}), changed
    assert res["total_timesteps"] == steps and res["clip_eps"] == eps
    if eps == 0.03:
        assert _changed(cfg, REF12)[0] == {"total_timesteps"}


def _fake_out(old):
    keys = ["none", "1", "0.1-24e9", "0.1"]
    eps = {"none": 1e9, "1": 1.0, "0.1-24e9": 0.1, "0.1": 0.1}
    pos = {"none": 0.4, "1": 0.5, "0.1-24e9": 0.7, "0.1": 0.74, "RL": 0.83, "supervised": 0.16}
    meas = ("fb_filter", "geometry", "DSA")
    return {"cells": {k: {"cell": k, "clip_eps": eps[k], "label": f"clip {k}"} for k in keys}, "old": old,
            "position": {m: pos for m in meas},
            "position_ci95": {m: {k: [pos[k] - 0.05, pos[k] + 0.05] for k in keys} for m in meas},
            "percent_nearest_rl": {m: {k: {"correct": 16} for k in keys} for m in meas},
            "training": {k: {"n_plateau_ckpt": 16} for k in keys},
            "policy_change": {k: {"kl_mean": {"median": 0.01, "q25": 0.005, "q75": 0.02, "n": 16}} for k in keys}}


@pytest.mark.parametrize("old", [["0.1"], []])
def test_draw_writes_to_given_path(tmp_path, old):
    sys.path.insert(0, str(ROOT / "report"))
    import codol_clip_series as ccs
    path = tmp_path / "figs" / "clip_plateau_project"
    ccs.draw(_fake_out(old), path)
    assert path.with_suffix(".png").stat().st_size > 0 and path.with_suffix(".pdf").exists()


def test_series_names():
    sys.path.insert(0, str(ROOT / "report"))
    import codol_clip_series as ccs
    for k in ("0.1-12e9", "0.1-24e9", "0.03-24e9", "0.03-48e9"):
        cell, eps, _ = ccs.SERIES[k]
        assert cell == f"codol-fs0.2-clip{k}" and eps == float(k.split("-")[0])
