"""exp_45: unclipped PPO with the learning-rate schedule divided by k (`--regime-suffix=-noclip-lr<k> --ppo ...
learning_rate=3e-4/k lr_final=1e-5/k`) differs from `codol-fs0.2-noclip` only in learning_rate, lr_final and the run
name, as read from the task file the pilot was submitted with."""

import dataclasses
import json
import shlex
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CK = ROOT / "checkpoints/motornet/2link_muscle_mn/codol_reach"
REF = "2link_muscle_mn__gru64__codol-fs0.2-noclip__s0"
TASKS = ROOT / "jobs/tasks_exp45_pilot.txt"


def _capture(monkeypatch, tmp_path, argv):
    from motor_task_alignment import train as mta_train
    from rnn_sysid import train_variants as tv
    import brax.training.agents.recurrent_ppo.losses as L
    monkeypatch.setattr(L, "compute_rnn_ppo_loss", L.compute_rnn_ppo_loss)   # --log-policy-change patches it
    got = {}
    monkeypatch.setattr(mta_train, "main", lambda cfg: got.setdefault("cfg", cfg))
    monkeypatch.setattr(tv, "CKPT_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["train_variants.py"] + argv)
    tv.main()
    return got["cfg"]


@pytest.mark.parametrize("line", [ln for ln in TASKS.read_text().splitlines() if " --seed 0 " in ln])
def test_lr_cell_changes_only_lr(monkeypatch, tmp_path, line):
    from motor_task_alignment import defaults
    argv = shlex.split(line)[2:]                                   # drop "-m rnn_sysid.train_variants"
    k = int(line.split("-noclip-lr")[1].split()[0])
    saved = json.loads((CK / REF / "config.json").read_text())["ppo_kwargs"]
    cfg = _capture(monkeypatch, tmp_path, argv)
    assert cfg.run_name == REF.replace("codol-fs0.2-noclip", f"codol-fs0.2-noclip-lr{k}")
    assert cfg.total_timesteps == saved["total_timesteps"]
    res = defaults.resolve_ppo_kwargs(cfg.body_model, dataclasses.asdict(cfg.ppo))
    changed = {n for n, v in saved.items() if n not in ("total_timesteps", "seed") and res.get(n) != v}
    assert changed == {"learning_rate", "lr_final"}, changed
    assert res["learning_rate"] == pytest.approx(saved["learning_rate"] / k, rel=1e-5)
    assert res["lr_final"] == pytest.approx(saved["lr_final"] / k, rel=1e-5)
