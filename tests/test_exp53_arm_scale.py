"""exp_53 --arm-scale: the arm both trainers train on, and the arm `mn_env.load_checkpoint` gives back for such a run,
equal the arm experiment 48 tested the library on (scripts/exp48_task2_four_arms.py::scaled_arm); the default arm is
unchanged."""

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from rnn_sysid import mn_codol, mn_env, train_supervised as ts

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("m1", "m2", "i1", "i2", "l1", "l2", "damping", "f0", "passive", "lmin", "lmax", "dt", "n_ministeps")
LIB_SL = ROOT / "checkpoints/motornet/2link_muscle_mn/codol_reach/2link_muscle_mn__gru64__codol-sl__s0"


def _exp48():
    spec = importlib.util.spec_from_file_location("exp48", ROOT / "scripts" / "exp48_task2_four_arms.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _exp48_env_arm(s):
    """The arm of the env experiment 48 recorded on: CodolReachEnv(arm=exp48.scaled_arm(s))."""
    return mn_codol.CodolReachEnv(arm=_exp48().scaled_arm(s)).arm


def _same_arm(a, b):
    for f in FIELDS:
        np.testing.assert_array_equal(np.asarray(getattr(a, f)), np.asarray(getattr(b, f)), err_msg=f)


@pytest.mark.parametrize("s", [0.75, 1.0, 1.5, 2.0])
def test_scaled_arm_equals_exp48(s):
    _same_arm(mn_codol.scaled_arm(s), _exp48().scaled_arm(s))
    a, b = mn_codol.scaled_arm(s), mn_codol.CODOL_ARM
    assert a.m1 == b.m1 * s and a.i2 == b.i2 * s and a.l1 == b.l1 and a.damping == b.damping


@pytest.mark.parametrize("s", [1.5, 2.0])
def test_supervised_trains_on_exp48_arm(s):
    env, test_env, _, _, _ = ts.build(64, 100, 0.01, 0.1, 1.0, task="codol", arm_scale=s)
    _same_arm(env.arm, _exp48_env_arm(s))
    _same_arm(test_env.arm, _exp48_env_arm(s))
    env1, _, _, _, _ = ts.build(64, 100, 0.01, 0.1, 1.0, task="codol")
    _same_arm(env1.arm, mn_codol.CodolReachEnv().arm)


@pytest.mark.parametrize("s", [1.5, 2.0])
def test_rl_trains_on_exp48_arm(monkeypatch, s):
    from motor_task_alignment import train as mta_train
    from rnn_sysid import train_variants as tv
    seen = {}
    monkeypatch.setattr(mta_train.env_module, "ReachingEnv", mta_train.env_module.ReachingEnv)
    monkeypatch.setattr(mta_train, "training_wrapper", mta_train.training_wrapper)
    monkeypatch.setattr(mta_train, "main", lambda cfg: seen.setdefault("cfg", cfg))
    monkeypatch.setattr(sys, "argv", ["tv", "--task", "codol", "--regime", "base", "--seed", "100",
                                      "--arm-scale", str(s), "--total-steps", "6000000000", "--entropy-final", "0",
                                      "--ppo", "entropy_final=0.001", "--codol-init", "project"])
    tv.main()
    cfg = seen["cfg"]
    assert cfg.run_name == f"2link_muscle_mn__gru64__codol-m{s:g}__s100"
    assert json.loads(cfg.study_meta)["arm_scale"] == s
    env = mta_train.env_module.ReachingEnv(body_model=tv.BODY, task=mn_codol.TASK, config_overrides={})
    _same_arm(env.arm, _exp48_env_arm(s))
    monkeypatch.setattr(sys, "argv", ["tv", "--regime", "base", "--arm-scale", "2"])
    with pytest.raises(SystemExit):
        tv.main()


@pytest.mark.parametrize("s", [1.5, 2.0])
def test_load_checkpoint_uses_training_arm(tmp_path, s):
    """A run whose config records arm_scale s loads on the scaled arm; an explicit `arm` still wins; a library run
    (no arm_scale) loads on CODOL_ARM as before."""
    d = tmp_path / "run"
    d.mkdir()
    cfg = json.loads((LIB_SL / "config.json").read_text())
    cfg["study"]["arm_scale"] = s
    (d / "config.json").write_text(json.dumps(cfg))
    shutil.copy(LIB_SL / "params_final.pkl", d / "params_final.pkl")
    _, _, env, _ = mn_env.load_checkpoint(d)
    _same_arm(env.arm, _exp48_env_arm(s))
    _, _, env, _ = mn_env.load_checkpoint(d, arm=mn_codol.CODOL_ARM)
    _same_arm(env.arm, mn_codol.CodolReachEnv().arm)
    _, _, env, _ = mn_env.load_checkpoint(LIB_SL)
    _same_arm(env.arm, mn_codol.CodolReachEnv().arm)
