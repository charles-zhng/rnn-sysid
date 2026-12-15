"""exp_50 / exp_51 summary (report/exp50_51_summary.py) and the exp_50 checkpoint plan
(report/codol_ladder_checkpoints.py --set exp50)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "report"))


def synthetic(rng, shift):
    """16 x 16 distance matrices with NaN on the diagonal (same seed), rows = test networks."""
    Ms = rng.uniform(1, 2, (16, 16)) + shift
    Mr = rng.uniform(1, 2, (16, 16))
    np.fill_diagonal(Ms, np.nan)
    np.fill_diagonal(Mr, np.nan)
    return Ms, Mr


def test_per_network_position_by_hand():
    import exp50_51_summary as es
    rng = np.random.default_rng(1)
    Ms, Mr = synthetic(rng, 0.0)
    pos = es.per_network_position(Ms, Mr)
    for i in range(16):
        keep = [j for j in range(16) if j != i]
        dS, dR = np.median(Ms[i, keep]), np.median(Mr[i, keep])
        assert np.isclose(pos[i], dS / (dS + dR), rtol=1e-12)
    # a network at equal median distance sits at 0.5; nearer the supervised set -> below 0.5
    M = np.ones((16, 16))
    np.fill_diagonal(M, np.nan)
    assert np.allclose(es.per_network_position(M, M), 0.5)
    assert np.all(es.per_network_position(0.5 * M, M) < 0.5)


def test_set_position_equals_codol_ladder_rule():
    import exp50_51_summary as es
    from codol_ladder import c2
    rng = np.random.default_rng(2)
    for shift in (0.0, 0.7):
        Ms, Mr = synthetic(rng, shift)
        dS, dR = c2.stats(c2.vals(Ms, False))["median"], c2.stats(c2.vals(Mr, False))["median"]
        assert es.set_position(Ms, Mr) == pytest.approx(dS / (dS + dR), rel=1e-12)


def test_end_set_matrices_reproduce_end_positions():
    """codol-sl / codol rows from distances_project.npz give the end positions saved in ladder_nocritic_project.json."""
    import exp50_51_summary as es
    npz = np.load(es.cl.RES / "distances_project.npz")
    saved = json.loads((es.cl.RES / "ladder_nocritic_project.json").read_text())["position"]
    for m in es.DIST:
        Ms, Mr = es.matrices("codol-sl", m, None, npz)
        assert np.isclose(es.set_position(Ms, Mr), saved[m]["supervised"], rtol=1e-9)
        Ms, Mr = es.matrices("codol", m, None, npz)
        assert np.isclose(es.set_position(Ms, Mr), saved[m]["RL"], rtol=1e-9)


def test_position_entry_and_linear_position():
    import exp50_51_summary as es
    rng = np.random.default_rng(3)
    Ms, Mr = synthetic(rng, 5.0)          # far from supervised, near RL
    e = es.position_entry(Ms, Mr)
    assert set(e) == {"per_network", "set_level", "set_level_ci95", "nearest_rl", "n"}
    assert e["nearest_rl"] == 16 and e["n"] == 16
    assert e["set_level"] > 0.5 and e["per_network"]["median"] > 0.5
    assert len(e["per_network"]["values"]) == 16
    assert e["per_network"]["q25"] <= e["per_network"]["median"] <= e["per_network"]["q75"]
    lo, hi = e["set_level_ci95"]
    assert lo <= e["set_level"] <= hi
    lp = es.linear_position([1.0, 3.0, 2.0], 1.0, 3.0)
    assert np.allclose(lp, [0.0, 1.0, 0.5])


def test_missing_seeds_fail_clearly(monkeypatch, tmp_path):
    import exp50_51_summary as es
    monkeypatch.setitem(es.EXPS["50"]["new"], "codol-does-not-exist", "test cell")
    with pytest.raises(SystemExit, match="MISSING"):
        es.summarize("50", ["codol-does-not-exist"], tmp_path / "s.json")
    assert not (tmp_path / "s.json").exists()


def test_exp50_plan_converts_env_steps_to_updates():
    """Update-unit cells: env-step targets / 512,000 -> nearest saved update (pglin as stand-in for pgcritic)."""
    import codol_ladder_checkpoints as lc
    pl = lc.plan({"codol-fs0.2-pglin": ("no critic", 512_000)}, lc.LONG_TARGETS)["codol-fs0.2-pglin"]
    assert [p[0] for p in pl] == [9000, 12000, 23000, 47000, 70000, 84000, 93500]
    assert pl[-1][2] is None and pl[-1][1] == 1.0
    for (step, _, _), t in zip(pl[:-1], lc.LONG_TARGETS):
        assert abs(step * 512_000 - t) <= 500 * 512_000
    # env-step cells are unchanged: same checkpoints as critic_long_project.json (exp_46)
    ck46 = json.loads(lc.LONG_OUT.read_text())["learners"][lc.LONG]["points"]
    assert [p[0] for p in lc.plan(lc.LONG_LEARNERS, lc.LONG_TARGETS)[lc.LONG]] == [p["step"] for p in ck46]
    assert set(lc.EXP50_LEARNERS) == {"codol-fs0.2-pgcritic", "codol-fs0.2-a2c-lam1-lr1e-3-48e9"}
    assert lc.EXP50_LEARNERS["codol-fs0.2-pgcritic"][1] == 512_000
