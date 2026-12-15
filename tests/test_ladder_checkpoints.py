"""exp_43 follow-up (report/codol_ladder_checkpoints.py): checkpoint choice across training."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "report"))


def test_pick_checkpoints_nearest_and_excludes_final():
    import codol_ladder_checkpoints as lc
    files = [f"params_step_{k * 1000}.pkl" for k in range(1, 94)] + ["params_step_74800.pkl", "params_final.pkl",
                                                                     "params_init.pkl"]
    assert lc.pick_checkpoints(files, 93500) == [9000, 23000, 47000, 70000, 84000]
    files = [f"params_step_{k * 10}.pkl" for k in range(1, 31)]
    # 0.25 x 300 = 75 is a tie between 70 and 80 -> the earlier one; the final step (300) is never picked
    assert lc.pick_checkpoints(files, 300, (0.1, 0.25, 1.0)) == [30, 70, 290]


def test_plan_long_targets_in_env_steps():
    """exp_46: checkpoints nearest the requested env steps (saved every 2.0028e8), then the final run."""
    import codol_ladder_checkpoints as lc
    pl = lc.plan(lc.LONG_LEARNERS, lc.LONG_TARGETS)
    pts = pl[lc.LONG]
    assert len(pts) == len(lc.LONG_TARGETS) + 1 and pts[-1][2] is None and pts[-1][0] == 48_066_723_840
    for (step, _, tg), t in zip(pts[:-1], lc.LONG_TARGETS):
        assert abs(step - t) <= 1.002e8 and tg == f"{lc.LONG}-ck{step}"
        for s in lc.cl.SEEDS:
            assert (lc.cl.CK / lc.cc.run_name(lc.LONG, s) / f"params_step_{step}.pkl").exists()


def test_plan_on_saved_runs():
    import codol_ladder_checkpoints as lc
    pl = lc.plan()
    assert set(pl) == set(lc.LEARNERS)
    for cell, pts in pl.items():
        assert len(pts) == len(lc.FRACTIONS) + 1 and pts[-1][1] == 1.0 and pts[-1][2] is None
        fr = [f for _, f, _ in pts]
        assert fr == sorted(fr) and all(abs(f - t) < 0.06 for f, t in zip(fr, lc.FRACTIONS))
        for step, _, _ in pts[:-1]:
            for s in lc.cl.SEEDS:
                assert (lc.cl.CK / lc.cc.run_name(cell, s) / f"params_step_{step}.pkl").exists()
