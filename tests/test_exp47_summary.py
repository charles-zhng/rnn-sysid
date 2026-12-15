"""Checks of the exp_47 summarising code (checkpoint selection, medians / quartiles over seeds) on synthetic input."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import exp47_cocontraction_ckpt as e47  # noqa: E402


def test_select_checkpoints_rl_spacing():
    total = 6000
    steps = list(range(200, 6001, 200))            # 30 saved steps, the last one equal to the total
    sel = e47.select_checkpoints(steps, total)
    assert sel[0] == ("params_init.pkl", 0, 0.0)
    assert sel[-1] == ("params_final.pkl", total, 1.0)
    assert [s for _, s, _ in sel[1:-1]] == [600, 1200, 1800, 2400, 3000, 3600, 4200, 4800, 5400]
    assert all(f == f"params_step_{s}.pkl" for f, s, _ in sel[1:-1])


def test_select_checkpoints_nearest_tie_and_dedup():
    # supervised-like: every 1000 of 15000 updates; 0.1 x 15000 = 1500 is a tie -> the earlier (1000)
    sel = e47.select_checkpoints(list(range(1000, 15001, 1000)), 15000)
    assert [s for _, s, _ in sel[1:-1]] == [1000, 3000, 4000, 6000, 7000, 9000, 10000, 12000, 13000]
    # few saved steps: duplicates are dropped, the total is never used as an intermediate checkpoint
    sel = e47.select_checkpoints([500, 1000], 1000)
    assert [s for _, s, _ in sel] == [0, 500, 1000]
    assert sel[-1][0] == "params_final.pkl"


def test_summarize_medians_quartiles():
    rng = np.random.default_rng(0)
    vals = rng.normal(size=(5, 3))                 # 5 seeds x 3 checkpoints
    per_seed = {s: [dict(fraction_of_run=i / 2, x=i, cocontraction_pre_go=float(vals[s, i]),
                         episode_reward=float(-vals[s, i]), ended=None) for i in range(3)] for s in range(5)}
    out = e47.summarize(per_seed)
    assert len(out) == 3
    for i, row in enumerate(out):
        assert row["n_seeds"] == 5
        c = row["cocontraction_pre_go"]
        assert np.isclose(c["median"], np.median(vals[:, i]))
        assert np.isclose(c["q1"], np.percentile(vals[:, i], 25))
        assert np.isclose(c["q3"], np.percentile(vals[:, i], 75))
        assert np.isclose(row["episode_reward"]["median"], -np.median(vals[:, i]))
        assert "ended" not in row                  # None values are skipped
        assert row["fraction_of_run"]["median"] == i / 2


def test_summarize_rejects_unequal_counts():
    per_seed = {0: [dict(fraction_of_run=0.0)], 1: [dict(fraction_of_run=0.0), dict(fraction_of_run=1.0)]}
    try:
        e47.summarize(per_seed)
    except AssertionError:
        return
    raise AssertionError("unequal checkpoint counts were accepted")
