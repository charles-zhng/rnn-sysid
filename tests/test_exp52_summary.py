"""exp_52 summary helpers (report/exp52_summary.py) on synthetic distance matrices."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "report"))
import exp52_summary as es  # noqa: E402

SEEDS = [0, 1, 2, 3]


def _within(n, d):
    W = np.full((n, n), d, float)
    np.fill_diagonal(W, np.nan)
    return W


def test_separation_perfect_and_same_seed_excluded():
    X = np.full((4, 4), 10.0)
    np.fill_diagonal(X, 0.0)                    # same-seed pairs are closest but must be excluded
    r = es.separation(_within(4, 1.0), _within(4, 1.0), X, SEEDS)
    assert r["correct"] == 8 and r["n"] == 8 and r["pct"] == 100.0
    assert r["ci95_pct"][0] == pytest.approx(100 * (0.025 ** (1 / 8)), rel=1e-6)


def test_separation_mixed():
    X = np.full((4, 4), 0.5)                    # every network is nearer to the other learner
    r = es.separation(_within(4, 1.0), _within(4, 1.0), X, SEEDS)
    assert r["correct"] == 0 and r["n"] == 8


def test_positions_and_rescale():
    Ms, Mr = np.full((4, 16), 1.0), np.full((4, 16), 3.0)
    assert es.set_position(Ms, Mr) == pytest.approx(0.25)
    assert es.boot_position(Ms, Mr, np.random.default_rng(0), 50) == pytest.approx([0.25, 0.25])
    assert float(es.rescale(0.25, 0.2, 0.8)) == pytest.approx(0.05 / 0.6)


def test_within_between_ratios():
    X = np.full((4, 4), 2.0)
    np.fill_diagonal(X, np.nan)
    wb = es.within_between(_within(4, 1.0), _within(4, 0.5), X)
    assert wb["ratio within RL / between"] == pytest.approx(0.5)
    assert wb["ratio within supervised / between"] == pytest.approx(0.25)
    assert wb["RL to supervised"]["n_pairs"] == 12 and wb["RL to RL"]["n_pairs"] == 6
