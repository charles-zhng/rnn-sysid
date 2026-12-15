"""exp_54 (equal-settings learner ladder): train_pg.py's --regime-suffix and --matmul-precision options. Defaults must
leave the existing cells' names and the matmul precision unchanged."""

import sys

import jax
import pytest

from rnn_sysid import train_pg as tp


def test_regime_name_defaults_unchanged_and_suffix_appended():
    assert tp.pg_regime_name(0.2, True, False) == "codol-fs0.2-pglin"
    assert tp.pg_regime_name(0.2, False, True) == "codol-fs0.2-pgcritic"
    assert tp.pg_regime_name(0.2, False, False) == "codol-fs0.2-pg"
    assert tp.pg_regime_name(0.2, True, False, 0.02) == "codol-fs0.2-pglin-ac0.02"
    assert tp.pg_regime_name(0.2, True, False, 0.01, "-eq48e9") == "codol-fs0.2-pglin-eq48e9"
    assert tp.pg_regime_name(0.2, False, True, 0.01, "-eq48e9") == "codol-fs0.2-pgcritic-eq48e9"


def _run_main_until_size_check(monkeypatch, extra):
    """main() parses the arguments, applies the precision, builds the env, then stops at the update-count check."""
    monkeypatch.setattr(sys, "argv", ["train_pg", "--seeds", "0", "--total-steps", "1"] + extra)
    with pytest.raises(SystemExit, match="too small"):
        tp.main()


def test_matmul_precision_default_is_highest(monkeypatch):
    jax.config.update("jax_default_matmul_precision", "highest")
    _run_main_until_size_check(monkeypatch, [])
    assert jax.config.jax_default_matmul_precision == "highest"


def test_matmul_precision_unset(monkeypatch):
    try:
        _run_main_until_size_check(monkeypatch, ["--matmul-precision", "unset"])
        assert jax.config.jax_default_matmul_precision is None
    finally:
        jax.config.update("jax_default_matmul_precision", "highest")
