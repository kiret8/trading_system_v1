import pandas as pd
import pytest

from trading_system.strategy_v33.smc_rules import (
    _entry_independent_targets,
    _evaluate_optional_targets,
    generate_smc_setups,
)


# ---------------------------------------------------------------------------
# V33.15 unit-level tests for the production TP1-required target evaluator.
# These exercise the exact helper generate_smc_setups() calls for every
# accepted/rejected decision, without needing the full historical pipeline.
# ---------------------------------------------------------------------------

def test_tp1_only_is_valid_execution():
    result = _evaluate_optional_targets("bullish", 100.0, 1.0, 101.0, None, None)
    assert result["tp1"] == 101.0 and result["tp1_available"] is True
    assert result["tp2"] is None and result["tp2_available"] is False
    assert result["tp3"] is None and result["tp3_available"] is False
    assert result["rejection_reason"] is None


def test_tp1_and_tp2_are_valid_execution():
    result = _evaluate_optional_targets("bullish", 100.0, 1.0, 101.0, 102.0, None)
    assert result["tp1"] == 101.0 and result["tp1_available"] is True
    assert result["tp2"] == 102.0 and result["tp2_available"] is True
    assert result["tp3"] is None and result["tp3_available"] is False
    assert result["rejection_reason"] is None


def test_tp1_tp2_tp3_are_valid_execution():
    result = _evaluate_optional_targets("bullish", 100.0, 1.0, 101.0, 102.0, 103.0)
    assert result["tp1_available"] is True
    assert result["tp2_available"] is True
    assert result["tp3_available"] is True
    assert result["rejection_reason"] is None


def test_tp1_missing_is_invalid_execution():
    result = _evaluate_optional_targets("bullish", 100.0, 1.0, None, None, None)
    assert result["rejection_reason"] == "tp1_missing"


def test_tp2_missing_is_still_valid_with_tp1_only():
    result = _evaluate_optional_targets("bullish", 100.0, 1.0, 101.0, None, None)
    assert result["tp2_available"] is False
    assert result["rejection_reason"] is None


def test_tp3_missing_is_still_valid_with_tp1_or_tp1_tp2():
    tp1_only = _evaluate_optional_targets("bullish", 100.0, 1.0, 101.0, None, None)
    tp1_tp2 = _evaluate_optional_targets("bullish", 100.0, 1.0, 101.0, 102.0, None)
    assert tp1_only["rejection_reason"] is None
    assert tp1_tp2["rejection_reason"] is None


def test_tp3_below_3r_is_still_valid():
    result = _evaluate_optional_targets("bullish", 100.0, 1.0, 101.0, 102.0, 102.5)
    assert result["tp3_available"] is True
    assert result["tp3_ge_3r"] is False
    assert result["rejection_reason"] is None


@pytest.mark.parametrize(("tp1", "tp2", "tp3", "reason"), [
    (99.0, None, None, "tp1_behind_entry"),
    (101.0, 100.5, None, "tp2_not_beyond_tp1"),
    (101.0, 102.0, 101.5, "tp3_not_beyond_tp2"),
])
def test_target_ordering_violations_are_invalid(tp1, tp2, tp3, reason):
    result = _evaluate_optional_targets("bullish", 100.0, 1.0, tp1, tp2, tp3)
    assert result["rejection_reason"] == reason


def test_targets_are_entry_independent_geometry_only():
    # Fixed target identity is preserved; an entry can invalidate TP1 without reselection.
    near = _evaluate_optional_targets("bullish", 100.0, 1.0, 101.0, 103.0, 110.0)
    far = _evaluate_optional_targets("bullish", 102.5, 3.0, 101.0, 103.0, 110.0)
    assert near["tp3"] == 110.0
    assert far["rejection_reason"] == "tp1_behind_entry"


def test_entry_independent_targets_signature_excludes_entry_price():
    import inspect
    params = list(inspect.signature(_entry_independent_targets).parameters)
    assert "entry" not in params

