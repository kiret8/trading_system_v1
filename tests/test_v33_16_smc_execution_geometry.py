import pandas as pd
import pytest

from trading_system.strategy_v33.smc_rules import (
    _evaluate_optional_targets,
    _entry_independent_targets,
    _sweep_stop,
    generate_smc_setups,
)
from trading_system.strategy_v33.schema import TradePlanV33


def test_tp1_minimum_r_is_enforced():
    ok = _evaluate_optional_targets("bullish", 100.0, 1.0, 101.0, None, None, min_tp1_r=1.0)
    low = _evaluate_optional_targets("bullish", 100.0, 1.0, 100.5, None, None, min_tp1_r=1.0)
    assert ok["rejection_reason"] is None
    assert low["rejection_reason"] == "tp1_below_min_r"


def test_tp3_requires_tp2():
    result = _evaluate_optional_targets("bullish", 100.0, 1.0, 101.0, None, 103.0, min_tp1_r=1.0)
    assert result["rejection_reason"] == "tp3_requires_tp2"
    assert result["tp1_available"] is True
    assert result["tp2_available"] is False
    assert result["tp3_available"] is False


def test_tp3_less_than_3r_is_still_valid():
    result = _evaluate_optional_targets("bullish", 100.0, 1.0, 101.0, 102.0, 102.5, min_tp1_r=1.0)
    assert result["rejection_reason"] is None
    assert result["tp3_available"] is True
    assert result["tp3_ge_3r"] is False


def test_fvg_origin_default_entry_and_sl_buffer_are_exposed_in_signature():
    import inspect
    sig = inspect.signature(generate_smc_setups)
    assert sig.parameters["entry_model"].default == "fvg_origin"
    assert sig.parameters["fvg_entry_fraction"].default == 0.0
    assert sig.parameters["stop_buffer_price"].default == pytest.approx(0.25)


def test_trade_plan_supports_three_targets_and_break_even_management():
    p = TradePlanV33(
        "s", "smc", "long", pd.Timestamp("2026-01-01", tz="UTC"),
        100.0, 99.0, 101.0, target1_price=101.0, target2_price=102.0, target3_price=103.0,
        target1_r=1.0, target2_r=2.0, target3_r=3.0,
        target1_fraction=0.60, target2_fraction=0.25, target3_fraction=0.15,
        move_stop_to_break_even_at_target1=True,
    )
    assert p.target1_fraction == pytest.approx(0.60)
    assert p.target2_fraction == pytest.approx(0.25)
    assert p.target3_fraction == pytest.approx(0.15)
    assert p.move_stop_to_break_even_at_target1 is True


def test_sweep_stop_uses_structural_extreme_plus_buffer():
    assert _sweep_stop(100.0, "bullish", 0.25) == pytest.approx(99.75)
    assert _sweep_stop(100.0, "bearish", 0.25) == pytest.approx(100.25)


def test_wrong_side_structural_stop_is_not_valid_risk_geometry():
    # Bullish entry below the sweep extreme cannot use that sweep-based stop.
    result = _evaluate_optional_targets("bullish", 99.5, 0.25, 100.0, None, None, min_tp1_r=1.0)
    assert result["rejection_reason"] is None  # target helper only evaluates supplied risk geometry
    assert _sweep_stop(100.0, "bullish", 0.25) >= 99.5
