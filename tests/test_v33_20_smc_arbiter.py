import pandas as pd
import pytest

from trading_system.strategy_v33.smc_rules import (
    SMCSetup,
    _resolve_smc_execution_overlaps,
    _smc_execution_event_key,
)


def _setup(setup_id, *, direction="bullish", fill="2026-01-01T10:00:00Z", entry=100.0,
           tp1_r=1.0, kind="M15_EQL", sweep_extreme=99.0, tp1=101.0, tp2=None, tp3=None):
    ts = pd.Timestamp(fill)
    return SMCSetup(
        setup_id=setup_id,
        direction=direction,
        setup_time=ts - pd.Timedelta(minutes=30),
        sweep_time=ts - pd.Timedelta(minutes=20),
        shift_time=ts - pd.Timedelta(minutes=5),
        entry_level=entry,
        entry_type="fvg_origin",
        fvg_low=99.5,
        fvg_high=100.0,
        ob_low=None,
        ob_high=None,
        sweep_level=100.0,
        sweep_extreme=sweep_extreme,
        tp1=tp1,
        tp2=tp2,
        tp3=tp3,
        tp1_r=tp1_r,
        tp2_r=None,
        tp3_r=None,
        metadata={
            "m5_fill_time": ts,
            "liquidity_kind": kind,
            "stop": sweep_extreme - 0.25,
        },
    )


def test_execution_event_key_uses_fill_direction_and_entry():
    s = _setup("a")
    assert _smc_execution_event_key(s) == (pd.Timestamp("2026-01-01T10:00:00Z"), "bullish", 100.0)


def test_arbiter_keeps_one_candidate_per_execution_event():
    a = _setup("a", tp1_r=1.05, kind="M15_EQL", sweep_extreme=99.0)
    b = _setup("b", tp1_r=1.50, kind="PDL", sweep_extreme=98.0)
    c = _setup("c", tp1_r=1.20, kind="PWH", sweep_extreme=97.0)
    d = _setup("d", fill="2026-01-01T10:05:00Z", tp1_r=1.10)

    diagnostics = {}
    out = _resolve_smc_execution_overlaps([a, b, c, d], diagnostics=diagnostics)

    assert {x.setup_id for x in out} == {"b", "d"}
    assert diagnostics["arbiter_execution_events"] == 2
    assert diagnostics["arbiter_overlapping_events"] == 1
    assert diagnostics["arbiter_discarded_setups"] == 2
    assert diagnostics["arbiter_rejections"]
    assert next(x for x in out if x.setup_id == "b").metadata["arbiter_selected"] is True


def test_liquidity_priority_is_only_a_tie_breaker_after_tp1_r():
    low_r_pwh = _setup("pwh", tp1_r=1.01, kind="PWH", sweep_extreme=97.0)
    high_r_m15 = _setup("m15", tp1_r=2.00, kind="M15_EQL", sweep_extreme=99.0)
    out = _resolve_smc_execution_overlaps([low_r_pwh, high_r_m15])
    assert len(out) == 1
    assert out[0].setup_id == "m15"


def test_liquidity_priority_breaks_equal_tp1_r():
    pd_l = _setup("pdl", tp1_r=1.0, kind="PDL", sweep_extreme=98.0)
    m15 = _setup("m15", tp1_r=1.0, kind="M15_EQL", sweep_extreme=99.0)
    out = _resolve_smc_execution_overlaps([m15, pd_l])
    assert len(out) == 1
    assert out[0].setup_id == "pdl"


def test_tp3_orphan_is_not_allowed_by_selected_target_logic():
    from trading_system.strategy_v33.smc_rules import _evaluate_optional_targets
    result = _evaluate_optional_targets("bullish", 100.0, 1.0, 101.0, None, 103.0)
    assert result["tp1_available"] is True
    assert result["tp2_available"] is False
    assert result["tp3_available"] is False
    assert result["rejection_reason"] == "tp3_requires_tp2"
