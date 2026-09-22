import pandas as pd
import pytest

from trading_system.strategy_v33.smc_rules import _fvg_entry_price, _entry_candidates, _select_smc_targets, _PivotCache


def test_fvg_origin_is_proximal_boundary_for_bullish_gap():
    assert _fvg_entry_price((100.0, 102.0), "bullish", 0.0) == pytest.approx(102.0)
    assert _fvg_entry_price((100.0, 102.0), "bullish", 0.5) == pytest.approx(101.0)
    assert _fvg_entry_price((100.0, 102.0), "bullish", 1.0) == pytest.approx(100.0)


def test_fvg_origin_is_proximal_boundary_for_bearish_gap():
    assert _fvg_entry_price((98.0, 100.0), "bearish", 0.0) == pytest.approx(98.0)
    assert _fvg_entry_price((98.0, 100.0), "bearish", 0.5) == pytest.approx(99.0)
    assert _fvg_entry_price((98.0, 100.0), "bearish", 1.0) == pytest.approx(100.0)


def test_entry_candidates_use_proximal_fvg_origin():
    bull = _entry_candidates((100.0, 102.0), None, "bullish")
    bear = _entry_candidates((98.0, 100.0), None, "bearish")
    assert bull["fvg_origin"] == pytest.approx(102.0)
    assert bear["fvg_origin"] == pytest.approx(98.0)
    assert bull["fvg_ce"] == pytest.approx(101.0)
    assert bear["fvg_ce"] == pytest.approx(99.0)


def test_tp1_does_not_use_micro_swing_inside_entry_fvg():
    ts = pd.Timestamp("2026-01-01T10:00:00Z")
    # 100.5 is above entry but still inside the bullish FVG [100, 102].
    # 103.0 is the first meaningful opposing swing beyond the FVG.
    m5 = _PivotCache([
        (ts, ts - pd.Timedelta(minutes=5), 100.5),
        (ts, ts - pd.Timedelta(minutes=10), 103.0),
    ])
    empty = _PivotCache([])
    tp1, tp2, tp3 = _select_smc_targets(
        pd.DataFrame(), "bullish", int(ts.value), 102.0, m5, empty, empty,
        fvg_low=100.0, fvg_high=102.0,
    )
    assert tp1 == pytest.approx(103.0)
    assert tp2 is None
    assert tp3 is None


def test_tp1_selects_first_viable_swing_at_minimum_r_not_first_micro_swing():
    ts = pd.Timestamp("2026-01-01T10:00:00Z")
    m5 = _PivotCache([
        (ts, ts - pd.Timedelta(minutes=20), 102.20),  # opposing but < 1R
        (ts, ts - pd.Timedelta(minutes=10), 103.20),  # first opposing swing >= 1R
    ])
    empty = _PivotCache([])
    tp1, tp2, tp3 = _select_smc_targets(
        pd.DataFrame(), "bullish", int(ts.value), 102.0, m5, empty, empty,
        fvg_low=100.0, fvg_high=102.0, risk=1.0, min_tp1_r=1.0,
    )
    assert tp1 == pytest.approx(103.20)
    assert tp2 is None
    assert tp3 is None


def test_tp1_minimum_r_filter_is_directional_for_bearish():
    ts = pd.Timestamp("2026-01-01T10:00:00Z")
    m5 = _PivotCache([
        (ts, ts - pd.Timedelta(minutes=20), 97.80),  # opposing but < 1R from entry 98
        (ts, ts - pd.Timedelta(minutes=10), 96.80),  # first opposing swing >= 1R
    ])
    empty = _PivotCache([])
    tp1, tp2, tp3 = _select_smc_targets(
        pd.DataFrame(), "bearish", int(ts.value), 98.0, m5, empty, empty,
        fvg_low=98.0, fvg_high=100.0, risk=1.0, min_tp1_r=1.0,
    )
    assert tp1 == pytest.approx(96.80)
    assert tp2 is None
    assert tp3 is None
