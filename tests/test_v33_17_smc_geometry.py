import pandas as pd
import pytest

from trading_system.strategy_v33.smc_rules import (
    _PivotCache, _select_smc_targets, _sweep_stop, _evaluate_optional_targets, generate_smc_setups
)


def _cache(rows):
    return _PivotCache([(pd.Timestamp(a), pd.Timestamp(p), float(v)) for a,p,v in rows])


def test_tp1_uses_nearest_opposing_m5_m15_swing_at_fvg_time():
    ts = pd.Timestamp("2026-01-01T10:00:00Z")
    m5 = _cache([(ts, ts-pd.Timedelta(minutes=10), 101.2), (ts, ts-pd.Timedelta(minutes=5), 105.0)])
    m15 = _cache([(ts, ts-pd.Timedelta(minutes=15), 102.0)])
    h1 = _cache([(ts, ts-pd.Timedelta(hours=1), 108.0)])
    tp1,tp2,tp3 = _select_smc_targets(pd.DataFrame(), "bullish", int(ts.value), 100.0, m5,m15,h1)
    assert tp1 == pytest.approx(101.2)
    assert tp2 == pytest.approx(108.0)
    assert tp3 is None


def test_target_selection_uses_fvg_time_not_sweep_time():
    sweep = pd.Timestamp("2026-01-01T09:00:00Z")
    fvg = pd.Timestamp("2026-01-01T10:00:00Z")
    m5 = _cache([
        (sweep, sweep-pd.Timedelta(minutes=5), 105.0),
        (fvg, fvg-pd.Timedelta(minutes=5), 103.0),
    ])
    empty = _cache([])
    tp1_old,_,_ = _select_smc_targets(pd.DataFrame(), "bullish", int(sweep.value), 100.0, m5,empty,empty)
    tp1_new,_,_ = _select_smc_targets(pd.DataFrame(), "bullish", int(fvg.value), 100.0, m5,empty,empty)
    assert tp1_old == pytest.approx(105.0)
    assert tp1_new == pytest.approx(103.0)


def test_tp3_requires_tp2():
    result = _evaluate_optional_targets("bullish", 100.0, 1.0, 101.0, None, 103.0, min_tp1_r=1.0)
    assert result["rejection_reason"] == "tp3_requires_tp2"
    assert result["tp1_available"] and not result["tp2_available"] and not result["tp3_available"]


def test_structural_sweep_stop_is_not_fixed_pips():
    assert _sweep_stop(2600.0, "bullish", 0.25) == pytest.approx(2599.75)
    assert _sweep_stop(2600.0, "bearish", 0.25) == pytest.approx(2600.25)


def test_generate_defaults_remain_fvg_origin():
    import inspect
    sig = inspect.signature(generate_smc_setups)
    assert sig.parameters["entry_model"].default == "fvg_origin"
    assert sig.parameters["fvg_entry_fraction"].default == pytest.approx(0.0)
