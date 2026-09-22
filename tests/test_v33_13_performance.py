import pandas as pd

from trading_system.strategy_v33.smc_rules import _PivotCache, _m5_mss_after_sweep_fast


def test_fast_mss_matches_expected_confirmed_pivot_break():
    ts = pd.date_range("2026-01-01 10:00:00+00:00", periods=12, freq="5min")
    rows = []
    for i, t in enumerate(ts):
        rows.append({"timestamp": t, "open": 100+i*0.2, "high": 101+i*0.2, "low": 99+i*0.2, "close": 100+i*0.2})
    pivots = [(ts[8], ts[6], 101.3)]
    cache = _PivotCache(pivots)
    m5_ts = ts.array.asi8
    close = pd.Series([r["close"] for r in rows], dtype=float).to_numpy(copy=True)
    close[8] = 101.2
    close[9] = 102.4
    j, p = _m5_mss_after_sweep_fast(m5_ts, close, 5, "bullish", cache, max_bars=4)
    assert j == 9
    assert p == 0


def test_pivot_cache_is_chronological_and_numeric():
    ts = pd.date_range("2026-01-01", periods=3, freq="h", tz="UTC")
    cache = _PivotCache([(ts[1], ts[0], 100.0), (ts[2], ts[1], 101.0)])
    assert cache.available_ns.tolist() == sorted(cache.available_ns.tolist())
    assert cache.prices.tolist() == [100.0, 101.0]


def test_numpy_close_buffer_is_writable_for_fast_path():
    close = pd.Series([1.0, 2.0, 3.0], dtype=float).to_numpy(copy=True)
    close[1] = 9.0
    assert close.tolist() == [1.0, 9.0, 3.0]


def test_fast_mss_ignores_unconfirmed_or_pre_sweep_pivots():
    ts = pd.date_range("2026-01-01 10:00:00+00:00", periods=14, freq="5min")
    cache = _PivotCache([
        (ts[4], ts[3], 100.5),   # pre-sweep pivot: must be ignored
        (ts[9], ts[7], 101.5),   # post-sweep, confirmed by bar 9
        (ts[12], ts[11], 103.0),  # later pivot, not yet available at bar 10
    ])
    close = pd.Series([100.0] * len(ts), dtype=float).to_numpy(copy=True)
    close[10] = 102.0
    j, p = _m5_mss_after_sweep_fast(ts.array.asi8, close, 5, "bullish", cache, max_bars=6)
    assert j == 10
    assert p == 1


def test_fast_mss_handles_non_monotonic_pivot_and_availability_order():
    """Most-recent formed eligible pivot must not depend on cache row position."""
    ts = pd.date_range("2026-01-01 10:00:00+00:00", periods=16, freq="5min")
    cache = _PivotCache([
        (ts[8], ts[7], 101.0),   # eligible post-sweep pivot
        (ts[9], ts[4], 99.0),    # later confirmation, but older formation; must not mask ts[7]
    ])
    close = pd.Series([100.0] * len(ts), dtype=float).to_numpy(copy=True)
    close[9] = 102.0
    j, p = _m5_mss_after_sweep_fast(ts.array.asi8, close, 5, "bullish", cache, max_bars=6)
    assert j == 9
    assert p == 0
