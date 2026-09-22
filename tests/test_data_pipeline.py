import pandas as pd

from trading_system.data.aggregator import aggregate_bars
from trading_system.data.validator import validate_ohlc


def sample_m1():
    ts = pd.date_range("2026-01-05 00:00:00", periods=10, freq="min", tz="UTC")
    return pd.DataFrame({
        "timestamp": ts,
        "open": range(100, 110),
        "high": range(101, 111),
        "low": range(99, 109),
        "close": range(100, 110),
        "tick_volume": [1] * 10,
        "spread": [2] * 10,
        "real_volume": [0] * 10,
    })


def test_validator_accepts_clean_data():
    report = validate_ohlc(sample_m1())
    assert report.is_valid
    assert report.rows == 10


def test_validator_accepts_recurring_session_break():
    day1a = pd.date_range("2026-02-03 00:00:00", periods=60, freq="min", tz="UTC")
    day1b = pd.date_range("2026-02-03 01:30:00", "2026-02-03 23:59:00", freq="min", tz="UTC")
    day2a = pd.date_range("2026-02-04 00:00:00", periods=60, freq="min", tz="UTC")
    day2b = pd.date_range("2026-02-04 01:30:00", "2026-02-04 23:59:00", freq="min", tz="UTC")
    ts = day1a.append(day1b).append(day2a).append(day2b)
    df = pd.DataFrame({
        "timestamp": ts,
        "open": 100.0,
        "high": 101.0,
        "low": 99.0,
        "close": 100.5,
        "tick_volume": 1,
        "spread": 2,
        "real_volume": 0,
    })
    report = validate_ohlc(df)
    assert report.missing_timestamps == 2
    assert report.expected_session_gaps == 2
    assert report.unexpected_gaps == 0
    assert report.is_valid


def test_validator_rejects_unexpected_gap():
    first = pd.date_range("2026-02-05 00:00:00", periods=60, freq="min", tz="UTC")
    second = pd.date_range("2026-02-05 04:00:00", periods=60, freq="min", tz="UTC")
    ts = first.append(second)
    df = pd.DataFrame({
        "timestamp": ts,
        "open": 100.0,
        "high": 101.0,
        "low": 99.0,
        "close": 100.5,
        "tick_volume": 1,
        "spread": 2,
        "real_volume": 0,
    })
    report = validate_ohlc(df)
    assert report.missing_timestamps == 1
    assert report.unexpected_gaps == 1
    assert not report.is_valid


def test_aggregator_builds_m5():
    out = aggregate_bars(sample_m1(), "M5")
    assert len(out) == 2
    assert out.loc[0, "open"] == 100
    assert out.loc[0, "high"] == 105
    assert out.loc[0, "low"] == 99
    assert out.loc[0, "close"] == 104
    assert out.loc[0, "tick_volume"] == 5
    assert int(out.loc[0, "m1_count"]) == 5
    assert bool(out.loc[0, "is_complete"])


def test_aggregator_marks_incomplete_session_bar():
    # Establish a normal recurring 5-minute bucket, then remove one M1 bar
    # from a later occurrence of the same weekday/time bucket.
    base1 = pd.date_range("2026-02-05 00:00:00", periods=5, freq="min", tz="UTC")
    base2 = pd.date_range("2026-02-12 00:00:00", periods=4, freq="min", tz="UTC")
    ts = base1.append(base2)
    df = pd.DataFrame({
        "timestamp": ts,
        "open": [100.0] * len(ts),
        "high": [101.0] * len(ts),
        "low": [99.0] * len(ts),
        "close": [100.5] * len(ts),
        "tick_volume": [1] * len(ts),
        "spread": [2] * len(ts),
        "real_volume": [0] * len(ts),
    })
    out = aggregate_bars(df, "M5")
    assert len(out) == 2
    assert set(out["expected_m1_count"]) == {5}
    assert int(out.loc[0, "m1_count"]) == 5
    assert bool(out.loc[0, "is_complete"])
    assert int(out.loc[1, "m1_count"]) == 4
    assert not bool(out.loc[1, "is_complete"])


def test_aggregator_uses_feed_derived_expected_counts_for_d1():
    rows = []
    for day in pd.date_range("2026-02-02", periods=3, freq="D", tz="UTC"):
        ts = pd.date_range(day, periods=1380, freq="min", tz="UTC")
        rows.append(ts)
    ts = rows[0].append(rows[1]).append(rows[2])
    df = pd.DataFrame({
        "timestamp": ts,
        "open": 100.0,
        "high": 101.0,
        "low": 99.0,
        "close": 100.5,
        "tick_volume": 1,
        "spread": 2,
        "real_volume": 0,
    })
    out = aggregate_bars(df, "D1")
    assert len(out) == 3
    assert set(out["expected_m1_count"]) == {1380}
    assert out["is_complete"].all()
