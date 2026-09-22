from __future__ import annotations

import pandas as pd

from trading_system.analysis.market_structure import detect_structure_events, detect_swings, events_to_frame


def _frame() -> pd.DataFrame:
    ts = pd.date_range("2025-01-01", periods=15, freq="h", tz="UTC")
    high = [10, 11, 12, 15, 13, 12, 11, 12, 13, 14, 16, 15, 14, 13, 12]
    low = [9, 9, 10, 11, 10, 9, 7, 9, 10, 11, 12, 13, 12, 11, 10]
    close = [9.5, 10.5, 11.5, 13, 11, 10, 8, 10, 12, 13, 15, 14, 13, 12, 11]
    return pd.DataFrame({"timestamp": ts, "open": close, "high": high, "low": low, "close": close})


def test_swings_have_confirmation_timestamp_after_pivot():
    swings = detect_swings(_frame(), left_bars=2, right_bars=2)
    assert swings
    assert all(s.confirmed_at > s.timestamp for s in swings)


def test_structure_events_are_causal():
    df = _frame()
    swings = detect_swings(df, left_bars=2, right_bars=2)
    events = detect_structure_events(df, swings)
    swing_map = {s.timestamp: s for s in swings}
    assert all(event.timestamp >= swing_map[event.source_swing_timestamp].confirmed_at for event in events)


def test_incomplete_bar_cannot_create_swing():
    ts = pd.date_range("2026-02-01", periods=9, freq="h", tz="UTC")
    df = pd.DataFrame({
        "timestamp": ts,
        "open": [100, 101, 102, 103, 104, 103, 102, 101, 100],
        "high": [101, 102, 105, 104, 106, 104, 103, 102, 101],
        "low": [99, 100, 101, 102, 103, 101, 100, 99, 98],
        "close": [100, 101, 104, 103, 105, 103, 102, 100, 99],
        "is_complete": [True, True, True, False, True, True, True, True, True],
    })
    swings = detect_swings(df, left_bars=1, right_bars=1)
    assert all(s.timestamp != ts[3] for s in swings)


def test_structure_output_contains_protected_levels():
    df = _frame()
    swings = detect_swings(df, 2, 2)
    events = detect_structure_events(df, swings)
    out = events_to_frame(events, swings)
    assert {"prior_trend", "strength", "protected_high", "protected_low"}.issubset(out.columns)
