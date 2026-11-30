from __future__ import annotations

import pandas as pd
import pytest

from trading_system.analysis.price_action import prepare as prepare_price_action
from trading_system.analysis.trendlines import _pivots, detect_trendlines
from trading_system.strategy_v33 import david_paul_reverse
from trading_system.strategy_v33.orchestrator import StrategyOrchestratorV33
from trading_system.strategy_v33.price_action_strategy import (
    PATTERN_TOKENS,
    _detect_raw_patterns,
    _feature_patterns,
)
from trading_system.strategy_v33.trendline_strategy import build_trendline_origins


def _bars(rows, *, start="2025-01-01T00:00:00Z", frequency="5min"):
    timestamps = pd.date_range(start, periods=len(rows), freq=frequency)
    return pd.DataFrame(
        [
            {
                "timestamp": ts,
                "open": row[0],
                "high": row[1],
                "low": row[2],
                "close": row[3],
            }
            for ts, row in zip(timestamps, rows)
        ]
    )


@pytest.mark.parametrize(
    ("family", "rows", "expected_direction"),
    [
        ("PINBAR", [(10.0, 10.4, 8.0, 10.3)], "bullish"),
        (
            "ENGULF",
            [(11.0, 11.2, 9.8, 10.0), (9.8, 11.3, 9.7, 11.2)],
            "bullish",
        ),
        (
            "INSIDE_BREAK",
            [
                (10.0, 12.0, 8.0, 10.0),
                (10.0, 11.0, 9.0, 10.5),
                (12.0, 12.5, 9.8, 12.2),
            ],
            "bullish",
        ),
        (
            "BREAK_RETEST",
            [
                (10.0, 12.0, 9.0, 11.0),
                (12.1, 12.7, 12.0, 12.4),
                (12.4, 12.8, 11.9, 12.3),
            ],
            "bullish",
        ),
    ],
)
def test_raw_price_action_family_positive_cases(family, rows, expected_direction):
    frame = _bars(rows)
    events = _detect_raw_patterns(frame)

    assert (frame.timestamp.iloc[-1], family, expected_direction) in events


@pytest.mark.parametrize(
    ("family", "rows"),
    [
        ("PINBAR", [(10.0, 11.0, 9.5, 10.5)]),
        (
            "ENGULF",
            [(11.0, 11.2, 9.8, 10.0), (10.1, 11.1, 10.0, 10.9)],
        ),
        (
            "INSIDE_BREAK",
            [
                (10.0, 12.0, 8.0, 10.0),
                (10.0, 11.0, 9.0, 10.5),
                (12.0, 12.5, 9.8, 11.9),
            ],
        ),
        (
            "BREAK_RETEST",
            [
                (10.0, 12.0, 9.0, 11.0),
                (12.1, 12.7, 12.0, 12.4),
                (12.4, 12.8, 11.9, 11.9),
            ],
        ),
    ],
)
def test_raw_price_action_family_negative_cases(family, rows):
    frame = _bars(rows)
    events = _detect_raw_patterns(frame)

    assert not any(ts == frame.timestamp.iloc[-1] and name == family for ts, name, _ in events)


@pytest.mark.parametrize(
    ("family", "rows", "column", "should_match"),
    [
        (
            "REJECTION",
            [(10.0, 10.2, 8.0, 10.1)],
            "bullish_rejection",
            True,
        ),
        (
            "REJECTION",
            [(10.4, 10.9, 10.0, 10.5)],
            "bullish_rejection",
            False,
        ),
        (
            "OUTSIDE",
            [(10.0, 11.0, 9.0, 10.2), (10.0, 12.0, 8.0, 10.4)],
            "outside_bar",
            True,
        ),
        (
            "OUTSIDE",
            [(10.0, 11.0, 9.0, 10.2), (10.0, 10.9, 8.1, 10.4)],
            "outside_bar",
            False,
        ),
        (
            "ENGULF",
            [(11.0, 11.2, 9.8, 10.0), (9.8, 11.3, 9.7, 11.2)],
            "engulfing_bullish",
            True,
        ),
        (
            "ENGULF",
            [(11.0, 11.2, 9.8, 10.0), (10.1, 11.1, 10.0, 10.9)],
            "engulfing_bullish",
            False,
        ),
    ],
)
def test_feature_price_action_family_predicates(
    family, rows, column, should_match
):
    prepared = prepare_price_action(_bars(rows))
    row = prepared.iloc[-1]
    matched = any(name == family for name, _ in _feature_patterns(row))

    assert bool(row[column]) is should_match
    assert matched is should_match


def test_price_action_production_pattern_family_vocabulary():
    assert set(PATTERN_TOKENS) == {
        "PINBAR",
        "ENGULF",
        "INSIDE_BREAK",
        "BREAK_RETEST",
        "REJECTION",
        "OUTSIDE",
    }


@pytest.mark.parametrize(
    ("direction", "second_price", "first_k", "second_k", "close", "ema", "prev_ema", "accepted"),
    [
        ("bullish", 97.0, 80.0, 30.0, 101.0, 100.0, 99.0, True),
        ("bullish", 97.0, 80.0, 90.0, 101.0, 100.0, 99.0, False),
        ("bullish", 97.0, 80.0, 30.0, 99.0, 100.0, 99.0, False),
        ("bearish", 103.0, 30.0, 80.0, 99.0, 100.0, 101.0, True),
        ("bearish", 103.0, 30.0, 10.0, 99.0, 100.0, 101.0, False),
    ],
)
def test_david_paul_divergence_and_ema_filter(
    monkeypatch,
    direction,
    second_price,
    first_k,
    second_k,
    close,
    ema,
    prev_ema,
    accepted,
):
    timestamps = pd.date_range("2025-01-01", periods=60, freq="1h", tz="UTC")
    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
        }
    )
    if direction == "bullish":
        frame.loc[20, "low"] = 95.0
        frame.loc[40, "low"] = second_price
        monkeypatch.setattr(david_paul_reverse, "_pivot_lows", lambda _: [20, 40])
        monkeypatch.setattr(david_paul_reverse, "_pivot_highs", lambda _: [])
    else:
        frame.loc[20, "high"] = 105.0
        frame.loc[40, "high"] = second_price
        monkeypatch.setattr(david_paul_reverse, "_pivot_highs", lambda _: [20, 40])
        monkeypatch.setattr(david_paul_reverse, "_pivot_lows", lambda _: [])
    frame.loc[40, "close"] = close

    oscillator = frame[["timestamp", "open", "high", "low", "close"]].copy()
    oscillator["stoch_k"] = 50.0
    oscillator.loc[20, "stoch_k"] = first_k
    oscillator.loc[40, "stoch_k"] = second_k
    oscillator["stoch_d"] = 50.0
    oscillator["ema89"] = 100.0
    oscillator.loc[40, "ema89"] = ema
    oscillator.loc[37, "ema89"] = prev_ema
    monkeypatch.setattr(
        david_paul_reverse, "stochastic_1433", lambda _: oscillator.copy()
    )

    origins = david_paul_reverse.build_reverse_divergence_setups(
        frame, timeframe="H1"
    )

    assert bool(len(origins)) is accepted


def _trend_inputs(closes, *, touches=3, kind="resistance"):
    timestamps = pd.date_range("2025-01-01", periods=len(closes), freq="1h", tz="UTC")
    trend = pd.DataFrame(
        {
            "timestamp": timestamps,
            "trendline_kind": kind,
            "line_value": 100.0,
            "touches": touches,
            "line_start": "a",
            "line_end": "b",
        }
    )
    base = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": closes,
            "high": [value + 0.2 for value in closes],
            "low": [value - 0.2 for value in closes],
            "close": closes,
        }
    )
    return trend, base


def test_trendline_three_pivot_line_is_unavailable_until_third_pivot_confirms():
    timestamps = pd.date_range("2025-01-01", periods=20, freq="1h", tz="UTC")
    highs = [11.0] * len(timestamps)
    for index, value in ((3, 12.0), (7, 11.98), (11, 11.96)):
        highs[index] = value
    bars = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": 10.0,
            "high": highs,
            "low": 9.0,
            "close": 10.5,
        }
    )

    pivots = _pivots(bars, pivot_window=3)
    lines = detect_trendlines(
        bars, min_touches=3, pivot_window=3, tolerance_fraction=0.01
    )

    assert [(p[0], p[3]) for p in pivots] == [(3, 6), (7, 10), (11, 14)]
    assert len(lines) > 0
    assert lines.timestamp.min() == timestamps[14]
    assert lines.touches.min() == 3


@pytest.mark.parametrize(
    ("closes", "touches", "expected"),
    [
        ([99.0, 100.0, 101.0], 3, True),
        ([99.0, 100.0, 99.9], 3, False),
        ([99.0, 100.0, 101.0], 2, False),
    ],
)
def test_trendline_break_requires_strict_close_cross_and_three_touches(
    closes, touches, expected
):
    trend, base = _trend_inputs(closes, touches=touches)
    origins = build_trendline_origins(
        trend_h1=trend, base_h1=base, min_timestamp=trend.timestamp.iloc[0]
    )

    assert bool(len(origins)) is expected
    if expected:
        assert origins.iloc[0].direction == "bullish"
        assert origins.iloc[0].timestamp == trend.timestamp.iloc[2]
        assert origins.iloc[0].availability_time == trend.timestamp.iloc[2] + pd.Timedelta(hours=1)


def _pa_origin():
    timestamp = pd.Timestamp("2025-01-01T00:00:00Z")
    return pd.DataFrame(
        [
            {
                "timestamp": timestamp,
                "origin_time": timestamp,
                "event_time": timestamp,
                "availability_time": timestamp,
                "timeframe": "H1",
                "direction": "bullish",
                "event": "price_action_pinbar",
                "pattern": "PINBAR",
                "reference": "H1:origin:PINBAR",
                "level_type": "H1_swing_low",
            }
        ]
    )


def _lifecycle_frames():
    m15 = _bars(
        [(100.0, 102.0, 99.0, 101.0), (101.0, 103.0, 99.0, 102.0)],
        frequency="15min",
    )
    m5 = _bars(
        [(100.0, 101.0, 99.0, 100.5), (100.5, 102.0, 100.0, 101.0)],
        frequency="5min",
    )
    m15["timestamp"] = pd.date_range("2025-01-01T00:00:00Z", periods=2, freq="15min")
    m5["timestamp"] = pd.date_range("2025-01-01T00:25:00Z", periods=2, freq="5min")
    return m15, m5


def test_price_action_confirmation_rejection_and_m5_trigger_rejection():
    m15, m5 = _lifecycle_frames()
    orchestrator = StrategyOrchestratorV33()
    empty_signals = pd.DataFrame(columns=["timestamp", "direction", "event"])
    confirmation_only = pd.DataFrame(
        [{"timestamp": m15.timestamp.iloc[1], "direction": "bullish", "event": "ENGULF"}]
    )

    _, no_confirmation = orchestrator.price_action(
        m15,
        m15,
        m5,
        d1=m15,
        h4=m15,
        precomputed_origins=_pa_origin(),
        pa_m15=empty_signals,
    )
    _, no_trigger = orchestrator.price_action(
        m15,
        m15,
        m5,
        d1=m15,
        h4=m15,
        precomputed_origins=_pa_origin(),
        pa_m15=confirmation_only,
        pa_m5=empty_signals,
    )

    assert no_confirmation == []
    assert no_trigger == []


def test_price_action_invalid_structural_stop_does_not_emit_plan():
    m15, m5 = _lifecycle_frames()
    confirmation = pd.DataFrame(
        [{"timestamp": m15.timestamp.iloc[1], "direction": "bullish", "event": "ENGULF"}]
    )
    trigger = pd.DataFrame(
        [{"timestamp": m5.timestamp.iloc[0], "direction": "bullish", "event": "PINBAR"}]
    )
    m5.loc[0, ["open", "high", "low", "close"]] = [99.0, 100.0, 99.0, 99.0]
    m15.loc[1, "low"] = 99.0

    _, plans = StrategyOrchestratorV33().price_action(
        m15,
        m15,
        m5,
        d1=m15,
        h4=m15,
        precomputed_origins=_pa_origin(),
        pa_m15=confirmation,
        pa_m5=trigger,
    )

    assert plans == []
