from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from trading_system.strategy_v33.price_action_strategy import _levels_at
from trading_system.strategy_v33.context import (
    candle_availability_times,
    context_snapshot,
)
from trading_system.strategy_v33.smc_rules import (
    _PivotCache,
    _confirmed_pivots,
    _direction_arrays_at_times,
)
from trading_system.strategy_v33.trendline_strategy import (
    build_trendline_origins,
)


def _load_replay():
    path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "simulate_final_causal_portfolio_backtest.py"
    )
    spec = importlib.util.spec_from_file_location(
        "full_causal_audit_replay", path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load replay module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("timeframe", "frequency", "duration"),
    [
        ("M5", "5min", pd.Timedelta(minutes=5)),
        ("M15", "15min", pd.Timedelta(minutes=15)),
        ("H1", "1h", pd.Timedelta(hours=1)),
        ("H4", "4h", pd.Timedelta(hours=4)),
        ("D1", "1D", pd.Timedelta(days=1)),
    ],
)
@pytest.mark.parametrize("unit", ["ns", "us", "ms", "s"])
def test_causal_window_includes_bar_at_close_not_before(
    timeframe, frequency, duration, unit
) -> None:
    replay = _load_replay()
    timestamps = pd.date_range(
        "2026-01-01", periods=4, freq=frequency, tz="UTC"
    ).as_unit(unit)
    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": range(4),
            "high": range(1, 5),
            "low": range(4),
            "close": range(1, 5),
        }
    )

    before_close = replay._causal_closed_window(
        frame,
        observation_time=timestamps[1] + duration - pd.Timedelta(1, "ns"),
        timeframe=timeframe,
        max_bars=10,
    )
    at_close = replay._causal_closed_window(
        frame,
        observation_time=timestamps[1] + duration,
        timeframe=timeframe,
        max_bars=10,
    )

    assert timestamps[1] not in set(before_close.timestamp)
    assert timestamps[1] in set(at_close.timestamp)
    assert timestamps[2] not in set(at_close.timestamp)


@pytest.mark.parametrize(
    ("timeframe", "frequency", "duration", "last_closed_high", "forming_high"),
    [
        (
            "H1",
            "1h",
            pd.Timedelta(hours=1),
            103.0,
            104.0,
        ),
        (
            "H4",
            "4h",
            pd.Timedelta(hours=4),
            103.0,
            104.0,
        ),
        (
            "D1",
            "1D",
            pd.Timedelta(days=1),
            103.0,
            104.0,
        ),
    ],
)
def test_price_action_levels_use_only_closed_context_bars(
    timeframe, frequency, duration, last_closed_high, forming_high
) -> None:
    timestamps = pd.date_range(
        "2026-01-01", periods=4, freq=frequency, tz="UTC"
    )
    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": [100.0] * 4,
            "high": [101.0, 102.0, 103.0, forming_high],
            "low": [99.0] * 4,
            "close": [100.0] * 4,
        }
    )
    # The newest frame candle is still forming at this availability point.
    availability_time = timestamps[3]
    levels = dict(
        (label, value)
        for value, label in _levels_at(
            availability_time,
            **{timeframe.lower(): frame},
        )
    )

    assert levels[f"{timeframe}_swing_high"] == last_closed_high


def test_context_snapshot_does_not_use_open_higher_timeframe_feature() -> None:
    timestamp = pd.Timestamp("2026-01-01T00:00:00Z")
    feature = pd.DataFrame(
        {
            "timestamp": [timestamp],
            "trend_direction": ["bullish"],
        }
    )

    snapshot = context_snapshot(
        timestamp + pd.Timedelta(minutes=30),
        d1=pd.DataFrame(),
        h4=pd.DataFrame(),
        h1=pd.DataFrame(),
        h4_feature=feature,
    )

    assert snapshot["H4"]["direction"] is None


def test_smc_htf_direction_uses_closed_feature_candle() -> None:
    timestamp = pd.Timestamp("2026-01-01T00:00:00Z")
    feature = pd.DataFrame(
        {
            "timestamp": [timestamp],
            "trend_direction": ["bullish"],
        }
    )
    query_times = pd.DatetimeIndex(
        [
            timestamp,
            timestamp + pd.Timedelta(hours=3, minutes=59),
            timestamp + pd.Timedelta(hours=4),
        ]
    ).asi8

    directions = _direction_arrays_at_times(
        query_times,
        pd.DataFrame(),
        feature,
        _PivotCache([]),
        timeframe="H4",
    )

    assert directions.tolist() == [None, None, "bullish"]


def test_smc_pivot_availability_is_close_of_second_right_bar() -> None:
    timestamps = pd.date_range(
        "2026-01-01", periods=5, freq="1h", tz="UTC"
    )
    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": [2.0, 3.0, 4.0, 3.0, 2.0],
            "high": [3.0, 4.0, 10.0, 5.0, 4.0],
            "low": [1.0, 2.0, 3.0, 2.0, 1.0],
            "close": [2.0, 3.0, 4.0, 3.0, 2.0],
        }
    )

    highs, _ = _confirmed_pivots(frame, timeframe="H1")

    assert highs == [
        (timestamps[4] + pd.Timedelta(hours=1), timestamps[2], 10.0)
    ]


@pytest.mark.parametrize(
    ("timestamp", "expected_close"),
    [
        ("2025-03-29T22:00:00Z", "2025-03-30T21:00:00Z"),
        ("2025-10-25T21:00:00Z", "2025-10-26T22:00:00Z"),
    ],
)
def test_daily_bar_availability_tracks_broker_timezone_dst(
    timestamp, expected_close
) -> None:
    availability = candle_availability_times(
        pd.DatetimeIndex([pd.Timestamp(timestamp)]),
        "D1",
    )

    assert availability[0] == pd.Timestamp(expected_close)


@pytest.mark.parametrize(
    ("timeframe", "bar_minutes"),
    [("H1", 60), ("M15", 15)],
)
def test_trendline_retention_keeps_preceding_bar_for_boundary_break(
    timeframe, bar_minutes
) -> None:
    replay = _load_replay()
    m5 = pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2026-01-01", periods=240, freq="5min", tz="UTC"
            )
        }
    )
    latest_pos = 168
    latest = m5.timestamp.iloc[latest_pos]
    close_lag_bars = bar_minutes // 5
    event_pos = latest_pos - 64 - close_lag_bars
    event_time = m5.timestamp.iloc[event_pos]
    prior_time = event_time - pd.Timedelta(minutes=bar_minutes)
    availability_time = event_time + pd.Timedelta(minutes=bar_minutes)
    event_cutoff = replay._trendline_feature_cutoff(
        m5.iloc[: latest_pos + 1], timeframe
    )

    trend = pd.DataFrame(
        {
            "timestamp": [prior_time, event_time],
            "trendline_kind": ["resistance", "resistance"],
            "line_start": [prior_time, prior_time],
            "line_end": [prior_time, prior_time],
            "touches": [3, 3],
            "line_value": [100.0, 100.0],
        }
    )
    bars = pd.DataFrame(
        {
            "timestamp": [prior_time, event_time],
            "open": [99.0, 100.0],
            "high": [99.5, 101.0],
            "low": [98.5, 99.5],
            "close": [99.0, 101.0],
        }
    )
    feature_start = replay._trendline_feature_start(
        m5.iloc[: latest_pos + 1],
        timeframe,
        trend,
        max_m5_age=64,
    )
    retained_feature_rows = trend.loc[trend.timestamp >= feature_start]
    origins = build_trendline_origins(
        trend_h1=retained_feature_rows if timeframe == "H1" else None,
        trend_m15=retained_feature_rows if timeframe == "M15" else None,
        base_h1=bars if timeframe == "H1" else None,
        base_m15=bars if timeframe == "M15" else None,
        min_timestamp=event_cutoff,
    )

    assert availability_time == m5.timestamp.iloc[latest_pos - 64]
    assert len(origins) == 1
    assert origins.iloc[0].availability_time == availability_time


def test_trendline_cutoff_is_part_of_feature_cache_signature() -> None:
    replay = _load_replay()
    cache = replay.CausalCycleCache()
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2026-01-01", periods=3, freq="1h", tz="UTC"
            )
        }
    )
    cutoffs = [
        pd.Timestamp("2026-01-01T01:00:00Z"),
        pd.Timestamp("2026-01-01T02:00:00Z"),
    ]
    calls = []

    def build(_frame, cutoff):
        calls.append(cutoff)
        return pd.DataFrame({"cutoff": [cutoff]})

    first = cache._feature(
        "trendlines",
        frame,
        lambda value: build(value, cutoffs[0]),
        cache_context=(cutoffs[0],),
    )
    repeated = cache._feature(
        "trendlines",
        frame,
        lambda value: build(value, cutoffs[0]),
        cache_context=(cutoffs[0],),
    )
    changed = cache._feature(
        "trendlines",
        frame,
        lambda value: build(value, cutoffs[1]),
        cache_context=(cutoffs[1],),
    )

    assert first is repeated
    assert changed.iloc[0].cutoff == cutoffs[1]
    assert calls == cutoffs


def test_replay_news_gate_uses_signal_availability_not_candle_open() -> None:
    replay = _load_replay()
    signal_time = pd.Timestamp("2026-10-02T12:30:00Z")
    execution_time = signal_time + pd.Timedelta(minutes=5)
    plans = [
        SimpleNamespace(
            setup_id="causal-gate",
            strategy="price_action",
            direction="bullish",
            entry_time=signal_time,
            entry_price=2000.0,
            stop_price=1990.0,
            target_price=2020.0,
        )
    ]
    news = pd.DataFrame(
        [
            {
                "published_at": "2026-10-02T11:00:00Z",
                "event_at": "2026-10-02T12:15:00Z",
                "currency": "USD",
                "impact": "high",
                "scheduled": True,
            }
        ]
    )

    out = replay._attach_execution_and_fundamental_context(
        plans,
        signal_time=signal_time,
        execution_time=execution_time,
        news=news,
        daily_context=pd.DataFrame(),
        execution_mark_price=2000.0,
    )

    # At the bar open the T+15 news lock is active; it has expired by the
    # time the M5 close makes this signal knowable.
    assert len(out) == 1
    assert out[0]["signal_time"] == signal_time
    assert out[0]["signal_available_time"] == execution_time


def test_live_news_gate_uses_signal_availability_not_candle_open(monkeypatch) -> None:
    from trading_system.live_mt5 import runner as runner_module

    checked_times = []

    def gate(ts, _events):
        ts = pd.Timestamp(ts)
        checked_times.append(ts)
        return ts >= pd.Timestamp("2026-10-02T12:35:00Z"), "test_gate"

    class Risk:
        def decide(self, **_kwargs):
            return SimpleNamespace(
                allowed=False,
                volume=0.0,
                risk_amount=0.0,
                estimated_total_open_risk=0.0,
                reason="stop_after_gate_test",
                execution_entry_price=None,
                execution_stop_price=None,
                execution_target_price=None,
                spread_points=None,
                risk_before_execution=0.0,
            )

    monkeypatch.setattr(runner_module, "setup_reading_allowed", gate)
    monkeypatch.setattr(
        runner_module, "LiveRiskManager", lambda *_args, **_kwargs: Risk()
    )
    runner = object.__new__(runner_module.LiveMT5Runner)
    runner.config = runner_module.LiveConfig()
    runner.state_store = SimpleNamespace(
        state=SimpleNamespace(executed_setups=set())
    )
    runner.audit = SimpleNamespace(write=lambda *_args, **_kwargs: None)
    runner.connection = SimpleNamespace(mt5=object())
    runner._positions = lambda: []
    plan = SimpleNamespace(
        setup_id="causal-live-gate",
        strategy="price_action",
        direction="bullish",
        entry_time=pd.Timestamp("2026-10-02T12:30:00Z"),
        entry_price=2000.0,
        stop_price=1990.0,
        target_price=2020.0,
    )

    runner._execute_plan(
        plan,
        pd.Timestamp("2026-10-02T12:35:00Z"),
        pd.DataFrame(),
    )

    assert checked_times == [
        pd.Timestamp("2026-10-02T12:35:00Z"),
        pd.Timestamp("2026-10-02T12:35:00Z"),
    ]
