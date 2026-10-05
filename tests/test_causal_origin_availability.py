from __future__ import annotations

import pandas as pd
import pytest

from trading_system.analysis.trendlines import detect_trendlines
from trading_system.strategy_v33 import price_action_strategy
from trading_system.strategy_v33.orchestrator import StrategyOrchestratorV33
from trading_system.strategy_v33.trendline_strategy import build_trendline_origins


@pytest.mark.parametrize(
    "pattern",
    [
        "ENGULF",
        "REJECTION",
        "PINBAR",
        "OUTSIDE",
        "INSIDE_BREAK",
        "BREAK_RETEST",
    ],
)
def test_price_action_origin_availability_is_pattern_candle_close(
    monkeypatch, pattern
) -> None:
    timestamps = pd.date_range(
        "2025-01-01", periods=10, freq="1h", tz="UTC"
    )
    h1 = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
        }
    )
    feature = pd.DataFrame(
        {
            "timestamp": [timestamps[5]],
            "direction": ["bullish"],
            "event": [f"price_action_{pattern.lower()}"],
        }
    )
    monkeypatch.setattr(
        price_action_strategy, "_detect_raw_patterns", lambda _: []
    )
    monkeypatch.setattr(
        price_action_strategy, "_near_key_level", lambda *args, **kwargs: (True, "test")
    )

    origins = price_action_strategy.build_pa_origins(
        pa_h1=feature, h1=h1
    )

    assert len(origins) == 1
    origin = origins.iloc[0]
    assert origin.timestamp == timestamps[5]
    assert origin.origin_time == timestamps[5]
    assert origin.event_time == timestamps[6]
    assert origin.availability_time == timestamps[6]


def test_trendline_pivot_line_is_labeled_at_confirmation_bar_open() -> None:
    timestamps = pd.date_range(
        "2025-01-01", periods=20, freq="1h", tz="UTC"
    )
    lows = [95.0] * len(timestamps)
    for index in (3, 7, 11):
        lows[index] = 90.0
    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": 100.0,
            "high": 101.0,
            "low": lows,
            "close": 100.0,
        }
    )

    lines = detect_trendlines(
        frame,
        min_touches=3,
        pivot_window=2,
        tolerance_fraction=0.001,
    )
    support = lines[lines.trendline_kind.eq("support")]

    assert not support.empty
    # The last required pivot is at index 11. The two right-hand bars are
    # indices 12 and 13; index 13's close is when the line is knowable, even
    # though the emitted feature row uses that confirmation candle's open label.
    assert support.timestamp.min() == timestamps[13]
    line_available_at = support.timestamp.min() + pd.Timedelta(hours=1)
    assert line_available_at == timestamps[14]


@pytest.mark.parametrize(
    ("timeframe", "duration"),
    [
        ("H1", pd.Timedelta(hours=1)),
        ("M15", pd.Timedelta(minutes=15)),
    ],
)
def test_trendline_break_availability_is_break_bar_close(
    timeframe, duration
) -> None:
    timestamps = pd.date_range(
        "2025-01-01", periods=3, freq=duration, tz="UTC"
    )
    line = pd.DataFrame(
        {
            "timestamp": timestamps[:2],
            "trendline_kind": ["resistance", "resistance"],
            "line_start": [timestamps[0], timestamps[0]],
            "line_end": [timestamps[0], timestamps[0]],
            "touches": [3, 3],
            "line_value": [100.0, 100.0],
        }
    )
    bars = pd.DataFrame(
        {
            "timestamp": timestamps[:2],
            "open": [99.0, 100.0],
            "high": [99.5, 101.0],
            "low": [98.5, 99.5],
            "close": [99.0, 101.0],
        }
    )

    origins = build_trendline_origins(
        trend_h1=line if timeframe == "H1" else None,
        trend_m15=line if timeframe == "M15" else None,
        base_h1=bars if timeframe == "H1" else None,
        base_m15=bars if timeframe == "M15" else None,
    )

    assert len(origins) == 1
    origin = origins.iloc[0]
    assert origin.timestamp == timestamps[1]
    assert origin.event_time == timestamps[2]
    assert origin.availability_time == timestamps[2]


@pytest.mark.parametrize("strategy", ["price_action", "trendline_break"])
def test_strategy_confirmation_and_trigger_windows_start_when_known(
    monkeypatch, strategy
) -> None:
    origin_time = pd.Timestamp("2025-01-01T00:00:00Z")
    availability_time = origin_time + pd.Timedelta(hours=1)
    confirmation_bar_time = availability_time
    confirmation_available_at = confirmation_bar_time + pd.Timedelta(minutes=15)
    h1 = pd.DataFrame(
        {
            "timestamp": pd.date_range(
                origin_time, periods=4, freq="1h"
            ),
            "open": [100.0] * 4,
            "high": [101.0] * 4,
            "low": [99.0] * 4,
            "close": [100.0] * 4,
        }
    )
    m15 = h1.iloc[:1].copy()
    m5 = pd.DataFrame(
        {
            "timestamp": pd.date_range(
                confirmation_available_at, periods=4, freq="5min"
            ),
            "open": [100.0] * 4,
            "high": [102.0] * 4,
            "low": [99.0] * 4,
            "close": [101.0] * 4,
        }
    )
    confirmation = pd.Series(
        {
            "timestamp": confirmation_bar_time,
            "open": 100.0,
            "high": 102.0,
            "low": 99.0,
            "close": 101.0,
        }
    )
    trigger = pd.Series(
        {
            "timestamp": confirmation_available_at,
            "open": 100.0,
            "high": 102.0,
            "low": 99.0,
            "close": 101.0,
        }
    )
    seen = {}
    orchestrator = StrategyOrchestratorV33()

    def confirm(_frame, start_time, _direction, **kwargs):
        seen["confirmation_start"] = start_time
        seen["confirmation_inclusive"] = kwargs.get("inclusive")
        return confirmation, "test_confirmation"

    def execute(start_time, *_args, **_kwargs):
        seen["execution_start"] = start_time
        return trigger, "test_trigger"

    monkeypatch.setattr(orchestrator, "_first_event_confirmation", confirm)
    monkeypatch.setattr(orchestrator, "_m5_trigger", execute)
    origin = {
        "timestamp": origin_time,
        "origin_time": origin_time,
        "event_time": availability_time,
        "availability_time": availability_time,
        "direction": "bullish",
        "timeframe": "H1",
        "reference": "test",
        "event": "test_origin",
        "pattern": "ENGULF",
        "level_type": "test",
        "touches": 3,
    }

    if strategy == "price_action":
        _, plans = orchestrator.price_action(
            h1,
            m15,
            m5,
            d1=h1,
            h4=h1,
            precomputed_origins=pd.DataFrame([origin]),
        )
    else:
        _, plans = orchestrator.trendline_break(
            h1,
            m15,
            m5,
            d1=h1,
            h4=h1,
            precomputed_origins=pd.DataFrame([origin]),
        )

    assert len(plans) == 1
    assert seen["confirmation_start"] == availability_time
    assert seen["confirmation_inclusive"] is True
    assert seen["execution_start"] == confirmation_available_at


@pytest.mark.parametrize(
    ("timeframe", "bar_minutes", "age_bars", "max_age"),
    [
        ("H1", 60, 64, 64),
        ("M15", 15, 64, 64),
    ],
)
def test_trendline_min_timestamp_preserves_origins_by_availability_age(
    timeframe, bar_minutes, age_bars, max_age
) -> None:
    from importlib.util import module_from_spec, spec_from_file_location
    from pathlib import Path

    script = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "simulate_final_causal_portfolio_backtest.py"
    )
    spec = spec_from_file_location("causal_age_replay_test", script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load replay module: {script}")
    replay = module_from_spec(spec)
    spec.loader.exec_module(replay)
    m5 = pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2025-01-01", periods=200, freq="5min", tz="UTC"
            )
        }
    )
    latest = m5.timestamp.iloc[150]
    availability_position = 150 - age_bars
    availability = m5.timestamp.iloc[availability_position]
    close_lag_bars = bar_minutes // 5
    event_timestamp = m5.timestamp.iloc[
        availability_position - close_lag_bars
    ]
    trend = pd.DataFrame(
        {
            "timestamp": [event_timestamp],
            "event": ["trendline_break"],
            "break_direction": ["bullish"],
            "touch_count": [3],
        }
    )
    cutoff = replay._trendline_feature_cutoff(m5.iloc[:151], timeframe)
    origins = build_trendline_origins(
        trend_h1=trend if timeframe == "H1" else None,
        trend_m15=trend if timeframe == "M15" else None,
        min_timestamp=cutoff,
    )

    kept = replay._recent_production_origins(
        origins,
        m5_frame=m5,
        latest_m5=latest,
        max_m5_age=max_age,
    )

    assert cutoff == event_timestamp
    assert len(kept) == 1
    assert kept.iloc[0].availability_time == availability


def test_price_action_max_age_starts_at_pattern_close() -> None:
    from importlib.util import module_from_spec, spec_from_file_location
    from pathlib import Path

    script = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "simulate_final_causal_portfolio_backtest.py"
    )
    spec = spec_from_file_location("causal_pa_age_replay_test", script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load replay module: {script}")
    replay = module_from_spec(spec)
    spec.loader.exec_module(replay)
    m5 = pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2025-01-01", periods=300, freq="5min", tz="UTC"
            )
        }
    )
    latest_position = 200
    latest = m5.timestamp.iloc[latest_position]
    availability = m5.timestamp.iloc[latest_position - 112]
    origin_time = availability - pd.Timedelta(hours=1)
    origins = pd.DataFrame(
        {
            "timestamp": [origin_time],
            "origin_time": [origin_time],
            "event_time": [availability],
            "availability_time": [availability],
        }
    )

    kept = replay._recent_production_origins(
        origins,
        m5_frame=m5,
        latest_m5=latest,
        max_m5_age=112,
    )

    assert len(kept) == 1
