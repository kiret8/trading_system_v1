from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from trading_system.fundamental.replay import prepare_daily_context, snapshot_at
from trading_system.strategy_v33 import david_paul_reverse
from trading_system.strategy_v33 import orchestrator as orchestrator_module
from trading_system.strategy_v33.orchestrator import StrategyOrchestratorV33


def _load_final_replay():
    path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "simulate_final_causal_portfolio_backtest.py"
    )
    spec = importlib.util.spec_from_file_location("final_causal_replay_test", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load final replay module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_daily_context_is_not_available_during_its_own_utc_day() -> None:
    context = pd.DataFrame(
        [
            {
                "day": "2026-10-01",
                "gold_bias": "bullish",
                "usd_bias": "bearish",
                "gold_relevance": 0.8,
                "usd_relevance": 0.6,
                "confidence": 0.9,
                "raw_rows": 100,
                "candidate_rows": 10,
            }
        ]
    )
    prepared = prepare_daily_context(context)

    same_day = snapshot_at(
        pd.DataFrame(),
        pd.Timestamp("2026-10-01 18:00:00+00:00"),
        daily_context=prepared,
    )
    next_day = snapshot_at(
        pd.DataFrame(),
        pd.Timestamp("2026-10-02 00:00:00+00:00"),
        daily_context=prepared,
    )

    assert same_day.available is False
    assert next_day.available is True
    assert next_day.gold_bias == "bullish"


def test_final_replay_keeps_signal_and_live_execution_timestamps_separate() -> None:
    module = _load_final_replay()
    plans = [
        SimpleNamespace(
            setup_id="causal-test",
            strategy="price_action",
            direction="bullish",
            entry_time=pd.Timestamp("2026-10-02 12:30:00+00:00"),
            entry_price=2000.0,
            stop_price=1990.0,
            target_price=2020.0,
            reward_r=2.0,
        )
    ]
    news = pd.DataFrame(
        [
            {
                "published_at": "2026-10-01T00:00:00Z",
                "event_at": pd.NaT,
                "currency": None,
                "impact": "low",
                "scheduled": False,
                "gold_bias": "neutral",
                "usd_bias": "neutral",
                "gold_relevance": 0.0,
                "usd_relevance": 0.0,
                "confidence": 0.5,
                "event_id": "ctx",
            }
        ]
    )
    out = module._attach_execution_and_fundamental_context(
        plans,
        signal_time=pd.Timestamp("2026-10-02 12:30:00+00:00"),
        execution_time=pd.Timestamp("2026-10-02 12:35:00+00:00"),
        news=news,
        daily_context=pd.DataFrame(),
        execution_mark_price=2001.0,
    )

    assert len(out) == 1
    assert out[0]["signal_time"] == pd.Timestamp("2026-10-02 12:30:00+00:00")
    assert out[0]["signal_available_time"] == pd.Timestamp(
        "2026-10-02 12:35:00+00:00"
    )
    assert out[0]["live_execution_time"] == pd.Timestamp("2026-10-02 12:35:00+00:00")
    assert out[0]["entry_time"] == pd.Timestamp("2026-10-02 12:35:00+00:00")
    assert out[0]["execution_mark_price_m1_open"] == 2001.0


def test_final_replay_uses_live_window_counts() -> None:
    assert _load_final_replay().LIVE_COUNTS == {
        "D1": 120,
        "H4": 300,
        "H1": 750,
        "M15": 1500,
        "M5": 3000,
    }


@pytest.mark.parametrize(
    ("timeframe", "frequency", "duration"),
    [
        ("H1", "1h", pd.Timedelta(hours=1)),
        ("H4", "4h", pd.Timedelta(hours=4)),
    ],
)
def test_david_paul_pivot_availability_is_after_two_right_bars(
    monkeypatch, timeframe, frequency, duration
) -> None:
    timestamps = pd.date_range(
        "2025-01-01", periods=60, freq=frequency, tz="UTC"
    )
    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
        }
    )
    frame.loc[20, "low"] = 95.0
    frame.loc[40, "low"] = 97.0
    oscillator = frame[["timestamp", "open", "high", "low", "close"]].copy()
    oscillator["stoch_k"] = 50.0
    oscillator.loc[20, "stoch_k"] = 80.0
    oscillator.loc[40, "stoch_k"] = 30.0
    oscillator["stoch_d"] = 50.0
    oscillator["ema89"] = 100.0

    monkeypatch.setattr(
        david_paul_reverse,
        "stochastic_1433",
        lambda frame: oscillator.loc[
            oscillator["timestamp"].isin(frame["timestamp"])
        ].reset_index(drop=True),
    )
    monkeypatch.setattr(
        david_paul_reverse,
        "_pivot_lows",
        lambda frame: [20, 40] if len(frame) >= 43 else [],
    )
    monkeypatch.setattr(david_paul_reverse, "_pivot_highs", lambda _: [])
    monkeypatch.setattr(david_paul_reverse, "_trend_ok", lambda _: True)

    origins = david_paul_reverse.build_reverse_divergence_setups(
        frame, timeframe=timeframe
    )

    assert len(origins) == 1
    assert origins.iloc[0]["pivot_time"] == timestamps[40]
    assert origins.iloc[0]["availability_time"] == timestamps[42] + duration
    assert origins.iloc[0]["timestamp"] == timestamps[40]

    replay = _load_final_replay()
    before_availability = replay._causal_closed_window(
        frame,
        observation_time=origins.iloc[0]["availability_time"]
        - pd.Timedelta(minutes=1),
        timeframe=timeframe,
        max_bars=len(frame),
    )
    at_availability = replay._causal_closed_window(
        frame,
        observation_time=origins.iloc[0]["availability_time"],
        timeframe=timeframe,
        max_bars=len(frame),
    )

    assert david_paul_reverse.build_reverse_divergence_setups(
        before_availability, timeframe=timeframe
    ).empty
    assert len(
        david_paul_reverse.build_reverse_divergence_setups(
            at_availability, timeframe=timeframe
        )
    ) == 1


def test_david_paul_h4_age_filter_uses_pivot_availability() -> None:
    replay = _load_final_replay()
    m5 = pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2025-01-01", periods=200, freq="5min", tz="UTC"
            )
        }
    )
    availability = m5["timestamp"].iloc[100]
    origins = pd.DataFrame(
        {
            "timestamp": [m5["timestamp"].iloc[0]],
            "pivot_time": [m5["timestamp"].iloc[0]],
            "availability_time": [availability],
            "direction": ["bullish"],
        }
    )

    kept = replay._recent_production_origins(
        origins,
        m5_frame=m5,
        latest_m5=availability,
        max_m5_age=72,
    )

    assert len(kept) == 1


def test_david_paul_confirmation_starts_at_availability_not_pivot(
    monkeypatch,
) -> None:
    pivot_time = pd.Timestamp("2025-01-01 00:00:00+00:00")
    availability_time = pivot_time + pd.Timedelta(hours=3)
    m15 = pd.DataFrame(
        {
            "timestamp": pd.date_range(
                pivot_time, periods=40, freq="15min"
            ),
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
        }
    )
    received = {}

    def no_confirmation(frame, start_time, direction, **kwargs):
        received["start_time"] = start_time
        return None, "no_m15_confirmation"

    monkeypatch.setattr(
        orchestrator_module, "find_confirmation", no_confirmation
    )
    origins = pd.DataFrame(
        [
            {
                "timestamp": pivot_time,
                "pivot_time": pivot_time,
                "availability_time": availability_time,
                "direction": "bullish",
                "reference": "H1:test-pivot",
                "setup_tf": "H1",
                "event": "david_paul_reverse_bullish",
                "ma_value": 100.0,
                "price_extreme": 99.0,
            }
        ]
    )

    lifecycle, plans = StrategyOrchestratorV33().david_paul(
        m15, m15, precomputed_origins=origins
    )

    assert received["start_time"] == availability_time
    assert plans == []
    setup = next(row for row in lifecycle if row.stage == "setup")
    assert setup.origin_time == pivot_time
