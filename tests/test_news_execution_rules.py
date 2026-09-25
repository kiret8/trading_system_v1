from datetime import datetime, timezone

import pandas as pd

from trading_system.backtesting.engine import BacktestConfig, backtest_trade_plans
from trading_system.fundamental.replay import (
    day_session_open,
    high_impact_exit_cutoffs,
    news_lock_at,
)

UTC = timezone.utc


def test_setup_session_boundaries_and_weekend():
    assert day_session_open(pd.Timestamp("2025-01-06T21:44:00Z"))
    assert not day_session_open(pd.Timestamp("2025-01-06T21:45:00Z"))
    assert not day_session_open(pd.Timestamp("2025-01-06T23:44:00Z"))
    assert day_session_open(pd.Timestamp("2025-01-06T23:45:00Z"))
    assert not day_session_open(pd.Timestamp("2025-01-11T10:00:00Z"))


def test_news_lock_uses_15_minute_windows_for_scheduled_high_impact():
    event = datetime(2025, 1, 6, 12, 0, tzinfo=UTC)
    events = pd.DataFrame([{
        "published_at": event,
        "event_at": event,
        "impact": "high",
        "scheduled": True,
        "importance_stars": 3,
    }])
    assert news_lock_at(events, pd.Timestamp("2025-01-06T11:45:00Z"))[0]
    assert not news_lock_at(events, pd.Timestamp("2025-01-06T11:44:59Z"))[0]
    assert news_lock_at(events, pd.Timestamp("2025-01-06T12:15:00Z"))[0]


def test_breaking_news_lock_starts_only_at_publication():
    event = datetime(2025, 1, 6, 12, 0, tzinfo=UTC)
    events = pd.DataFrame([{
        "published_at": event,
        "event_at": pd.NaT,
        "impact": "high",
        "scheduled": False,
        "importance_stars": pd.NA,
    }])
    assert not news_lock_at(events, pd.Timestamp("2025-01-06T11:59:59Z"))[0]
    assert news_lock_at(events, pd.Timestamp("2025-01-06T12:00:00Z"))[0]
    assert news_lock_at(events, pd.Timestamp("2025-01-06T12:15:00Z"))[0]
    assert not news_lock_at(events, pd.Timestamp("2025-01-06T12:15:01Z"))[0]


def test_high_impact_exit_cutoffs_are_t_minus_3_and_publication():
    scheduled = datetime(2025, 1, 6, 12, 0, tzinfo=UTC)
    breaking = datetime(2025, 1, 6, 13, 0, tzinfo=UTC)
    events = pd.DataFrame([
        {
            "published_at": scheduled,
            "event_at": scheduled,
            "impact": "high",
            "scheduled": True,
            "importance_stars": 3,
        },
        {
            "published_at": breaking,
            "event_at": pd.NaT,
            "impact": "high",
            "scheduled": False,
            "importance_stars": pd.NA,
        },
    ])
    cutoffs = high_impact_exit_cutoffs(events)
    assert cutoffs[0][0] == pd.Timestamp("2025-01-06T11:57:00Z")
    assert cutoffs[1][0] == pd.Timestamp("2025-01-06T13:00:00Z")


def test_breaking_news_forces_close_at_publication_path():
    bars = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2025-01-06T12:00:00Z",
            "2025-01-06T12:05:00Z",
            "2025-01-06T12:10:00Z",
            "2025-01-06T12:15:00Z",
        ]),
        "open": [100.0, 100.0, 100.0, 101.0],
        "high": [100.5, 100.5, 100.5, 101.5],
        "low": [99.5, 99.5, 99.5, 100.5],
        "close": [100.0, 100.0, 100.0, 101.0],
    })
    plans = pd.DataFrame({
        "trade_event_id": ["e1"],
        "setup_instance_id": ["s1"],
        "strategy_id": ["smc"],
        "direction": ["long"],
        "timeframe": ["M5"],
        "event_timestamp": pd.to_datetime(["2025-01-06T12:00:00Z"]),
        "entry_price": [100.0],
        "stop_price": [99.0],
        "target_price": [110.0],
        "target_r": [10.0],
        "risk_fraction": [0.01],
    })
    news = pd.DataFrame({
        "published_at": pd.to_datetime(["2025-01-06T12:10:00Z"]),
        "event_at": pd.NaT,
        "impact": ["high"],
        "scheduled": [False],
        "importance_stars": [pd.NA],
    })
    out = backtest_trade_plans(bars, plans, BacktestConfig(news_events=news))
    assert out.iloc[0].resolution == "high_impact_breaking_news_force_close"


def test_rollover_removes_and_restores_stop_loss():
    bars = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2025-01-06T21:40:00Z",
            "2025-01-06T21:45:00Z",
            "2025-01-06T22:00:00Z",
            "2025-01-06T23:15:00Z",
        ]),
        "open": [100.0, 100.0, 100.0, 100.0],
        "high": [100.5, 100.5, 100.5, 100.5],
        "low": [99.5, 98.0, 98.0, 98.0],
        "close": [100.0, 100.0, 100.0, 100.0],
    })
    plans = pd.DataFrame({
        "trade_event_id": ["e1"],
        "setup_instance_id": ["s1"],
        "strategy_id": ["smc"],
        "direction": ["long"],
        "timeframe": ["M5"],
        "event_timestamp": pd.to_datetime(["2025-01-06T21:40:00Z"]),
        "entry_price": [100.0],
        "stop_price": [99.0],
        "target_price": [110.0],
        "target_r": [10.0],
        "risk_fraction": [0.01],
    })
    out = backtest_trade_plans(bars, plans, BacktestConfig())
    assert out.iloc[0].result == "LOSS"
    assert out.iloc[0].exit_timestamp == pd.Timestamp("2025-01-06T23:15:00Z")
