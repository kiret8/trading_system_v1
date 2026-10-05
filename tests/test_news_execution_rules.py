from datetime import datetime, timezone
from pathlib import Path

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
        "currency": "USD",
        "scheduled": True,
        "importance_stars": 3,
    }])
    assert news_lock_at(events, pd.Timestamp("2025-01-06T11:45:00Z"))[0]
    assert not news_lock_at(events, pd.Timestamp("2025-01-06T11:44:59Z"))[0]
    assert news_lock_at(events, pd.Timestamp("2025-01-06T12:15:00Z"))[0]


def test_non_usd_high_impact_calendar_event_does_not_lock():
    event = datetime(2025, 1, 6, 12, 0, tzinfo=UTC)
    events = pd.DataFrame([{
        "published_at": event,
        "event_at": event,
        "impact": "high",
        "currency": "GBP",
        "scheduled": True,
        "importance_stars": 3,
    }])
    assert not news_lock_at(events, pd.Timestamp("2025-01-06T11:45:00Z"))[0]
    assert not news_lock_at(events, pd.Timestamp("2025-01-06T12:00:00Z"))[0]
    assert not news_lock_at(events, pd.Timestamp("2025-01-06T12:15:00Z"))[0]


def test_breaking_news_is_context_only_and_never_locks():
    event = datetime(2025, 1, 6, 12, 0, tzinfo=UTC)
    events = pd.DataFrame([{
        "published_at": event,
        "event_at": pd.NaT,
        "impact": "high",
        "scheduled": False,
        "importance_stars": pd.NA,
    }])
    assert not news_lock_at(events, pd.Timestamp("2025-01-06T11:59:59Z"))[0]
    assert not news_lock_at(events, pd.Timestamp("2025-01-06T12:00:00Z"))[0]
    assert not news_lock_at(events, pd.Timestamp("2025-01-06T12:15:00Z"))[0]


def test_high_impact_exit_cutoffs_only_include_scheduled_news():
    scheduled = datetime(2025, 1, 6, 12, 0, tzinfo=UTC)
    breaking = datetime(2025, 1, 6, 13, 0, tzinfo=UTC)
    events = pd.DataFrame([
        {
            "published_at": scheduled,
            "event_at": scheduled,
            "impact": "high",
            "currency": "USD",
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
    assert cutoffs == [
        (pd.Timestamp("2025-01-06T11:57:00Z"), "high_impact_news_force_close_scheduled")
    ]


def test_non_usd_high_impact_event_does_not_create_force_close_cutoff():
    event = datetime(2025, 1, 6, 12, 0, tzinfo=UTC)
    events = pd.DataFrame([{
        "published_at": event,
        "event_at": event,
        "impact": "high",
        "currency": "GBP",
        "scheduled": True,
        "importance_stars": 3,
    }])
    assert high_impact_exit_cutoffs(events) == []


def test_breaking_news_does_not_force_close_at_publication_path():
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
        "target_price": [101.0],
        "target_r": [1.0],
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
    assert out.iloc[0].resolution == "targets"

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



def test_daily_gdelt_context_is_unavailable_during_same_day():
    from trading_system.fundamental.replay import snapshot_at

    daily = pd.DataFrame([{
        "day": "2025-01-06",
        "available_at": "2025-01-07T00:00:00Z",
        "gold_bias": "bullish",
        "usd_bias": "neutral",
        "gold_relevance": 0.9,
        "usd_relevance": 0.2,
        "confidence": 0.9,
        "topics": ["geopolitics", "gdelt_daily_context"],
    }])
    same_day = snapshot_at(
        pd.DataFrame(),
        pd.Timestamp("2025-01-06T23:59:59Z"),
        daily_context=daily,
    )
    next_day = snapshot_at(
        pd.DataFrame(),
        pd.Timestamp("2025-01-07T00:00:00Z"),
        daily_context=daily,
    )
    assert not same_day.available
    assert next_day.available
    assert next_day.gold_bias == "bullish"
    assert next_day.news_lock_active is False


def test_unavailable_daily_gdelt_context_is_ignored_by_replay():
    from trading_system.fundamental.replay import snapshot_at

    daily = pd.DataFrame([{
        "day": "2025-06-15",
        "available_at": "2025-06-16T00:00:00Z",
        "availability_status": "unavailable",
        "source_kind": "unavailable",
        "availability_error": "GDELT outage",
        "gold_bias": "bullish",
        "usd_bias": "bullish",
        "gold_relevance": 1.0,
        "usd_relevance": 1.0,
        "confidence": 1.0,
        "topics": ["geopolitics"],
    }])
    snap = snapshot_at(
        pd.DataFrame(),
        pd.Timestamp("2025-06-16T00:05:00Z"),
        daily_context=daily,
    )
    assert not snap.available
    assert snap.news_lock_active is False
    assert snap.gold_bias == "neutral"
    assert snap.usd_bias == "neutral"


def test_daily_gdelt_context_never_creates_news_lock():
    from trading_system.fundamental.replay import snapshot_at

    daily = pd.DataFrame([{
        "day": "2025-01-06",
        "available_at": "2025-01-07T00:00:00Z",
        "gold_bias": "bullish",
        "usd_bias": "neutral",
        "gold_relevance": 1.0,
        "usd_relevance": 0.0,
        "confidence": 1.0,
        "topics": ["geopolitics", "gdelt_daily_context"],
    }])
    snap = snapshot_at(
        pd.DataFrame(),
        pd.Timestamp("2025-01-07T00:05:00Z"),
        daily_context=daily,
    )
    assert snap.gold_bias == "bullish"
    assert snap.news_lock_active is False


def test_daily_gdelt_context_handles_missing_scalar_columns():
    from trading_system.fundamental.replay import prepare_daily_context

    daily = pd.DataFrame([{
        "day": "2025-01-06",
        "available_at": "2025-01-07T00:00:00Z",
        "gold_bias": "bullish",
        "gold_relevance": 0.9,
        "usd_relevance": 0.2,
        "confidence": 0.8,
    }])
    out = prepare_daily_context(daily)
    assert len(out) == 1
    assert out.iloc[0]["impact"] == "medium"
    assert bool(out.iloc[0]["scheduled"]) is False
    assert out.iloc[0]["source"] == "GDELT_DAILY_CONTEXT"


def test_daily_context_missing_days_detects_truncated_context():
    from trading_system.fundamental.replay import daily_context_missing_days

    one_row = pd.DataFrame(
        {"day": ["2025-01-06"], "available_at": ["2025-01-07T00:00:00+00:00"]}
    )
    start = pd.Timestamp("2025-01-08T00:00:00Z")
    end = pd.Timestamp("2025-01-10T00:00:00Z")
    # expected: 2025-01-05 (72h warm-up) .. 2025-01-09
    assert daily_context_missing_days(one_row, start, end) == [
        "2025-01-05",
        "2025-01-07",
        "2025-01-08",
        "2025-01-09",
    ]
    full = pd.DataFrame(
        {
            "day": ["2025-01-05", "2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09"],
            "available_at": [f"2025-01-{d:02d}T00:00:00+00:00" for d in range(6, 11)],
        }
    )
    assert daily_context_missing_days(full, start, end) == []
    assert daily_context_missing_days(None, start, end)[0] == "2025-01-05"


from trading_system.fundamental.replay import setup_reading_allowed


def _news_row(published, *, event_at=None, scheduled=False, impact="high", currency=None, bias="bullish"):
    return {
        "event_id": f"e-{published}",
        "published_at": pd.Timestamp(published),
        "event_at": pd.Timestamp(event_at) if event_at else pd.NaT,
        "impact": impact,
        "currency": currency,
        "scheduled": scheduled,
        "gold_bias": bias,
        "usd_bias": "neutral",
        "gold_relevance": 0.9,
        "usd_relevance": 0.1,
        "confidence": 0.9,
        "topics": ["geopolitics"],
    }


def test_snapshot_at_ignores_breaking_events_published_after_now():
    from trading_system.fundamental.replay import snapshot_at

    now = pd.Timestamp("2025-01-06T12:00:00Z")
    past = _news_row("2025-01-06T11:45:00Z")
    future_events = [
        _news_row("2025-01-06T12:00:01Z", bias="bearish"),
        _news_row("2025-01-06T13:00:00Z", bias="bearish"),
    ]
    base = snapshot_at(pd.DataFrame([past]), now)
    with_future = snapshot_at(pd.DataFrame([past, *future_events]), now)
    assert with_future == base
    only_future = snapshot_at(pd.DataFrame(future_events), now)
    assert not only_future.available


def test_snapshot_at_breaking_event_boundary_is_inclusive_of_publication_time():
    from trading_system.fundamental.replay import snapshot_at

    events = pd.DataFrame([_news_row("2025-01-06T12:00:00Z")])
    assert not snapshot_at(events, pd.Timestamp("2025-01-06T11:59:59Z")).available
    assert snapshot_at(events, pd.Timestamp("2025-01-06T12:00:00Z")).available


def test_scheduled_calendar_lock_uses_event_time_not_publication_time():
    """Schedules are public in advance; only event_at drives the T-15/T+15 lock."""
    events = pd.DataFrame([
        _news_row(
            "2025-01-01T00:00:00Z",
            event_at="2025-01-06T13:30:00Z",
            scheduled=True,
            currency="USD",
        )
    ])
    assert setup_reading_allowed(pd.Timestamp("2025-01-06T13:14:59Z"), events)[0]
    assert not setup_reading_allowed(pd.Timestamp("2025-01-06T13:15:00Z"), events)[0]
    assert not setup_reading_allowed(pd.Timestamp("2025-01-06T13:45:00Z"), events)[0]
    assert setup_reading_allowed(pd.Timestamp("2025-01-06T13:45:01Z"), events)[0]


def test_unscheduled_high_impact_never_gates_setup_reading():
    events = pd.DataFrame([_news_row("2025-01-06T13:30:00Z", currency="USD")])
    assert setup_reading_allowed(pd.Timestamp("2025-01-06T13:30:00Z"), events)[0]


def test_production_generation_has_no_fundamental_inputs():
    """Fundamentals gate cycles/plans outside generation; they never enter strategy code."""
    import inspect
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import simulate_final_causal_portfolio_backtest as sim
    from trading_system.strategy_v33.orchestrator import StrategyOrchestratorV33

    params = set(inspect.signature(sim._production_plans_at_cycle).parameters)
    assert not {p for p in params if "news" in p or "fundamental" in p or "daily" in p}
    for name in ("price_action", "trendline_break", "david_paul_reverse_divergence"):
        method = getattr(StrategyOrchestratorV33, name, None)
        if method is not None:
            sig = set(inspect.signature(method).parameters)
            assert not {p for p in sig if "news" in p or "fundamental" in p or "daily" in p}
