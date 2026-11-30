from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from trading_system.fundamental.replay import high_impact_exit_cutoffs
from trading_system.fundamental.schema import NewsEvent
from trading_system.live_mt5.news import LiveNewsFeed


UTC = timezone.utc
NOW = pd.Timestamp("2026-10-26T12:00:00Z")  # Monday, inside the Skopje session.


def _marketaux_row(published_at: pd.Timestamp) -> dict:
    return {
        "event_id": "marketaux-breaking-1",
        "published_at": published_at,
        "event_at": pd.NaT,
        "source": "Marketaux (example.com)",
        "title": "Geopolitical escalation raises safe-haven demand",
        "event_type": "geopolitical",
        "currency": None,
        "impact": "high",
        "scheduled": False,
        "importance_stars": None,
        "usd_relevance": 0.70,
        "gold_relevance": 0.85,
        "gold_bias": "bullish",
        "usd_bias": "bearish",
        "confidence": 0.90,
        "topics": ["geopolitics", "energy"],
        "summary": "Breaking geopolitical event.",
        "source_url": "https://example.com/story",
    }


def _scheduled_usd_event(event_at: pd.Timestamp) -> NewsEvent:
    event_time = event_at.to_pydatetime()
    return NewsEvent(
        event_id="forexfactory-high-impact-1",
        published_at=event_time,
        event_at=event_time,
        source="ForexFactory",
        title="US CPI",
        event_type="economic_calendar",
        currency="USD",
        impact="high",
        scheduled=True,
        importance_stars=3,
        usd_relevance=0.95,
        gold_relevance=0.90,
        gold_bias="neutral",
        usd_bias="neutral",
        confidence=0.95,
        topics=("inflation", "currency_usd"),
        summary="USD scheduled calendar event.",
        source_url="https://www.forexfactory.com/calendar",
    )


def _make_feed(tmp_path, monkeypatch, calendar_events):
    import trading_system.live_mt5.news as news_module

    monkeypatch.setattr(
        news_module,
        "fetch_forexfactory_calendar_range",
        lambda start, end, auto_populate=True: list(calendar_events),
    )
    return LiveNewsFeed(
        path=tmp_path / "news_events.parquet",
        max_age_minutes=30,
        marketaux_path=tmp_path / "news_realtime_marketaux_final_v2.parquet",
    )


def test_marketaux_high_impact_story_adds_macro_context_but_never_locks(
    tmp_path, monkeypatch
):
    feed = _make_feed(tmp_path, monkeypatch, calendar_events=[])
    marketaux = pd.DataFrame([_marketaux_row(NOW - pd.Timedelta(minutes=5))])
    marketaux.to_parquet(feed.marketaux_path, index=False)

    events = feed.refresh(NOW)

    assert len(events) == 1
    assert events.iloc[0]["source"].startswith("Marketaux")
    assert bool(events.iloc[0]["scheduled"]) is False
    assert pd.isna(events.iloc[0]["event_at"])
    assert feed.is_ready(NOW) is True

    allowed, reason = feed.entry_allowed(NOW)
    assert allowed is True
    assert reason == "active"

    snapshot = feed.fundamental_snapshot(NOW)
    assert snapshot.available is True
    assert snapshot.gold_bias == "bullish"
    assert snapshot.usd_bias == "bearish"
    assert snapshot.news_lock_active is False
    assert high_impact_exit_cutoffs(events) == []


def test_marketaux_does_not_weaken_existing_forexfactory_calendar_lock(
    tmp_path, monkeypatch
):
    calendar_event = _scheduled_usd_event(NOW)
    feed = _make_feed(tmp_path, monkeypatch, calendar_events=[calendar_event])
    marketaux = pd.DataFrame([_marketaux_row(NOW - pd.Timedelta(minutes=5))])
    marketaux.to_parquet(feed.marketaux_path, index=False)

    events = feed.refresh(NOW)

    assert len(events) == 2
    allowed, reason = feed.entry_allowed(NOW)
    assert allowed is False
    assert reason == "high_impact_news_window"

    snapshot = feed.fundamental_snapshot(NOW)
    assert snapshot.news_lock_active is True

    # Only the scheduled ForexFactory event may create a forced-close cutoff.
    cutoffs = high_impact_exit_cutoffs(events)
    assert len(cutoffs) == 1
    assert cutoffs[0][0] == NOW - pd.Timedelta(minutes=3)


def test_live_feed_does_not_load_daily_gdelt_context(tmp_path, monkeypatch):
    import trading_system.live_mt5.news as news_module

    feed = _make_feed(tmp_path, monkeypatch, calendar_events=[])
    (tmp_path / "gdelt_daily_context.parquet").write_bytes(b"not parquet")
    read_paths = []
    read_parquet = pd.read_parquet

    def track_read(path, *args, **kwargs):
        read_paths.append(str(path))
        return read_parquet(path, *args, **kwargs)

    monkeypatch.setattr(news_module.pd, "read_parquet", track_read)

    feed.refresh(NOW)

    assert not any(
        Path(path).name == "gdelt_daily_context.parquet"
        for path in read_paths
    )
