from datetime import datetime, timezone, timedelta

import pandas as pd

from trading_system.fundamental.classifier import classify_text
from trading_system.fundamental.macro_state import build_macro_state
from trading_system.fundamental.rules import evaluate_news_lock
from trading_system.fundamental.providers import (
    _normalize_gdelt_dateadded,
    infer_usd_gold_bias_from_calendar_flag,
)

UTC = timezone.utc


def test_three_star_calendar_lock_15_minutes_before_and_after():
    event = datetime(2026, 9, 16, 18, 0, tzinfo=UTC)
    assert evaluate_news_lock(event - timedelta(minutes=15), event_time=event, impact="high", currency="USD", scheduled=True, importance_stars=3, relevance=1).blocked
    assert evaluate_news_lock(event + timedelta(minutes=15), event_time=event, impact="high", currency="USD", scheduled=True, importance_stars=3, relevance=1).blocked
    assert not evaluate_news_lock(event - timedelta(minutes=15, seconds=1), event_time=event, impact="high", scheduled=True, importance_stars=3, relevance=1).blocked


def test_only_normalized_high_impact_calendar_event_locks():
    event = datetime(2026, 9, 16, 18, 0, tzinfo=UTC)
    assert not evaluate_news_lock(
        event, event_time=event, impact="low", currency="USD", scheduled=True, importance_stars=1, relevance=1
    ).blocked
    assert not evaluate_news_lock(
        event, event_time=event, impact="medium", currency="USD", scheduled=True, importance_stars=2, relevance=1
    ).blocked
    assert evaluate_news_lock(
        event, event_time=event, impact="high", currency="USD", scheduled=True, importance_stars=3, relevance=1
    ).blocked


def test_non_usd_high_impact_calendar_event_is_context_only():
    event = datetime(2026, 9, 16, 18, 0, tzinfo=UTC)
    result = evaluate_news_lock(
        event,
        event_time=event,
        impact="high",
        currency="GBP",
        scheduled=True,
        importance_stars=3,
        relevance=1.0,
    )
    assert not result.blocked
    assert result.reason == "non_usd_high_impact_context_only"


def test_breaking_high_relevance_event_is_context_only():
    event = datetime(2026, 9, 13, 10, 0, tzinfo=UTC)
    result = evaluate_news_lock(
        event + timedelta(minutes=5),
        event_time=event,
        impact="high",
        scheduled=False,
        importance_stars=None,
        relevance=0.9,
    )
    assert not result.blocked
    assert result.reason == "breaking_news_context_only"


def test_classifier_detects_geopolitical_gold_relevance():
    c = classify_text("Unexpected escalation near Strait of Hormuz", "Oil shipping disruption raises geopolitical risk and safe-haven demand for gold.")
    assert c.event_type == "geopolitical"
    assert "geopolitics" in c.topics
    assert c.gold_relevance > 0.5
    assert c.gold_bias == "bullish"


def test_classifier_can_mark_conflicting_forces():
    c = classify_text("War raises safe-haven demand while Fed signals rate hike", "Higher yields and geopolitical uncertainty pull gold in opposite directions.")
    assert c.gold_bias == "conflicted"




def test_calendar_surprise_flag_maps_to_usd_and_gold_bias():
    assert infer_usd_gold_bias_from_calendar_flag(1) == ("bullish", "bearish")
    assert infer_usd_gold_bias_from_calendar_flag(2) == ("bearish", "bullish")
    assert infer_usd_gold_bias_from_calendar_flag(0) == ("neutral", "neutral")
    assert infer_usd_gold_bias_from_calendar_flag(None) == ("neutral", "neutral")


def test_classifier_exposes_usd_direction():
    hawkish = classify_text("Fed signals rate hike", "Higher yields support the dollar.")
    dovish = classify_text("Fed signals rate cut", "Lower yields pressure the dollar.")
    assert hawkish.usd_bias == "bullish"
    assert dovish.usd_bias == "bearish"


def test_macro_state_downweights_irrelevant_breaking_events():
    now = pd.Timestamp("2026-09-13T12:00:00Z")
    events = pd.DataFrame([
        {
            "published_at": "2026-09-13T11:55:00Z",
            "impact": "low",
            "gold_bias": "bullish",
            "usd_bias": "neutral",
            "gold_relevance": 0.05,
            "usd_relevance": 0.05,
            "confidence": 0.50,
            "topics": ["geopolitics"],
        },
        {
            "published_at": "2026-09-13T11:50:00Z",
            "impact": "high",
            "gold_bias": "bearish",
            "usd_bias": "bullish",
            "gold_relevance": 1.0,
            "usd_relevance": 1.0,
            "confidence": 0.95,
            "topics": ["monetary_policy", "yields"],
        },
    ])
    state = build_macro_state(events, now)
    assert state.gold_bias == "bearish"
    assert state.usd_bias == "bullish"


def test_macro_state_conflict_is_explicit():
    now = pd.Timestamp("2026-09-13T12:00:00Z")
    events = pd.DataFrame([
        {"published_at": "2026-09-13T09:00:00Z", "impact": "high", "gold_bias": "bullish", "usd_relevance": 0.9, "topics": ["geopolitics"], "usd_bias": "bullish"},
        {"published_at": "2026-09-13T10:00:00Z", "impact": "high", "gold_bias": "bearish", "usd_relevance": 0.9, "topics": ["monetary_policy", "yields"], "usd_bias": "bullish"},
    ])
    state = build_macro_state(events, now)
    assert state.conflict
    assert state.active_high_impact_events == 2


def test_gdelt_dateadded_normalizes_numeric_values():
    raw = pd.Series([20250106153000.0, 20250106160000])
    out = _normalize_gdelt_dateadded(raw)
    assert out.notna().all()
    assert str(out.iloc[0]) == "2025-01-06 15:30:00+00:00"
