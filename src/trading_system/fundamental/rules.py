from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone


@dataclass(frozen=True)
class NewsLock:
    blocked: bool
    reason: str
    until: datetime | None
    minutes_from_event: float | None


def evaluate_news_lock(
    now: datetime,
    *,
    event_time: datetime | None,
    impact: str,
    currency: str | None = None,
    scheduled: bool,
    importance_stars: int | None,
    relevance: float,
    pre_minutes: int = 15,
    post_minutes: int = 15,
    breaking_pre_minutes: int = 0,
    breaking_post_minutes: int = 15,
    min_breaking_relevance: float = 0.60,
) -> NewsLock:
    """Apply the news entry lock using normalized impact.

    For scheduled calendar events, the upstream calendar provider normalizes
    3-star events to impact="high"; 1- and 2-star events are normalized to
    low/medium and therefore do not lock trading.

    Unscheduled breaking news is context-only: it can influence the
    descriptive fundamental state, but it never activates the scheduled-news
    entry lock.
    """
    now = now if now.tzinfo else now.replace(tzinfo=timezone.utc)
    if event_time is None:
        return NewsLock(False, "no_event_time", None, None)
    event_time = event_time if event_time.tzinfo else event_time.replace(tzinfo=timezone.utc)
    delta = (now - event_time).total_seconds() / 60.0
    impact = str(impact).strip().lower()
    currency = str(currency or "").strip().upper()

    if not scheduled:
        return NewsLock(
            False,
            "breaking_news_context_only",
            event_time + timedelta(minutes=post_minutes),
            delta,
        )

    if impact != "high":
        return NewsLock(
            False,
            "non_high_impact",
            event_time + timedelta(minutes=post_minutes),
            delta,
        )

    if currency != "USD":
        return NewsLock(False, "non_usd_high_impact_context_only", event_time + timedelta(minutes=post_minutes), delta)

    if scheduled:
        start = event_time - timedelta(minutes=pre_minutes)
        end = event_time + timedelta(minutes=post_minutes)
    else:
        # Unreachable because breaking events are context-only.
        start = event_time + timedelta(minutes=breaking_pre_minutes)
        end = event_time + timedelta(minutes=breaking_post_minutes)

    if start <= now <= end:
        return NewsLock(True, "high_impact_news_window", end, delta)
    return NewsLock(False, "outside_news_window", end, delta)
