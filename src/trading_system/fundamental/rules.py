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
    scheduled: bool,
    importance_stars: int | None,
    relevance: float,
    pre_minutes: int = 15,
    post_minutes: int = 15,
    breaking_pre_minutes: int = 0,
    breaking_post_minutes: int = 15,
    min_breaking_relevance: float = 0.60,
) -> NewsLock:
    """Apply the news entry lock used by the strategy/backtest.

    Scheduled calendar events block only when they are classified as high
    impact *and* carry the 3-star importance level. The 15-minute pre/post
    window is applied around the scheduled event time.

    Unscheduled breaking high-impact news is causal: the system cannot know it
    before publication, so its lock starts at publication and lasts for the
    configured post window. Breaking news has no calendar star rating, so the
    high-impact classification itself is the gate in that case.
    """
    now = now if now.tzinfo else now.replace(tzinfo=timezone.utc)
    if event_time is None:
        return NewsLock(False, "no_event_time", None, None)
    event_time = event_time if event_time.tzinfo else event_time.replace(tzinfo=timezone.utc)
    delta = (now - event_time).total_seconds() / 60.0
    impact = str(impact).strip().lower()

    if impact != "high":
        return NewsLock(False, "non_high_impact", event_time + timedelta(minutes=post_minutes), delta)

    if scheduled:
        # For scheduled calendar events, only 3-star high-impact events are
        # trading locks. 1- and 2-star calendar items remain informational.
        if importance_stars != 3:
            return NewsLock(False, "scheduled_high_impact_below_3_stars", event_time + timedelta(minutes=post_minutes), delta)
        start = event_time - timedelta(minutes=pre_minutes)
        end = event_time + timedelta(minutes=post_minutes)
    else:
        # Breaking-news publication is the earliest causally knowable time.
        start = event_time + timedelta(minutes=breaking_pre_minutes)
        end = event_time + timedelta(minutes=breaking_post_minutes)

    if start <= now <= end:
        return NewsLock(True, "high_impact_news_window", end, delta)
    return NewsLock(False, "outside_news_window", end, delta)
