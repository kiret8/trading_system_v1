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
    now = now if now.tzinfo else now.replace(tzinfo=timezone.utc)
    if event_time is None:
        return NewsLock(False, "no_event_time", None, None)
    event_time = event_time if event_time.tzinfo else event_time.replace(tzinfo=timezone.utc)
    delta = (now - event_time).total_seconds() / 60.0

    if scheduled:
        if importance_stars != 3:
            return NewsLock(False, "scheduled_non_three_star", None, delta)
        start = event_time - timedelta(minutes=pre_minutes)
        end = event_time + timedelta(minutes=post_minutes)
    else:
        if impact != "high" or relevance < min_breaking_relevance:
            return NewsLock(False, "breaking_event_not_high_relevance", None, delta)
        start = event_time - timedelta(minutes=breaking_pre_minutes)
        end = event_time + timedelta(minutes=breaking_post_minutes)

    if start <= now <= end:
        return NewsLock(True, "high_impact_news_window", end, delta)
    return NewsLock(False, "outside_news_window", end, delta)
