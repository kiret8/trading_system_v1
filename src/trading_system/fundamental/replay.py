from __future__ import annotations

from dataclasses import dataclass
import pandas as pd

from .macro_state import build_macro_state
from .rules import evaluate_news_lock


@dataclass(frozen=True)
class FundamentalSnapshot:
    timestamp: pd.Timestamp
    available: bool
    gold_bias: str
    usd_bias: str
    macro_confidence: float
    macro_conflict: bool
    gold_score: float
    active_high_impact_events: int
    news_lock_active: bool
    news_lock_reason: str
    lookback_hours: int


def prepare_news_events(events: pd.DataFrame | None) -> pd.DataFrame:
    if events is None or events.empty:
        return pd.DataFrame()
    x = events.copy()
    if "published_at" not in x.columns:
        return pd.DataFrame()
    x["published_at"] = pd.to_datetime(x["published_at"], utc=True, errors="coerce")
    if "event_at" not in x.columns:
        x["event_at"] = pd.NaT
    else:
        x["event_at"] = pd.to_datetime(x["event_at"], utc=True, errors="coerce")
    if "impact" not in x.columns:
        x["impact"] = "low"
    x["impact"] = x["impact"].astype(str).str.lower()
    if "scheduled" not in x.columns:
        x["scheduled"] = x["event_at"].notna()
    else:
        x["scheduled"] = x["scheduled"].fillna(False).astype(bool)
    for col, default in (
        ("importance_stars", pd.NA),
        ("gold_bias", "neutral"),
        ("usd_bias", "neutral"),
        ("usd_relevance", 0.0),
        ("gold_relevance", 0.0),
        ("topics", None),
    ):
        if col not in x.columns:
            x[col] = default
    return x.dropna(subset=["published_at"]).sort_values("published_at").reset_index(drop=True)


def news_lock_at(
    events: pd.DataFrame,
    now: pd.Timestamp,
    *,
    pre_minutes: int = 15,
    post_minutes: int = 15,
) -> tuple[bool, str]:
    if events.empty:
        return False, "no_news_data"
    now = pd.Timestamp(now)
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    else:
        now = now.tz_convert("UTC")
    for row in events.itertuples(index=False):
        published = getattr(row, "published_at")
        scheduled = bool(getattr(row, "scheduled", False))
        event_at = getattr(row, "event_at", pd.NaT)
        event_time = event_at if scheduled and pd.notna(event_at) else published
        if pd.isna(event_time):
            continue
        lock = evaluate_news_lock(
            now.to_pydatetime(),
            event_time=pd.Timestamp(event_time).to_pydatetime(),
            impact=str(getattr(row, "impact", "low")),
            scheduled=scheduled,
            importance_stars=(
                int(getattr(row, "importance_stars"))
                if getattr(row, "importance_stars", pd.NA) is not pd.NA
                and pd.notna(getattr(row, "importance_stars"))
                else None
            ),
            relevance=float(max(
                pd.to_numeric(getattr(row, "usd_relevance", 0.0), errors="coerce") or 0.0,
                pd.to_numeric(getattr(row, "gold_relevance", 0.0), errors="coerce") or 0.0,
            )),
            pre_minutes=pre_minutes,
            post_minutes=post_minutes,
            breaking_pre_minutes=0,
            breaking_post_minutes=post_minutes,
        )
        if lock.blocked:
            return True, lock.reason
    return False, "outside_news_window"


def snapshot_at(
    events: pd.DataFrame | None,
    now: pd.Timestamp,
    *,
    lookback_hours: int = 72,
    pre_minutes: int = 15,
    post_minutes: int = 15,
) -> FundamentalSnapshot:
    x = prepare_news_events(events)
    now = pd.Timestamp(now)
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    else:
        now = now.tz_convert("UTC")
    if x.empty:
        return FundamentalSnapshot(
            now, False, "neutral", "neutral", 0.0, False, 0.0, 0, False, "no_news_data", lookback_hours
        )

    available = x[x["published_at"] <= now].copy()
    if available.empty:
        return FundamentalSnapshot(
            now, False, "neutral", "neutral", 0.0, False, 0.0, 0, False, "no_events_known_at_timestamp", lookback_hours
        )

    state = build_macro_state(available, now, lookback_hours=lookback_hours)

    start = now - pd.Timedelta(minutes=post_minutes)
    end = now + pd.Timedelta(minutes=pre_minutes)
    active = 0
    lock_reason = "outside_news_window"
    for row in x.itertuples(index=False):
        event_time = getattr(row, "event_at", pd.NaT)
        scheduled = bool(getattr(row, "scheduled", False))
        ref_time = event_time if scheduled and pd.notna(event_time) else getattr(row, "published_at")
        if pd.isna(ref_time):
            continue
        # The helper below applies the exact causal rule. This quick count is only
        # for reporting currently relevant high-impact events.
        if abs((pd.Timestamp(ref_time) - now).total_seconds()) <= pre_minutes * 60:
            if str(getattr(row, "impact", "low")).lower() == "high":
                active += 1
    blocked, lock_reason = news_lock_at(x, now, pre_minutes=pre_minutes, post_minutes=post_minutes)
    return FundamentalSnapshot(
        timestamp=now,
        available=True,
        gold_bias=state.gold_bias,
        usd_bias=state.usd_bias,
        macro_confidence=float(state.macro_confidence),
        macro_conflict=bool(state.conflict),
        gold_score=float(state.gold_bias == "bullish") - float(state.gold_bias == "bearish"),
        active_high_impact_events=int(active),
        news_lock_active=blocked,
        news_lock_reason=lock_reason,
        lookback_hours=lookback_hours,
    )


def directional_alignment(snapshot: FundamentalSnapshot, direction: str) -> str:
    if not snapshot.available or snapshot.macro_conflict or snapshot.gold_bias == "neutral":
        return "neutral"
    if snapshot.gold_bias == "bullish":
        return "supportive" if direction == "long" else "conflicting"
    if snapshot.gold_bias == "bearish":
        return "supportive" if direction == "short" else "conflicting"
    return "neutral"
