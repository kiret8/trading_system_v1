from __future__ import annotations

from dataclasses import dataclass
import pandas as pd
from zoneinfo import ZoneInfo

from .macro_state import build_macro_state
from .rules import evaluate_news_lock

SKOPJE = ZoneInfo("Europe/Skopje")
SESSION_START_MINUTE = 45
SESSION_END_MINUTE = 22 * 60 + 45


@dataclass(frozen=True)
class FundamentalSnapshot:
    timestamp: pd.Timestamp
    available: bool
    gold_bias: str
    usd_bias: str
    geopolitical_risk: str
    inflation_pressure: str
    monetary_policy_bias: str
    energy_pressure: str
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
    if events.attrs.get("_prepared_news_events") is True:
        return events
    x = events.copy()
    if "published_at" not in x.columns:
        return pd.DataFrame()
    x["published_at"] = pd.to_datetime(x["published_at"], utc=True, errors="coerce")
    if "event_at" not in x.columns:
        x["event_at"] = pd.NaT
    else:
        x["event_at"] = pd.to_datetime(x["event_at"], utc=True, errors="coerce")
    if "currency" not in x.columns:
        x["currency"] = None
    x["currency"] = x["currency"].map(lambda value: str(value).strip().upper() if value else None)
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
    out = x.dropna(subset=["published_at"]).sort_values("published_at").reset_index(drop=True)
    out.attrs["_prepared_news_events"] = True
    return out


def prepare_daily_context(events: pd.DataFrame | None) -> pd.DataFrame:
    """Normalize GDELT daily context to causal availability rows.

    The source file is date-level and non-causal. Each daily row is therefore
    usable only from its next UTC midnight, exposed here as published_at for
    replay purposes. This synthetic timestamp is an information-availability
    boundary, not an article publication timestamp.
    """
    if events is None or events.empty:
        return pd.DataFrame()
    if events.attrs.get("_prepared_daily_context") is True:
        return events
    x = events.copy()
    if "available_at" in x.columns:
        x["published_at"] = pd.to_datetime(x["available_at"], utc=True, errors="coerce")
    elif "day" in x.columns:
        days = pd.to_datetime(x["day"], errors="coerce")
        x["published_at"] = days.dt.tz_localize("UTC") + pd.Timedelta(days=1)
    else:
        return pd.DataFrame()

    defaults = {
        "event_at": pd.NaT,
        "impact": "medium",
        "scheduled": False,
        "importance_stars": pd.NA,
        "gold_bias": "neutral",
        "usd_bias": "neutral",
        "gold_relevance": 0.0,
        "usd_relevance": 0.0,
        "confidence": 0.0,
        "topics": ("geopolitics", "gdelt_daily_context"),
        "source": "GDELT_DAILY_CONTEXT",
        "title": "GDELT daily geopolitical context",
    }
    for col, default in defaults.items():
        if col not in x.columns:
            x[col] = [default] * len(x)

    def topic_value(value):
        if isinstance(value, (list, tuple, set)):
            return list(value)
        text = str(value).strip()
        if not text or text.lower() in {"none", "nan", "<na>"}:
            return ["geopolitics", "gdelt_daily_context"]
        return [part for part in text.split(";") if part] or ["geopolitics", "gdelt_daily_context"]

    x["topics"] = x["topics"].map(topic_value)
    x["event_at"] = pd.to_datetime(x["event_at"], utc=True, errors="coerce")
    x["scheduled"] = False
    x["impact"] = x["impact"].astype(str).str.lower().replace({"nan": "medium", "none": "medium"})
    x["source"] = x["source"].astype(str)
    x["title"] = x["title"].astype(str)
    if "availability_status" not in x.columns:
        x["availability_status"] = "available"
    else:
        x["availability_status"] = (
            x["availability_status"]
            .astype(str)
            .str.strip()
            .str.lower()
            .replace({"nan": "available", "none": "available", "": "available"})
        )
    if "availability_error" not in x.columns:
        x["availability_error"] = ""
    out = x.dropna(subset=["published_at"]).sort_values("published_at").reset_index(drop=True)
    out.attrs["_prepared_daily_context"] = True
    return out


def daily_context_missing_days(
    events: pd.DataFrame | None,
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    warmup_hours: int = 72,
) -> list[str]:
    """UTC days in the replay window (plus warm-up) with no daily-context row."""
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
    end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")
    expected = pd.date_range(
        (start - pd.Timedelta(hours=warmup_hours)).date(),
        (end - pd.Timedelta(days=1)).date(),
        freq="D",
    ).date
    x = prepare_daily_context(events)
    present = (
        set(pd.to_datetime(x["day"], errors="coerce").dt.date.dropna())
        if not x.empty and "day" in x.columns
        else set()
    )
    return [day.isoformat() for day in expected if day not in present]


def _daily_context_events_at(events: pd.DataFrame | None, now: pd.Timestamp) -> pd.DataFrame:
    x = prepare_daily_context(events)
    if x.empty:
        return x
    x = x[x["published_at"] <= now].copy()
    if "availability_status" in x.columns:
        x = x[x["availability_status"] == "available"].copy()
    return x

def news_lock_at(
    events: pd.DataFrame,
    now: pd.Timestamp,
    *,
    pre_minutes: int = 15,
    post_minutes: int = 15,
) -> tuple[bool, str]:
    """Vectorized scheduled-news lock check.

    Only scheduled USD high-impact events can block setup reading. The previous
    row-by-row evaluator was correct but extremely expensive when replaying
    thousands of historical setup timestamps.
    """
    if events is None or events.empty:
        return False, "no_news_data"

    now = pd.Timestamp(now)
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    else:
        now = now.tz_convert("UTC")

    scheduled = (
        events["scheduled"].fillna(False).astype(bool)
        if "scheduled" in events.columns
        else events["event_at"].notna() if "event_at" in events.columns else pd.Series(False, index=events.index)
    )
    impact = (
        events["impact"].astype("string").str.strip().str.lower()
        if "impact" in events.columns
        else pd.Series("low", index=events.index, dtype="string")
    )
    currency = (
        events["currency"].astype("string").str.strip().str.upper()
        if "currency" in events.columns
        else pd.Series(pd.NA, index=events.index, dtype="string")
    )

    candidates = events.index[scheduled & impact.eq("high") & currency.eq("USD")]
    if len(candidates) == 0:
        return False, "outside_news_window"

    if "event_at" in events.columns:
        event_times = pd.to_datetime(events.loc[candidates, "event_at"], utc=True, errors="coerce")
    else:
        event_times = pd.Series(pd.NaT, index=candidates, dtype="datetime64[ns, UTC]")

    if "published_at" in events.columns:
        published = pd.to_datetime(events.loc[candidates, "published_at"], utc=True, errors="coerce")
        event_times = event_times.where(event_times.notna(), published)

    start = now - pd.Timedelta(minutes=pre_minutes)
    end = now + pd.Timedelta(minutes=post_minutes)
    blocked = event_times.notna() & event_times.ge(start) & event_times.le(end)
    if bool(blocked.any()):
        return True, "high_impact_news_window"
    return False, "outside_news_window"


def snapshot_at(
    events: pd.DataFrame | None,
    now: pd.Timestamp,
    *,
    lookback_hours: int = 72,
    pre_minutes: int = 15,
    post_minutes: int = 15,
    daily_context: pd.DataFrame | None = None,
) -> FundamentalSnapshot:
    x = prepare_news_events(events)
    now = pd.Timestamp(now)
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    else:
        now = now.tz_convert("UTC")

    daily_available = _daily_context_events_at(daily_context, now)
    if not daily_available.empty:
        daily_available["event_at"] = pd.NaT
        daily_available["scheduled"] = False
        x = pd.concat([x, daily_available], ignore_index=True, sort=False)
        x = x.sort_values("published_at").reset_index(drop=True)

    if x.empty:
        return FundamentalSnapshot(
            timestamp=now,
            available=False,
            gold_bias="neutral",
            usd_bias="neutral",
            geopolitical_risk="low",
            inflation_pressure="low",
            monetary_policy_bias="neutral",
            energy_pressure="low",
            macro_confidence=0.0,
            macro_conflict=False,
            gold_score=0.0,
            active_high_impact_events=0,
            news_lock_active=False,
            news_lock_reason="no_news_data",
            lookback_hours=lookback_hours,
        )

    available = x[x["published_at"] <= now].copy()
    if available.empty:
        return FundamentalSnapshot(
            timestamp=now,
            available=False,
            gold_bias="neutral",
            usd_bias="neutral",
            geopolitical_risk="low",
            inflation_pressure="low",
            monetary_policy_bias="neutral",
            energy_pressure="low",
            macro_confidence=0.0,
            macro_conflict=False,
            gold_score=0.0,
            active_high_impact_events=0,
            news_lock_active=False,
            news_lock_reason="no_events_known_at_timestamp",
            lookback_hours=lookback_hours,
        )

    state = build_macro_state(available, now, lookback_hours=lookback_hours)
    blocked, lock_reason = news_lock_at(x, now, pre_minutes=pre_minutes, post_minutes=post_minutes)

    scheduled = (
        x["scheduled"].fillna(False).astype(bool)
        if "scheduled" in x.columns
        else x["event_at"].notna() if "event_at" in x.columns else pd.Series(False, index=x.index)
    )
    impact = (
        x["impact"].astype("string").str.strip().str.lower()
        if "impact" in x.columns
        else pd.Series("low", index=x.index, dtype="string")
    )
    currency = (
        x["currency"].astype("string").str.strip().str.upper()
        if "currency" in x.columns
        else pd.Series(pd.NA, index=x.index, dtype="string")
    )
    candidate_mask = scheduled & impact.eq("high") & currency.eq("USD")
    if "event_at" in x.columns:
        active_times = pd.to_datetime(x.loc[candidate_mask, "event_at"], utc=True, errors="coerce")
    else:
        active_times = pd.Series(pd.NaT, index=x.index[candidate_mask], dtype="datetime64[ns, UTC]")
    published_active = pd.to_datetime(x.loc[candidate_mask, "published_at"], utc=True, errors="coerce")
    active_times = active_times.where(active_times.notna(), published_active)
    active = int(
        (
            active_times.notna()
            & active_times.ge(now - pd.Timedelta(minutes=post_minutes))
            & active_times.le(now + pd.Timedelta(minutes=pre_minutes))
        ).sum()
    )

    return FundamentalSnapshot(
        timestamp=now,
        available=True,
        gold_bias=state.gold_bias,
        usd_bias=state.usd_bias,
        geopolitical_risk=state.geopolitical_risk,
        inflation_pressure=state.inflation_pressure,
        monetary_policy_bias=state.monetary_policy_bias,
        energy_pressure=state.energy_pressure,
        macro_confidence=float(state.macro_confidence),
        macro_conflict=bool(state.conflict),
        gold_score=float(state.gold_bias == "bullish") - float(state.gold_bias == "bearish"),
        active_high_impact_events=int(active),
        news_lock_active=bool(blocked),
        news_lock_reason=lock_reason,
        lookback_hours=lookback_hours,
    )


def directional_alignment(snapshot: FundamentalSnapshot, direction: str) -> str:
    if not snapshot.available or snapshot.gold_bias == "neutral":
        return "neutral"
    if snapshot.gold_bias == "bullish":
        return "supportive" if direction == "long" else "conflicting"
    if snapshot.gold_bias == "bearish":
        return "supportive" if direction == "short" else "conflicting"
    return "neutral"


def day_session_open(ts: pd.Timestamp) -> bool:
    """True when new setup reading is allowed by weekday/day rollover rules."""
    local = pd.Timestamp(ts)
    if local.tzinfo is None:
        local = local.tz_localize("UTC")
    local = local.tz_convert(SKOPJE)
    if local.weekday() >= 5:
        return False
    minutes = local.hour * 60 + local.minute
    return SESSION_START_MINUTE <= minutes < SESSION_END_MINUTE


def weekend_close_due(ts: pd.Timestamp, *, close_minute: int = SESSION_END_MINUTE) -> bool:
    """Return True from the Friday weekend-flatten boundary onward.

    Overnight holding is allowed across ordinary weekday rollovers, but no
    managed position may remain open once the Friday session reaches the
    configured weekend boundary.
    """
    local = pd.Timestamp(ts)
    if local.tzinfo is None:
        local = local.tz_localize("UTC")
    local = local.tz_convert(SKOPJE)
    if local.weekday() != 4:
        return False
    minutes = local.hour * 60 + local.minute
    return minutes >= int(close_minute)


def setup_reading_allowed(
    ts: pd.Timestamp,
    events: pd.DataFrame | None = None,
    *,
    pre_news_minutes: int = 15,
    post_news_minutes: int = 15,
) -> tuple[bool, str]:
    """Universal setup-reading gate: day/weekend + high-impact news only."""
    if not day_session_open(ts):
        return False, "outside_daily_session_or_weekend"
    x = prepare_news_events(events)
    blocked, reason = news_lock_at(
        x,
        pd.Timestamp(ts),
        pre_minutes=pre_news_minutes,
        post_minutes=post_news_minutes,
    )
    if blocked:
        return False, reason
    return True, "active"


def high_impact_exit_cutoffs(
    events: pd.DataFrame | None,
    *,
    pre_exit_minutes: int = 3,
) -> list[tuple[pd.Timestamp, str]]:
    """Return causal forced-close timestamps for scheduled 3-star high-impact news.

    Scheduled high-impact calendar events force an exit at T-3 minutes.
    Unscheduled breaking news is descriptive fundamental context only and never
    creates a forced-close timestamp.
    """
    x = prepare_news_events(events)
    if x.empty:
        return []
    out: list[tuple[pd.Timestamp, str]] = []
    for row in x.itertuples(index=False):
        impact = str(getattr(row, "impact", "low")).lower()
        if not bool(getattr(row, "scheduled", False)):
            continue
        if impact != "high":
            continue
        if str(getattr(row, "currency", "") or "").upper() != "USD":
            continue
        event_at = getattr(row, "event_at", pd.NaT)
        event_time = event_at if pd.notna(event_at) else pd.NaT
        if pd.isna(event_time):
            continue
        cutoff = pd.Timestamp(event_time) - pd.Timedelta(minutes=pre_exit_minutes)
        out.append((cutoff, "high_impact_news_force_close_scheduled"))
    return sorted(out, key=lambda x: x[0])
