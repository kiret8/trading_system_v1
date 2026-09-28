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
    return x.dropna(subset=["published_at"]).sort_values("published_at").reset_index(drop=True)


def prepare_daily_context(events: pd.DataFrame | None) -> pd.DataFrame:
    """Normalize GDELT daily context to causal availability rows.

    The source file is date-level and non-causal. Each daily row is therefore
    usable only from its next UTC midnight, exposed here as published_at for
    replay purposes. This synthetic timestamp is an information-availability
    boundary, not an article publication timestamp.
    """
    if events is None or events.empty:
        return pd.DataFrame()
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
    return x.dropna(subset=["published_at"]).sort_values("published_at").reset_index(drop=True)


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
            currency=getattr(row, "currency", None),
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
    active = 0
    for row in x.itertuples(index=False):
        event_time = getattr(row, "event_at", pd.NaT)
        scheduled = bool(getattr(row, "scheduled", False))
        ref_time = event_time if scheduled and pd.notna(event_time) else getattr(row, "published_at")
        if pd.isna(ref_time):
            continue
        delta = (pd.Timestamp(ref_time) - now).total_seconds()
        if -post_minutes * 60 <= delta <= pre_minutes * 60 and str(getattr(row, "impact", "low")).lower() == "high" and str(getattr(row, "currency", "") or "").upper() == "USD" and scheduled:
            active += 1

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
