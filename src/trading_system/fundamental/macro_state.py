from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math

import pandas as pd


@dataclass(frozen=True)
class MacroState:
    timestamp: pd.Timestamp
    usd_bias: str
    gold_bias: str
    geopolitical_risk: str
    inflation_pressure: str
    monetary_policy_bias: str
    energy_pressure: str
    macro_confidence: float
    active_high_impact_events: int
    conflict: bool


def _direction_counts(events: pd.DataFrame) -> tuple[int, int]:
    bull = int((events["gold_bias"] == "bullish").sum())
    bear = int((events["gold_bias"] == "bearish").sum())
    return bull, bear


def _state_from_score(score: float, eps: float = 0.15) -> str:
    if score > eps:
        return "bullish"
    if score < -eps:
        return "bearish"
    return "neutral"


def build_macro_state(events: pd.DataFrame, now: datetime | pd.Timestamp, lookback_hours: int = 72) -> MacroState:
    if not isinstance(now, pd.Timestamp):
        now = pd.Timestamp(now)
    now = now.tz_convert("UTC") if now.tzinfo else now.tz_localize("UTC")
    x = events.copy()
    if x.empty:
        return MacroState(now, "neutral", "neutral", "low", "low", "neutral", "low", 0.0, 0, False)
    x["published_at"] = pd.to_datetime(x["published_at"], utc=True)
    start = now - pd.Timedelta(hours=lookback_hours)
    x = x[(x["published_at"] >= start) & (x["published_at"] <= now)].copy()
    if x.empty:
        return MacroState(now, "neutral", "neutral", "low", "low", "neutral", "low", 0.0, 0, False)

    weights = {"high": 3.0, "medium": 1.5, "low": 0.5}
    weighted = x["impact"].map(weights).fillna(0.5)
    signed = x["gold_bias"].map({"bullish": 1.0, "bearish": -1.0, "neutral": 0.0, "conflicted": 0.0}).fillna(0.0)
    gold_score = float((weighted * signed).sum() / max(weighted.sum(), 1e-9))

    usd_score = 0.0
    if "usd_bias" in x.columns:
        usd_score = float((weighted * x["usd_bias"].map({"bullish": 1.0, "bearish": -1.0, "neutral": 0.0}).fillna(0.0)).sum() / max(weighted.sum(), 1e-9))
    else:
        hawkish = x["topics"].astype(str).str.contains("monetary_policy|yields", regex=True).astype(float)
        usd_score = float((weighted * hawkish).sum() / max(weighted.sum(), 1e-9))
        usd_score = min(1.0, max(-1.0, usd_score))

    topics = x["topics"].astype(str)
    geo_count = int(topics.str.contains("geopolitics", regex=False).sum())
    inf_count = int(topics.str.contains("inflation", regex=False).sum())
    mon_count = int(topics.str.contains("monetary_policy", regex=False).sum())
    energy_count = int(topics.str.contains("energy", regex=False).sum())
    high_count = int((x["impact"] == "high").sum())
    gold_bull = bool((x["gold_bias"] == "bullish").any())
    gold_bear = bool((x["gold_bias"] == "bearish").any())
    conflict = bool((x["gold_bias"] == "conflicted").any() or (gold_bull and gold_bear) or (gold_score > 0 and usd_score > 0))

    confidence = min(1.0, 0.25 + 0.10 * math.log1p(len(x)) + 0.05 * high_count)
    return MacroState(
        timestamp=now,
        usd_bias=_state_from_score(usd_score),
        gold_bias=_state_from_score(gold_score),
        geopolitical_risk="high" if geo_count >= 2 or (geo_count and high_count) else ("medium" if geo_count else "low"),
        inflation_pressure="high" if inf_count >= 2 else ("medium" if inf_count else "low"),
        monetary_policy_bias="hawkish" if mon_count and usd_score > 0.15 else ("dovish" if mon_count and usd_score < -0.15 else "neutral"),
        energy_pressure="high" if energy_count >= 2 and high_count else ("medium" if energy_count else "low"),
        macro_confidence=confidence,
        active_high_impact_events=high_count,
        conflict=conflict,
    )
