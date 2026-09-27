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
    """Build a causal, relevance-weighted macro/fundamental state.

    Each event remains available to the model, but its directional influence is
    scaled by market impact, source confidence, asset relevance, and recency.
    This prevents numerous weak/local breaking events from overpowering a few
    directly USD/gold-relevant macro events.
    """
    if not isinstance(now, pd.Timestamp):
        now = pd.Timestamp(now)
    now = now.tz_convert("UTC") if now.tzinfo else now.tz_localize("UTC")

    x = events.copy()
    if x.empty:
        return MacroState(now, "neutral", "neutral", "low", "low", "neutral", "low", 0.0, 0, False)

    x["published_at"] = pd.to_datetime(x["published_at"], utc=True, errors="coerce")
    x = x.dropna(subset=["published_at"]).copy()
    start_time = now - pd.Timedelta(hours=lookback_hours)
    x = x[(x["published_at"] >= start_time) & (x["published_at"] <= now)].copy()
    if x.empty:
        return MacroState(now, "neutral", "neutral", "low", "low", "neutral", "low", 0.0, 0, False)

    weights = {"high": 3.0, "medium": 1.5, "low": 0.5}
    x["_impact_weight"] = x["impact"].map(weights).fillna(0.5)
    age_hours = (now - x["published_at"]).dt.total_seconds() / 3600.0
    # Smooth freshness decay: recent events matter more, but information does
    # not disappear abruptly inside the 72h causal window.
    x["_recency_weight"] = (0.5 ** (age_hours.clip(lower=0.0) / 24.0)).clip(lower=0.125)
    if "confidence" not in x.columns:
        x["confidence"] = 0.5
    x["_confidence_weight"] = pd.to_numeric(
        x["confidence"], errors="coerce"
    ).fillna(0.5).clip(0.0, 1.0)

    if "gold_relevance" not in x.columns:
        x["gold_relevance"] = 0.05
    if "usd_relevance" not in x.columns:
        x["usd_relevance"] = 0.05
    if "gold_bias" not in x.columns:
        x["gold_bias"] = "neutral"
    if "usd_bias" not in x.columns:
        x["usd_bias"] = "neutral"
    if "topics" not in x.columns:
        x["topics"] = ""

    x["_gold_relevance"] = pd.to_numeric(x["gold_relevance"], errors="coerce").fillna(0.05).clip(0.0, 1.0)
    x["_usd_relevance"] = pd.to_numeric(x["usd_relevance"], errors="coerce").fillna(0.05).clip(0.0, 1.0)
    x["_base_weight"] = x["_impact_weight"] * x["_recency_weight"] * x["_confidence_weight"]

    gold_direction = x["gold_bias"].map({
        "bullish": 1.0,
        "bearish": -1.0,
        "neutral": 0.0,
        "conflicted": 0.0,
    }).fillna(0.0)
    usd_direction = x["usd_bias"].map({
        "bullish": 1.0,
        "bearish": -1.0,
        "neutral": 0.0,
        "conflicted": 0.0,
    }).fillna(0.0)

    gold_signed = x["_base_weight"] * x["_gold_relevance"] * gold_direction
    usd_signed = x["_base_weight"] * x["_usd_relevance"] * usd_direction
    gold_den = float((x["_base_weight"] * x["_gold_relevance"]).sum())
    usd_den = float((x["_base_weight"] * x["_usd_relevance"]).sum())
    gold_score = float(gold_signed.sum() / max(gold_den, 1e-9))
    usd_score = float(usd_signed.sum() / max(usd_den, 1e-9))

    topics = x["topics"].astype(str)
    geo_weight = float((x["_base_weight"] * x["_gold_relevance"] * topics.str.contains("geopolitics", regex=False)).sum())
    inf_weight = float((x["_base_weight"] * topics.str.contains("inflation", regex=False)).sum())
    mon_weight = float((x["_base_weight"] * x["_usd_relevance"] * topics.str.contains("monetary_policy", regex=False)).sum())
    energy_weight = float((x["_base_weight"] * x["_gold_relevance"] * topics.str.contains("energy", regex=False)).sum())
    high_count = int((x["impact"] == "high").sum())

    gold_positive = float(gold_signed[gold_signed > 0].sum())
    gold_negative = float(-gold_signed[gold_signed < 0].sum())
    gold_directional_total = gold_positive + gold_negative
    if gold_directional_total > 0:
        positive_share = gold_positive / gold_directional_total
        negative_share = gold_negative / gold_directional_total
        # Treat the state as conflicted when both directional forces are
        # materially represented. This is scale-independent, so a pair of
        # equally relevant opposing events is not lost merely because the
        # absolute relevance scores are small.
        conflict = positive_share >= 0.15 and negative_share >= 0.15
    else:
        conflict = False

    evidence_coverage = min(1.0, (gold_den + usd_den) / 5.0)
    directional_strength = min(1.0, (abs(gold_score) + abs(usd_score)) / 2.0)
    evidence_density = min(1.0, math.log1p(len(x)) / math.log1p(20))
    confidence = min(
        1.0,
        0.15
        + 0.50 * evidence_coverage
        + 0.25 * directional_strength
        + 0.10 * evidence_density,
    )
    if conflict:
        confidence *= 0.70

    return MacroState(
        timestamp=now,
        usd_bias=_state_from_score(usd_score),
        gold_bias=_state_from_score(gold_score),
        geopolitical_risk=(
            "high" if geo_weight >= 2.0 else
            "medium" if geo_weight >= 0.5 else
            "low"
        ),
        inflation_pressure=(
            "high" if inf_weight >= 2.0 else
            "medium" if inf_weight >= 0.5 else
            "low"
        ),
        monetary_policy_bias=(
            "hawkish" if mon_weight >= 0.25 and usd_score > 0.15 else
            "dovish" if mon_weight >= 0.25 and usd_score < -0.15 else
            "neutral"
        ),
        energy_pressure=(
            "high" if energy_weight >= 2.0 else
            "medium" if energy_weight >= 0.5 else
            "low"
        ),
        macro_confidence=float(confidence),
        active_high_impact_events=high_count,
        conflict=conflict,
    )

