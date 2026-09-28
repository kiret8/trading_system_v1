from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

IMPACT_LEVELS = {"low", "medium", "high"}
EVENT_TYPES = {
    "economic_calendar",
    "central_bank",
    "government_statement",
    "geopolitical",
    "trade_policy",
    "energy_supply",
    "financial_stability",
    "macro_report",
    "other",
}


@dataclass(frozen=True)
class NewsEvent:
    event_id: str
    published_at: datetime
    event_at: datetime | None
    source: str
    title: str
    event_type: str
    impact: str
    scheduled: bool
    importance_stars: int | None
    usd_relevance: float
    gold_relevance: float
    gold_bias: str
    confidence: float
    currency: str | None = None
    usd_bias: str = "neutral"
    topics: tuple[str, ...] = ()
    summary: str = ""
    source_url: str = ""
    actual: float | None = None
    forecast: float | None = None
    previous: float | None = None

    def __post_init__(self) -> None:
        if self.currency is not None:
            normalized_currency = str(self.currency).strip().upper()
            object.__setattr__(self, "currency", normalized_currency or None)
        if self.event_type not in EVENT_TYPES:
            raise ValueError(f"Unsupported event_type: {self.event_type}")
        if self.impact not in IMPACT_LEVELS:
            raise ValueError(f"Unsupported impact: {self.impact}")
        if not 0.0 <= self.usd_relevance <= 1.0 or not 0.0 <= self.gold_relevance <= 1.0:
            raise ValueError("Relevance values must be between 0 and 1")
        if self.gold_bias not in {"bullish", "bearish", "neutral", "conflicted"}:
            raise ValueError(f"Unsupported gold_bias: {self.gold_bias}")
        if self.usd_bias not in {"bullish", "bearish", "neutral", "conflicted"}:
            raise ValueError(f"Unsupported usd_bias: {self.usd_bias}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        if self.importance_stars is not None and self.importance_stars not in {1, 2, 3}:
            raise ValueError("importance_stars must be 1, 2, 3, or None")

    def to_dict(self) -> dict[str, Any]:
        row = asdict(self)
        row["published_at"] = self.published_at.isoformat()
        row["event_at"] = self.event_at.isoformat() if self.event_at else None
        row["topics"] = list(self.topics)
        return row
