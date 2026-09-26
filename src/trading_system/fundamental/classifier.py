from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Classification:
    event_type: str
    impact: str
    usd_relevance: float
    gold_relevance: float
    gold_bias: str
    usd_bias: str
    confidence: float
    topics: tuple[str, ...]
    reason: str


HIGH_TERMS = {
    "fomc", "fed", "federal reserve", "interest rate", "rate decision", "cpi", "ppi",
    "nonfarm payrolls", "nfp", "payrolls", "war", "ceasefire", "sanction", "tariff",
    "strait of hormuz", "hormuz", "iran", "israel", "ukraine", "russia", "default",
    "banking crisis", "emergency meeting", "capital controls", "military strike",
}
MEDIUM_TERMS = {
    "retail sales", "unemployment", "jobless claims", "gdp", "ism", "pmi", "consumer confidence",
    "trade balance", "oil", "crude", "opec", "treasury yield", "bond yield", "dollar",
}
GOLD_POSITIVE = {
    "safe haven", "geopolitical risk", "war", "military strike", "sanction", "easing",
    "rate cut", "dovish", "lower yields", "weaker dollar", "uncertainty",
}
GOLD_NEGATIVE = {
    "rate hike", "hawkish", "higher yields", "stronger dollar", "hot inflation", "surging yields",
    "tightening",
}
USD_POSITIVE = {
    "rate hike", "hawkish", "higher yields", "stronger dollar", "tightening", "robust growth",
    "strong jobs", "strong payrolls", "safe haven", "risk-off",
}
USD_NEGATIVE = {
    "rate cut", "dovish", "lower yields", "weaker dollar", "easing", "recession",
    "economic slowdown", "weak jobs", "weak payrolls",
}
MACRO_TOPICS = {
    "inflation": {"cpi", "ppi", "inflation", "prices"},
    "monetary_policy": {"fed", "fomc", "interest rate", "rate decision", "hawkish", "dovish", "rate cut", "rate hike"},
    "fiscal_policy": {"tax", "government spending", "budget", "deficit"},
    "trade_policy": {"tariff", "trade war", "sanction", "export control"},
    "geopolitics": {"war", "ceasefire", "iran", "israel", "ukraine", "russia", "hormuz", "military", "strike"},
    "energy": {"oil", "crude", "opec", "energy", "hormuz"},
    "growth": {"gdp", "pmi", "ism", "retail sales", "jobs", "payrolls", "unemployment"},
    "yields": {"treasury yield", "bond yield", "10-year", "real yields", "yields"},
}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def classify_text(title: str, summary: str = "") -> Classification:
    text = _norm(f"{title} {summary}")
    hits = {term for term in HIGH_TERMS if term in text}
    medium_hits = {term for term in MEDIUM_TERMS if term in text}

    if hits:
        impact = "high"
    elif medium_hits:
        impact = "medium"
    else:
        impact = "low"

    usd_terms = {"fed", "fomc", "interest rate", "cpi", "ppi", "payrolls", "dollar", "treasury", "tariff", "sanction", "gdp", "retail sales", "unemployment"}
    usd_hits = sum(1 for term in usd_terms if term in text)
    usd_relevance = min(1.0, 0.2 + 0.15 * usd_hits) if usd_hits else 0.05

    gold_terms = {"gold", "bullion", "safe haven", "geopolitical", "hormuz", "iran", "oil", "fed", "interest rate", "yields", "dollar", "sanction"}
    gold_hits = sum(1 for term in gold_terms if term in text)
    gold_relevance = min(1.0, 0.25 + 0.12 * gold_hits) if gold_hits else 0.05

    pos = sum(1 for term in GOLD_POSITIVE if term in text)
    neg = sum(1 for term in GOLD_NEGATIVE if term in text)
    if pos and neg and abs(pos - neg) <= 1:
        gold_bias = "conflicted"
    elif pos > neg:
        gold_bias = "bullish"
    elif neg > pos:
        gold_bias = "bearish"
    else:
        gold_bias = "neutral"

    usd_pos = sum(1 for term in USD_POSITIVE if term in text)
    usd_neg = sum(1 for term in USD_NEGATIVE if term in text)
    if usd_pos and usd_neg and abs(usd_pos - usd_neg) <= 1:
        usd_bias = "conflicted"
    elif usd_pos > usd_neg:
        usd_bias = "bullish"
    elif usd_neg > usd_pos:
        usd_bias = "bearish"
    else:
        usd_bias = "neutral"

    topics: list[str] = []
    for topic, terms in MACRO_TOPICS.items():
        if any(term in text for term in terms):
            topics.append(topic)

    confidence = min(0.98, 0.50 + 0.05 * len(hits | medium_hits) + 0.05 * min(3, pos + neg))
    reason = f"high_hits={sorted(hits)}, medium_hits={sorted(medium_hits)}, gold_pos={pos}, gold_neg={neg}"
    event_type = "economic_calendar" if any(t in text for t in {"cpi", "ppi", "payrolls", "gdp", "fomc", "fed", "retail sales", "unemployment"}) else "other"
    if any(t in text for t in {"war", "ceasefire", "iran", "israel", "ukraine", "russia", "hormuz", "military", "strike"}):
        event_type = "geopolitical"
    elif any(t in text for t in {"tariff", "trade war", "sanction", "export control"}):
        event_type = "trade_policy"
    elif any(t in text for t in {"oil", "crude", "opec", "energy", "hormuz"}):
        event_type = "energy_supply"
    elif any(t in text for t in {"fed", "fomc", "interest rate", "rate cut", "rate hike", "hawkish", "dovish"}):
        event_type = "central_bank"

    return Classification(event_type, impact, usd_relevance, gold_relevance, gold_bias, usd_bias, confidence, tuple(topics), reason)
