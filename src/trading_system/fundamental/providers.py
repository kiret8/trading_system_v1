from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .classifier import classify_text
from .schema import NewsEvent


def _get_json(url: str, headers: dict[str, str] | None = None) -> dict:
    req = Request(url, headers=headers or {"User-Agent": "trading-system/0.1"})
    with urlopen(req, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


def _parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    value = value.strip()
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
            try:
                dt = datetime.strptime(value, fmt)
                break
            except ValueError:
                continue
        else:
            return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _event_id(source: str, title: str, timestamp: datetime) -> str:
    raw = f"{source}|{timestamp.isoformat()}|{title}".encode()
    return hashlib.sha256(raw).hexdigest()[:20]


def fetch_alpha_vantage_news(*, api_key: str, limit: int = 100, time_from: str | None = None, time_to: str | None = None) -> list[NewsEvent]:
    params = {
        "function": "NEWS_SENTIMENT",
        "tickers": "FOREX:USD",
        "topics": "economy_macro,economy_monetary,economy_fiscal,energy_transportation,financial_markets",
        "sort": "LATEST",
        "limit": str(limit),
        "apikey": api_key,
    }
    if time_from:
        params["time_from"] = time_from
    if time_to:
        params["time_to"] = time_to
    data = _get_json("https://www.alphavantage.co/query?" + urlencode(params))
    out: list[NewsEvent] = []
    for item in data.get("feed", []):
        published = _parse_dt(item.get("time_published"))
        if published is None:
            continue
        title = str(item.get("title", "")).strip()
        summary = str(item.get("summary", "")).strip()
        c = classify_text(title, summary)
        out.append(
            NewsEvent(
                event_id=_event_id("alpha_vantage", title, published),
                published_at=published,
                event_at=None,
                source=str(item.get("source", "Alpha Vantage")),
                title=title,
                event_type=c.event_type,
                impact=c.impact,
                scheduled=False,
                importance_stars=None,
                usd_relevance=c.usd_relevance,
                gold_relevance=c.gold_relevance,
                gold_bias=c.gold_bias,
                confidence=c.confidence,
                topics=c.topics,
                summary=summary,
                source_url=str(item.get("url", "")),
            )
        )
    return out


def fetch_trading_economics_calendar(*, api_key: str, country: str = "United States", start: str | None = None, end: str | None = None) -> list[NewsEvent]:
    path = f"https://api.tradingeconomics.com/calendar/country/{country}"
    if start and end:
        path += f"/{start}/{end}"
    params = {"c": api_key}
    data = _get_json(path + "?" + urlencode(params))
    if not isinstance(data, list):
        return []
    out: list[NewsEvent] = []
    for item in data:
        event_at = _parse_dt(item.get("Date") or item.get("date"))
        if event_at is None:
            continue
        title = str(item.get("Event") or item.get("event") or item.get("Category") or "").strip()
        importance = item.get("Importance", item.get("importance"))
        try:
            stars = int(importance) if importance is not None else None
        except (TypeError, ValueError):
            stars = None
        if stars not in {1, 2, 3}:
            stars = None
        c = classify_text(title, str(item.get("Description") or ""))
        impact = {1: "low", 2: "medium", 3: "high"}.get(stars, c.impact)
        out.append(
            NewsEvent(
                event_id=_event_id("trading_economics", title, event_at),
                published_at=event_at,
                event_at=event_at,
                source="Trading Economics",
                title=title,
                event_type="economic_calendar",
                impact=impact,
                scheduled=True,
                importance_stars=stars,
                usd_relevance=c.usd_relevance,
                gold_relevance=c.gold_relevance,
                gold_bias=c.gold_bias,
                confidence=max(c.confidence, 0.80 if stars == 3 else c.confidence),
                topics=c.topics,
                summary=str(item.get("Description") or ""),
                source_url="",
            )
        )
    return out


def env_api_keys() -> dict[str, str]:
    return {
        "alpha_vantage": os.getenv("ALPHAVANTAGE_API_KEY", ""),
        "trading_economics": os.getenv("TRADINGECONOMICS_API_KEY", ""),
    }
