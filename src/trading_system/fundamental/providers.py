from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import pandas as pd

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


def _nullable_float(value: object) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if pd.notna(result) else None


def infer_usd_gold_bias_from_calendar_flag(flag: object) -> tuple[str, str]:
    """Map Forex Factory's release surprise flag to USD/Gold direction.

    Forex Factory documents actualBetterWorse as 1=better, 2=worse, 0/null=neutral.
    This is used only after the scheduled release timestamp is known.
    """
    try:
        value = int(flag)
    except (TypeError, ValueError):
        return "neutral", "neutral"
    if value == 1:
        return "bullish", "bearish"
    if value == 2:
        return "bearish", "bullish"
    return "neutral", "neutral"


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
                currency="USD",
                impact=c.impact,
                scheduled=False,
                importance_stars=None,
                usd_relevance=c.usd_relevance,
                gold_relevance=c.gold_relevance,
                gold_bias=c.gold_bias,
                usd_bias=c.usd_bias,
                confidence=c.confidence,
                topics=c.topics,
                summary=summary,
                source_url=str(item.get("url", "")),
            )
        )
    return out


def fetch_financecalendar_events(
    start: date,
    end: date,
    *,
    timeout: int = 30,
) -> list[NewsEvent]:
    """Fetch scheduled economic and central-bank events from FinanceCalendar."""
    if end < start:
        return []
    if (end - start).days > 92:
        raise ValueError("FinanceCalendar API supports at most 92 days per request")

    params = urlencode(
        {
            "from": start.isoformat(),
            "to": end.isoformat(),
            "limit": 500,
        }
    )
    url = "https://www.financecalendar.com/wp-json/fc/v1/calendar?" + params
    req = Request(
        url,
        headers={"User-Agent": "trading-system/0.1 historical-research"},
    )
    with urlopen(req, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))

    if isinstance(payload, dict):
        items = payload.get("events") or payload.get("data") or payload.get("calendar") or []
    elif isinstance(payload, list):
        items = payload
    else:
        raise RuntimeError("FinanceCalendar returned an unexpected response shape")

    if not isinstance(items, list):
        raise RuntimeError("FinanceCalendar event payload is not a list")

    events: list[NewsEvent] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        raw_ts = (
            item.get("time_utc")
            or item.get("datetime_utc")
            or item.get("date")
            or item.get("datetime")
        )
        event_at = _parse_dt(str(raw_ts) if raw_ts is not None else None)
        if event_at is None:
            continue

        title = str(
            item.get("title")
            or item.get("name")
            or item.get("event")
            or ""
        ).strip()
        if not title:
            continue

        impact = str(item.get("impact") or "medium").strip().lower()
        if impact not in {"high", "medium", "low"}:
            continue
        stars = {"high": 3, "medium": 2, "low": 1}[impact]

        currency = str(
            item.get("currency")
            or item.get("country")
            or "USD"
        ).upper().strip()
        category = str(item.get("category") or "").lower()

        cls = classify_text(f"{title} {category} {currency}", "")
        if (
            "central" in category
            or "monetary" in category
            or any(
                keyword in title.lower()
                for keyword in ("fomc", "fed ", "ecb", "boe", "boj", "boc", "rba", "snb")
            )
        ):
            event_type = "central_bank"
        else:
            event_type = cls.event_type if cls.event_type != "other" else "economic_calendar"

        events.append(
            NewsEvent(
                event_id=_event_id(
                    "financecalendar",
                    f"{currency}|{title}",
                    event_at,
                ),
                published_at=event_at,
                event_at=event_at,
                source="FinanceCalendar",
                title=title,
                event_type=event_type,
                currency=currency,
                impact=impact,
                scheduled=True,
                importance_stars=({"high": 3, "medium": 2, "low": 1}.get(impact)),
                usd_relevance=float(
                    min(
                        1.0,
                        max(
                            cls.usd_relevance,
                            0.90 if currency in {"USD", "US", "USA"} else 0.20,
                        ),
                    )
                ),
                gold_relevance=float(
                    min(
                        1.0,
                        max(
                            cls.gold_relevance,
                            0.55 if currency in {"USD", "US", "USA", "CNY", "EUR", "JPY"} else 0.10,
                        ),
                    )
                ),
                gold_bias=cls.gold_bias,
                usd_bias=cls.usd_bias,
                confidence=float(max(cls.confidence, 0.80 if stars == 3 else 0.55)),
                topics=tuple(
                    sorted(set(cls.topics) | {"calendar", f"currency_{currency.lower()}"})
                ),
                summary=str(item.get("description") or item.get("summary") or ""),
                source_url=str(
                    item.get("url")
                    or "https://www.financecalendar.com/"
                ),
            )
        )

    return events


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
                currency="USD" if country.lower() in {"united states", "usa", "us"} else None,
                impact=impact,
                scheduled=True,
                importance_stars=stars,
                usd_relevance=c.usd_relevance,
                gold_relevance=c.gold_relevance,
                gold_bias=c.gold_bias,
                usd_bias=c.usd_bias,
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


FOREX_FACTORY_IMPACT = {
    "high": ("high", 3),
    "medium": ("medium", 2),
    "low": ("low", 1),
    "holiday": ("low", None),
}

GDELT_HIGH_ROOTS = {"13", "14", "15", "16", "17", "18", "19", "20"}

# Entity/context hints affect only asset relevance scores for descriptive GDELT
# events; they do not filter events from the fundamental dataset.
GDELT_USD_ACTOR_TERMS = {
    "UNITED STATES", "THE US", "AMERICAN", "WASHINGTON",
    "FEDERAL RESERVE",
}
GDELT_MAJOR_GOLD_ACTOR_TERMS = {
    "UNITED STATES", "THE US", "CHINA", "RUSSIA", "UKRAINE", "IRAN", "ISRAEL",
    "NORTH KOREA", "SOUTH KOREA", "TAIWAN", "JAPAN", "UNITED KINGDOM", "FRANCE",
    "GERMANY", "NATO", "SAUDI", "TURKEY", "SYRIA", "YEMEN",
}
GDELT_GOLD_CRISIS_TERMS = {
    "HORMUZ", "RED SEA", "GAZA", "SANCTION", "CEASEFIRE", "WAR", "MILITARY",
    "MISSILE", "INVASION", "AIRSTRIKE", "AIR STRIKE", "NUCLEAR",
}


def _gdelt_asset_context(
    actor1: object,
    actor2: object,
    title: str,
    classification,
) -> tuple[float, float, str, str, set[str]]:
    """Adjust GDELT classifier output using structured geopolitical actors/context."""
    entity_text = f"{actor1 or ''} {actor2 or ''} {title}".upper()
    usd_relevance = float(classification.usd_relevance)
    gold_relevance = float(classification.gold_relevance)
    gold_bias = classification.gold_bias
    usd_bias = classification.usd_bias

    us_actor = any(term in entity_text for term in GDELT_USD_ACTOR_TERMS)
    major_gold_actor = any(
        term in entity_text for term in GDELT_MAJOR_GOLD_ACTOR_TERMS
    )
    other_major_actor = any(
        term in entity_text
        for term in GDELT_MAJOR_GOLD_ACTOR_TERMS
        if term not in GDELT_USD_ACTOR_TERMS
    )
    crisis_context = any(term in entity_text for term in GDELT_GOLD_CRISIS_TERMS)
    usd_macro_context = any(
        term in entity_text
        for term in {
            "SANCTION", "TARIFF", "DOLLAR", "TREASURY", "FEDERAL RESERVE",
            "INTEREST RATE", "RATE HIKE", "RATE CUT", "YIELD",
        }
    )

    if us_actor and other_major_actor:
        usd_relevance = max(usd_relevance, 0.45)
        if usd_bias == "neutral":
            usd_bias = "bullish"
    elif us_actor:
        usd_relevance = max(usd_relevance, 0.20)
        if usd_bias == "neutral" and crisis_context:
            usd_bias = "bullish"
    if usd_macro_context:
        usd_relevance = max(usd_relevance, 0.60)

    if major_gold_actor and crisis_context:
        gold_relevance = max(gold_relevance, 0.70)
    elif major_gold_actor:
        gold_relevance = max(gold_relevance, 0.25)
    elif crisis_context:
        gold_relevance = max(gold_relevance, 0.30)

    if crisis_context and gold_bias == "neutral":
        gold_bias = "bullish"

    topics = set(classification.topics) | {"geopolitics"}
    if crisis_context:
        topics.add("global_risk")
    if us_actor:
        topics.add("usd_relevant")
    return (
        float(min(1.0, usd_relevance)),
        float(min(1.0, gold_relevance)),
        gold_bias,
        usd_bias,
        topics,
    )


# Currencies and impacts requested from the Forex Factory cache.  The upstream
# package normalizes currencies to upper case and impacts to lower case.
# Major currencies relevant to XAUUSD/USD macro transmission. The calendar layer
# keeps all impact levels for soft context; news_lock/high-impact exit logic still
# acts only on impact="high".
FOREXFACTORY_CURRENCIES = ["USD", "EUR", "GBP", "JPY", "CAD", "AUD", "NZD", "CHF", "CNY"]
FOREXFACTORY_IMPACTS = ["high", "medium", "low"]
# Mirrors forexfactory._cache.DEFAULT_CACHE_DIR / CACHE_DIR_ENV through the
# package's documented public surface (env override honoured).
FOREXFACTORY_DEFAULT_CACHE_DIR = Path.home() / ".cache" / "forexfactory"
FOREXFACTORY_CACHE_DIR_ENV = "FOREXFACTORY_CACHE_DIR"


def forexfactory_cache_dir() -> Path:
    """Return the Forex Factory cache directory (package default or env override)."""
    override = os.environ.get(FOREXFACTORY_CACHE_DIR_ENV, "").strip()
    return Path(override) if override else FOREXFACTORY_DEFAULT_CACHE_DIR


def month_keys(start: date, end: date) -> list[str]:
    """Return every ``YYYY-MM`` month key touched by the inclusive range."""
    if end < start:
        return []
    keys: list[str] = []
    cursor = date(start.year, start.month, 1)
    while cursor <= end:
        keys.append(f"{cursor:%Y-%m}")
        if cursor.month == 12:
            cursor = date(cursor.year + 1, 1, 1)
        else:
            cursor = date(cursor.year, cursor.month + 1, 1)
    return keys


def forexfactory_cached_months() -> set[str]:
    """Return the ``YYYY-MM`` month keys that already have a cached parquet."""
    cache_dir = forexfactory_cache_dir()
    if not cache_dir.is_dir():
        return set()
    return {path.stem for path in cache_dir.glob("????-??.parquet")}


def missing_forexfactory_months(start: date, end: date) -> list[str]:
    """Return requested month keys that have no per-month parquet in the cache."""
    cached = forexfactory_cached_months()
    return [key for key in month_keys(start, end) if key not in cached]


def _next_month_key(key: str) -> str:
    year, month = (int(part) for part in key.split("-"))
    return f"{year + 1:04d}-01" if month == 12 else f"{year:04d}-{month + 1:02d}"


def ensure_forexfactory_calendar_months(
    start: date,
    end: date,
    *,
    force_refresh: bool = False,
) -> dict[str, int]:
    """Populate the local Forex Factory cache for every month missing in range.

    ``forexfactory.get(auto_fetch=True)`` refreshes months that are already
    cached but unsettled, and widens the manifest scope, but it never back-fills
    months that were never cached.  A historical query over a cache holding only
    other months therefore returns an empty frame with no error — one of the two
    root causes of the empty historical fundamental build.  This helper scrapes
    the missing months for real (one upstream request per contiguous run of
    missing months) and returns ``{"missing", "fetched", "failed"}`` counters.
    """
    if end < start:
        return {"missing": 0, "fetched": 0, "failed": 0}

    missing = missing_forexfactory_months(start, end)
    keys = month_keys(start, end) if force_refresh else missing
    if not keys:
        return {"missing": 0, "fetched": 0, "failed": 0}

    import forexfactory

    spans: list[list[str]] = []
    for key in keys:
        if spans and _next_month_key(spans[-1][1]) == key:
            spans[-1][1] = key
        else:
            spans.append([key, key])

    fetched = 0
    failed = 0
    for span_start, span_end in spans:
        result = forexfactory.populate(
            currencies=list(FOREXFACTORY_CURRENCIES),
            impacts=list(FOREXFACTORY_IMPACTS),
            start=span_start,
            end=span_end,
            force_refresh=True,
        )
        fetched += int(result.get("fetched", 0))
        failed += int(result.get("failed", 0))
    return {"missing": len(missing), "fetched": fetched, "failed": failed}


def fetch_forexfactory_calendar_range(
    start: date,
    end: date,
    *,
    auto_populate: bool = True,
) -> list[NewsEvent]:
    """Load historical Forex Factory calendar events through its parquet cache.

    When ``auto_populate`` is true (default) any month in ``[start, end]`` that is
    absent from the cache is scraped first, so callers can request an arbitrary
    historical window without manual cache preparation.  If the cache still lacks
    a requested month afterwards a ``RuntimeError`` is raised instead of silently
    returning an empty list.
    """
    if end < start:
        return []

    if auto_populate:
        ensure_forexfactory_calendar_months(start, end)

    import forexfactory

    path = forexfactory.get(
        currencies=list(FOREXFACTORY_CURRENCIES),
        impacts=list(FOREXFACTORY_IMPACTS),
        start=f"{start:%Y-%m}",
        end=f"{end:%Y-%m}",
        include_no_data=False,
        auto_fetch=True,
    )
    frame = pd.read_parquet(path)
    if frame.empty:
        missing = missing_forexfactory_months(start, end)
        if missing:
            raise RuntimeError(
                "Forex Factory cache has no data for month(s) "
                f"{', '.join(missing)} requested for "
                f"{start.isoformat()}..{end.isoformat()}; populate that range "
                "before building the historical dataset"
            )
        return []

    if "datetime_utc" not in frame.columns:
        if getattr(frame.index, "name", None) == "datetime_utc":
            frame = frame.reset_index()
        else:
            raise RuntimeError("Forex Factory cache returned no datetime_utc column")

    frame["datetime_utc"] = pd.to_datetime(
        frame["datetime_utc"], utc=True, errors="coerce"
    )
    frame = frame.dropna(subset=["datetime_utc"])
    frame = frame[
        (frame["datetime_utc"].dt.date >= start)
        & (frame["datetime_utc"].dt.date <= end)
    ].copy()

    events: list[NewsEvent] = []
    for row in frame.to_dict("records"):
        event_at = pd.Timestamp(row["datetime_utc"]).to_pydatetime()
        currency = str(row.get("currency") or "").upper().strip()
        title = str(row.get("title") or "").strip()
        impact = str(row.get("impact") or "low").lower().strip()
        # Keep major-currency calendar events for soft macro context. The
        # execution gate elsewhere still treats only high-impact scheduled
        # events as blocking/force-close events.
        if currency not in FOREXFACTORY_CURRENCIES or impact not in FOREXFACTORY_IMPACTS or not title:
            continue
        # Scheduled trading layer is reserved for actual macro-economic
        # releases; speeches and other no-data calendar rows are excluded.
        if "hasDataValues" in row and not bool(row.get("hasDataValues")):
            continue

        stars = {"high": 3, "medium": 2, "low": 1}[impact]
        cls = classify_text(f"{title} {currency}", "")
        calendar_usd_bias, calendar_gold_bias = infer_usd_gold_bias_from_calendar_flag(
            row.get("actualBetterWorse")
        )
        actual = _nullable_float(row.get("actual"))
        forecast = _nullable_float(row.get("forecast"))
        previous = _nullable_float(row.get("previous"))

        events.append(
            NewsEvent(
                event_id=_event_id("forexfactory", f"{currency}|{title}", event_at),
                published_at=event_at,
                event_at=event_at,
                source="ForexFactory",
                title=title,
                event_type=cls.event_type if cls.event_type != "other" else "economic_calendar",
                currency=currency,
                impact=impact,
                scheduled=True,
                importance_stars=stars,
                usd_relevance=float(
                    min(1.0, max(cls.usd_relevance, 0.85 if currency == "USD" else 0.15))
                ),
                gold_relevance=float(
                    min(
                        1.0,
                        max(
                            cls.gold_relevance,
                            0.45 if currency in {"USD", "CNY", "EUR", "JPY"} else 0.05,
                        ),
                    )
                ),
                gold_bias=calendar_gold_bias if calendar_gold_bias != "neutral" else cls.gold_bias,
                usd_bias=calendar_usd_bias if calendar_usd_bias != "neutral" else cls.usd_bias,
                confidence=float(max(cls.confidence, 0.75 if stars == 3 else 0.55)),
                actual=actual,
                forecast=forecast,
                previous=previous,
                topics=tuple(
                    sorted(set(cls.topics) | {f"currency_{currency.lower()}"})
                ),
                summary=f"{currency} scheduled calendar event.",
                source_url="https://www.forexfactory.com/calendar",
            )
        )
    return events


def fetch_forexfactory_calendar_week(
    week_start: date,
    *,
    timeout: int = 30,
) -> list[NewsEvent]:
    """Fetch one historical ForexFactory calendar week and normalize to UTC."""
    from bs4 import BeautifulSoup

    url = (
        "https://www.forexfactory.com/calendar?week="
        f"{week_start.strftime('%b').lower()}{week_start.day}.{week_start.year}"
    )
    req = Request(url, headers={"User-Agent": "trading-system/0.1 historical-research"})
    with urlopen(req, timeout=timeout) as response:
        html = response.read()

    soup = BeautifulSoup(html, "html.parser")
    page_text = soup.get_text(" ", strip=True)
    display_tz = ZoneInfo("UTC")
    marker = "Calendar Time Zone:"
    if marker in page_text:
        tail = page_text.split(marker, 1)[1]
        tz_name = tail.split("(", 1)[0].strip().split()[0]
        try:
            display_tz = ZoneInfo(tz_name)
        except Exception:
            pass

    table = soup.find("table", class_="calendar__table")
    if table is None:
        return []

    events: list[NewsEvent] = []
    current_date: date | None = None

    for row in table.select("tr.calendar__row.calendar_row"):
        date_cell = row.select_one("td.calendar__cell.calendar__date")
        time_cell = row.select_one("td.calendar__cell.calendar__time")
        currency_cell = row.select_one("td.calendar__cell.calendar__currency")
        event_cell = row.select_one("td.calendar__cell.calendar__event")
        impact_cell = row.select_one("td.calendar__cell.calendar__impact")

        if date_cell:
            raw_date = date_cell.get_text(" ", strip=True)
            if raw_date:
                parsed = None
                for fmt in ("%a %b %d", "%b %d"):
                    try:
                        parsed = datetime.strptime(raw_date, fmt)
                        break
                    except ValueError:
                        pass
                if parsed is not None:
                    current_date = date(
                        week_start.year if parsed.year == 1900 else parsed.year,
                        parsed.month,
                        parsed.day,
                    )

        if current_date is None or time_cell is None or currency_cell is None or event_cell is None:
            continue

        raw_time = time_cell.get_text(" ", strip=True).replace("\u00a0", " ").strip()
        title = event_cell.get_text(" ", strip=True)
        currency = currency_cell.get_text(" ", strip=True).upper()
        if not title or raw_time.lower() in {"all day", "day x"}:
            continue

        event_time = None
        for fmt in ("%I:%M%p", "%I:%M %p", "%I%p", "%I %p"):
            try:
                event_time = datetime.strptime(raw_time.lower(), fmt).time()
                break
            except ValueError:
                pass
        if event_time is None:
            continue

        local_dt = datetime.combine(current_date, event_time, tzinfo=display_tz)
        event_at = local_dt.astimezone(timezone.utc)

        impact = "low"
        stars = 1
        if impact_cell:
            span = impact_cell.find("span")
            markers = " ".join([
                str(span.get("title", "")) if span else "",
                " ".join(span.get("class", [])) if span else "",
                impact_cell.get_text(" ", strip=True),
            ]).lower()
            if "red" in markers or "high" in markers:
                impact, stars = "high", 3
            elif "orange" in markers or "medium" in markers:
                impact, stars = "medium", 2
            elif "yellow" in markers or "low" in markers:
                impact, stars = "low", 1

        # Keep the scheduled layer USD-only and high-impact only even if an
        # older/broader cache is loaded.
        if impact != "high" or currency != "USD":
            continue

        cls = classify_text(f"{title} {currency}", "")
        usd_rel = max(cls.usd_relevance, 0.85)
        gold_rel = max(
            cls.gold_relevance,
            0.45 if currency in {"USD", "CNY", "EUR", "JPY"} else 0.05,
        )

        events.append(
            NewsEvent(
                event_id=_event_id("forexfactory", f"{currency}|{title}", event_at),
                published_at=event_at,
                event_at=event_at,
                source="ForexFactory",
                title=title,
                event_type=cls.event_type if cls.event_type != "other" else "economic_calendar",
                currency=currency,
                impact=impact,
                scheduled=True,
                importance_stars=stars,
                usd_relevance=float(min(1.0, usd_rel)),
                gold_relevance=float(min(1.0, gold_rel)),
                gold_bias=cls.gold_bias,
                usd_bias=cls.usd_bias,
                confidence=float(max(cls.confidence, 0.75 if stars == 3 else 0.55)),
                topics=tuple(sorted(set(cls.topics) | {f"currency_{currency.lower()}"})),
                summary=f"{currency} scheduled calendar event.",
                source_url=url,
            )
        )

    return events


# ---------------------------------------------------------------------------
# GDELT 2.0 historical ingestion
# ---------------------------------------------------------------------------
#
# Two GDELT 2.0 artifacts are used and they are NOT interchangeable:
#
# * 15-minute intraday export (CAUSAL - used for breaking news)
#   https://data.gdeltproject.org/gdeltv2/YYYYMMDDHHMMSS.export.CSV.zip
#   Published every 15 minutes.  Verified against the live archive for
#   2025-01-06: every row of 20250106000000.export.CSV.zip carries
#   DATEADDED="20250106000000", i.e. DATEADDED IS the intraday
#   addition/availability timestamp of that event.  61 tab-separated fields.
#
# * daily export (NON-CAUSAL - date-level context only)
#   https://data.gdeltproject.org/events/YYYYMMDD.export.CSV.zip
#   Verified for 20250106: all 110,445 rows carry an EIGHT-DIGIT date-only
#   DATEADDED ("20250106"), so the file cannot say *when* during the day an
#   event became available.  A date-only DATEADDED parses to NaT on purpose;
#   the daily artifact is only exposed as explicit date-level context and is
#   never used to derive a publication timestamp.
#
# The daily export has 58 fields (geo blocks without ADM2Code).

GDELT_DAILY_EXPORT_URL = "https://data.gdeltproject.org/events/{day:%Y%m%d}.export.CSV.zip"
GDELT_INTRADAY_EXPORT_URL = (
    "https://data.gdeltproject.org/gdeltv2/{stamp:%Y%m%d%H%M%S}.export.CSV.zip"
)
GDELT_INTRADAY_MASTERFILELIST_URL = (
    "https://data.gdeltproject.org/gdeltv2/masterfilelist.txt"
)
GDELT_INTRADAY_SLOT_MINUTES = 15
GDELT_INTRADAY_SLOTS_PER_DAY = 24 * 60 // GDELT_INTRADAY_SLOT_MINUTES
GDELT_DATEADDED_TIMESTAMP_FORMAT = "%Y%m%d%H%M%S"
GDELT_CACHE_DIR_ENV = "GDELT_CACHE_DIR"
GDELT_DEFAULT_CACHE_DIR = Path("data/raw/gdelt")
GDELT_INTRADAY_CACHE_SUBDIR = "intraday"


def _gdelt_actor_columns(actor: str) -> list[str]:
    return [
        f"{actor}Code",
        f"{actor}Name",
        f"{actor}CountryCode",
        f"{actor}KnownGroupCode",
        f"{actor}EthnicCode",
        f"{actor}Religion1Code",
        f"{actor}Religion2Code",
        f"{actor}Type1Code",
        f"{actor}Type2Code",
        f"{actor}Type3Code",
    ]


def _gdelt_geo_columns(prefix: str, *, include_adm2: bool) -> list[str]:
    columns = [
        f"{prefix}Geo_Type",
        f"{prefix}Geo_FullName",
        f"{prefix}Geo_CountryCode",
        f"{prefix}Geo_ADM1Code",
    ]
    if include_adm2:
        columns.append(f"{prefix}Geo_ADM2Code")
    columns.extend([f"{prefix}Geo_Lat", f"{prefix}Geo_Long", f"{prefix}Geo_FeatureID"])
    return columns


def _gdelt_export_columns(*, include_adm2: bool) -> tuple[str, ...]:
    """Build the GDELT 2.0 event export column order.

    ``include_adm2=True`` yields the 61-field layout of the 15-minute intraday
    export; ``include_adm2=False`` yields the 58-field layout of the daily
    export.  The layouts differ ONLY by the three ADM2Code geo columns, so every
    shared field keeps the same index (EventRootCode=28, NumSources=32,
    NumArticles=33) and DATEADDED/SOURCEURL stay the final two fields.
    """
    return tuple(
        ["GlobalEventID", "SQLDATE", "MonthYear", "Year", "FractionDate"]
        + _gdelt_actor_columns("Actor1")
        + _gdelt_actor_columns("Actor2")
        + [
            "IsRootEvent",
            "EventCode",
            "EventBaseCode",
            "EventRootCode",
            "QuadClass",
            "GoldsteinScale",
            "NumMentions",
            "NumSources",
            "NumArticles",
            "AvgTone",
        ]
        + _gdelt_geo_columns("Actor1", include_adm2=include_adm2)
        + _gdelt_geo_columns("Actor2", include_adm2=include_adm2)
        + _gdelt_geo_columns("Action", include_adm2=include_adm2)
        + ["DATEADDED", "SOURCEURL"]
    )


# 58 fields: daily export https://data.gdeltproject.org/events/YYYYMMDD.export.CSV.zip
GDELT_EXPORT_COLUMNS_58 = _gdelt_export_columns(include_adm2=False)
# 61 fields: 15-minute export https://data.gdeltproject.org/gdeltv2/YYYYMMDDHHMMSS.export.CSV.zip
GDELT_EXPORT_COLUMNS_61 = _gdelt_export_columns(include_adm2=True)
GDELT_EXPORT_SCHEMAS: dict[int, tuple[str, ...]] = {
    len(GDELT_EXPORT_COLUMNS_58): GDELT_EXPORT_COLUMNS_58,
    len(GDELT_EXPORT_COLUMNS_61): GDELT_EXPORT_COLUMNS_61,
}
GDELT_REQUIRED_COLUMNS = (
    "GlobalEventID",
    "EventRootCode",
    "NumSources",
    "NumArticles",
    "DATEADDED",
    "SOURCEURL",
)


def gdelt_cache_dir() -> Path:
    """Return the local GDELT download cache directory (env override honoured)."""
    override = os.environ.get(GDELT_CACHE_DIR_ENV, "").strip()
    return Path(override) if override else GDELT_DEFAULT_CACHE_DIR


def gdelt_intraday_slot_times(day: date) -> list[datetime]:
    """Return the 96 UTC 15-minute slot timestamps of ``day`` (00:00 .. 23:45)."""
    start = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    step = timedelta(minutes=GDELT_INTRADAY_SLOT_MINUTES)
    return [start + index * step for index in range(GDELT_INTRADAY_SLOTS_PER_DAY)]


def _gdelt_clean_text(value: object) -> str:
    text = "" if value is None else str(value).strip()
    return "" if text.lower() in {"", "nan", "none", "<na>", "nat"} else text


def _gdelt_root_code(value: object) -> str:
    text = _gdelt_clean_text(value)
    if not text:
        return ""
    if re.fullmatch(r"\d+(\.0+)?", text):
        return text.split(".")[0].zfill(2)
    return text.zfill(2)


def _gdelt_export_text(payload: bytes) -> tuple[str, str]:
    """Return ``(text, member_name)`` for a GDELT export payload.

    Accepts a ``.export.CSV.zip`` payload directly, or an uncompressed TSV.
    """
    if payload[:4] == b"PK\x03\x04":
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            members = [name for name in archive.namelist() if not name.endswith("/")]
            if not members:
                raise RuntimeError("GDELT export ZIP contains no files")
            with archive.open(members[0]) as handle:
                raw = handle.read()
            return raw.decode("utf-8", errors="replace"), members[0]
    return payload.decode("utf-8", errors="replace"), "<raw-tsv>"


def _validate_gdelt_field_counts(lines: list[str], expected_fields: int) -> None:
    bad: list[tuple[int, int]] = []
    for index, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        observed = line.count("\t") + 1
        if observed != expected_fields:
            bad.append((index, observed))
            if len(bad) >= 5:
                break
    if bad:
        raise RuntimeError(
            f"GDELT export has inconsistent field counts (line, fields)={bad}; "
            f"every row must have exactly {expected_fields} tab-separated fields"
        )


def read_gdelt_export_frame(payload: bytes) -> tuple[pd.DataFrame, dict[str, object]]:
    """Parse a GDELT 2.0 event export into a DataFrame using the observed schema.

    The payload's own field count selects the schema (58 = daily export,
    61 = 15-minute intraday export); every row is checked, and any other width
    raises ``RuntimeError`` instead of silently misaligning columns.  Returns
    ``(frame, diagnostics)``.
    """
    text, member = _gdelt_export_text(payload)
    lines = text.splitlines()
    if not [line for line in lines if line.strip()]:
        raise RuntimeError(f"GDELT export {member} contains no data rows")

    first_line = next(line for line in lines if line.strip())
    field_count = first_line.count("\t") + 1
    if field_count not in GDELT_EXPORT_SCHEMAS:
        raise RuntimeError(
            f"Unsupported GDELT export schema in {member}: the first data row has "
            f"{field_count} tab-separated fields; supported widths are "
            f"{sorted(GDELT_EXPORT_SCHEMAS)} (58 = daily export without ADM2Code, "
            "61 = 15-minute intraday export with ADM2Code)"
        )
    _validate_gdelt_field_counts(lines, field_count)

    frame = pd.read_csv(
        io.StringIO(text),
        sep="\t",
        header=None,
        names=list(GDELT_EXPORT_SCHEMAS[field_count]),
        dtype="string",
        quoting=csv.QUOTE_NONE,
        low_memory=False,
    )
    missing = [name for name in GDELT_REQUIRED_COLUMNS if name not in frame.columns]
    if missing:
        raise RuntimeError(f"GDELT export {member} is missing required columns {missing}")

    diagnostics: dict[str, object] = {
        "member": member,
        "field_count": field_count,
        "raw_rows": len(frame),
    }
    return frame, diagnostics


def parse_gdelt_dateadded(value: object) -> datetime | None:
    """Parse a GDELT DATEADDED token into an aware UTC datetime, or ``None``.

    Only a full ``YYYYMMDDHHMMSS`` timestamp (the 15-minute intraday export) is
    accepted.  The date-only ``YYYYMMDD`` value carried by the daily export is
    deliberately NOT expanded to 00:00:00 - that would fabricate a publication
    time and could create incorrect news locks or forced exits in the backtest.
    """
    digits = re.sub(r"\D", "", _gdelt_clean_text(value))
    if len(digits) != 14:
        return None
    stamp = pd.to_datetime(
        digits, format=GDELT_DATEADDED_TIMESTAMP_FORMAT, utc=True, errors="coerce"
    )
    if pd.isna(stamp):
        return None
    return stamp.to_pydatetime()


def _normalize_gdelt_dateadded(series: pd.Series) -> pd.Series:
    """Vectorised :func:`parse_gdelt_dateadded`; date-only values become NaT."""
    digits = pd.to_numeric(series, errors="coerce").round().astype("Int64").astype("string")
    digits = digits.fillna("").str.replace(r"\D", "", regex=True)
    return pd.to_datetime(
        digits.where(digits.str.len() == 14),
        format=GDELT_DATEADDED_TIMESTAMP_FORMAT,
        utc=True,
        errors="coerce",
    )


def _gdelt_event_label(root_code: str) -> str:
    return {
        "13": "threaten",
        "14": "protest",
        "15": "exhibit force posture",
        "16": "reduce relations",
        "17": "coerce",
        "18": "assault",
        "19": "fight",
        "20": "use unconventional mass violence",
    }.get(root_code, f"event root {root_code}")


def _gdelt_download(url: str, cache_path: Path | None, *, timeout: int) -> bytes:
    """Return a GDELT export payload, reusing the local cache when present."""
    if cache_path is not None and cache_path.is_file() and cache_path.stat().st_size > 0:
        return cache_path.read_bytes()
    request = Request(url, headers={"User-Agent": "trading-system/0.1 historical-research"})
    with urlopen(request, timeout=timeout) as response:
        payload = response.read()
    if not payload:
        raise RuntimeError(f"GDELT download returned no bytes: {url}")
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(payload)
    return payload


def fetch_gdelt_intraday_masterfilelist(*, timeout: int = 60) -> set[str]:
    """Return the exact 15-minute export filenames published by GDELT.

    The master list is used only to distinguish an upstream-unpublished archive
    (not present in the list) from a transient/download/parse failure. A missing
    filename is explicit source metadata and is never replaced with a neighboring
    slot or another dataset.
    """
    request = Request(
        GDELT_INTRADAY_MASTERFILELIST_URL,
        headers={"User-Agent": "trading-system/0.1 historical-research"},
    )
    with urlopen(request, timeout=timeout) as response:
        text = response.read().decode("utf-8", errors="replace")

    filenames = {
        match.group(1)
        for line in text.splitlines()
        for match in [re.search(r"(\d{14}\.export\.CSV\.zip)", line)]
        if match
    }
    if not filenames:
        raise RuntimeError(
            "GDELT masterfilelist.txt returned no recognizable 15-minute export filenames"
        )
    return filenames



def _fetch_gdelt_intraday_frame_day(
    day: date,
    *,
    timeout: int = 60,
    max_workers: int = 6,
    cache_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Load and combine the day's 96 causal GDELT 15-minute exports."""
    slots = gdelt_intraday_slot_times(day)
    resolved_cache = gdelt_cache_dir() if cache_dir is None else cache_dir

    def load(slot: datetime) -> tuple[pd.DataFrame | None, str]:
        if resolved_cache is None:
            cache_path = None
        else:
            cache_path = (
                resolved_cache
                / GDELT_INTRADAY_CACHE_SUBDIR
                / f"{slot:%Y%m%d%H%M%S}.export.CSV.zip"
            )

        url = GDELT_INTRADAY_EXPORT_URL.format(stamp=slot)
        last_error: Exception | None = None

        # GDELT occasionally has transient failures on an individual archive
        # request. Retry the same 15-minute slot before declaring the day
        # incomplete; this never substitutes another timestamp or another source.
        for attempt in range(1, 4):
            try:
                payload = _gdelt_download(url, cache_path, timeout=timeout)
                frame, _ = read_gdelt_export_frame(payload)
                return frame, ""
            except Exception as exc:  # noqa: BLE001 - retry the exact same slot
                last_error = exc
                if attempt < 3:
                    time.sleep(min(2.0, 0.25 * (2 ** (attempt - 1))))

        assert last_error is not None
        return (
            None,
            f"{slot:%Y%m%d%H%M%S}:{type(last_error).__name__}:"
            f"{last_error}",
        )

    frames: list[pd.DataFrame] = []
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        for frame, failure in pool.map(load, slots):
            if frame is None:
                failures.append(failure)
            else:
                frames.append(frame)

    diagnostics: dict[str, object] = {
        "slots_requested": len(slots),
        "slots_loaded": len(frames),
        "slots_failed": len(failures),
        "failed_slots": tuple(failures[:5]),
        "slot_retries_max": 3,
    }
    if not frames:
        raise RuntimeError(
            f"GDELT intraday ingestion failed for {day.isoformat()}: 0 of "
            f"{len(slots)} 15-minute export slots could be downloaded "
            f"(first failures: {failures[:3]})"
        )

    combined = (
        pd.concat(frames, ignore_index=True)
        if len(frames) > 1
        else frames[0].reset_index(drop=True)
    )
    diagnostics["raw_rows"] = len(combined)
    return combined, diagnostics


def fetch_gdelt_breaking_events_day(
    day: date,
    *,
    min_sources: int = 2,
    min_articles: int = 2,
    timeout: int = 60,
    max_workers: int = 6,
    cache_dir: Path | None = None,
    diagnostics: dict[str, object] | None = None,
) -> list[NewsEvent]:
    """Return the day's causal unscheduled high-severity geopolitical events.

    Uses the GDELT 2.0 15-minute intraday exports for day (96 files, one per
    15-minute slot) so every event keeps its real DATEADDED intraday availability
    timestamp; the date-only daily export is never used to invent a publication
    time. Downloaded payloads are cached on disk.
    """
    diag: dict[str, object] = diagnostics if diagnostics is not None else {}
    combined, intraday_diag = _fetch_gdelt_intraday_frame_day(
        day,
        timeout=timeout,
        max_workers=max_workers,
        cache_dir=cache_dir,
    )
    diag.update(intraday_diag)
    candidates = gdelt_candidate_rows(
        combined, min_sources=min_sources, min_articles=min_articles, diagnostics=diag
    )
    return gdelt_breaking_events_from_candidates(candidates, diagnostics=diag)

def gdelt_candidate_rows(
    frame: pd.DataFrame,
    *,
    min_sources: int = 2,
    min_articles: int = 2,
    diagnostics: dict[str, object] | None = None,
) -> pd.DataFrame:
    """Return high-severity geopolitical candidate rows with normalized columns.

    Keeps EventRootCode 13-20 rows with at least ``min_sources`` sources and
    ``min_articles`` articles, and records the whole funnel in ``diagnostics`` so
    a zero result can never be mistaken for an empty source.
    """
    diag = diagnostics if diagnostics is not None else {}
    for column in GDELT_REQUIRED_COLUMNS:
        if column not in frame.columns:
            raise RuntimeError(f"GDELT frame is missing required column {column!r}")

    diag["raw_rows"] = len(frame)
    roots = frame["EventRootCode"].map(_gdelt_root_code).astype("string").fillna("")
    sources = pd.to_numeric(frame["NumSources"], errors="coerce").fillna(0)
    articles = pd.to_numeric(frame["NumArticles"], errors="coerce").fillna(0)
    root_mask = roots.isin(GDELT_HIGH_ROOTS)
    source_mask = root_mask & (sources >= min_sources)
    article_mask = source_mask & (articles >= min_articles)
    diag["root_rows"] = int(root_mask.sum())
    diag["source_rows"] = int(source_mask.sum())
    diag["article_rows"] = int(article_mask.sum())

    candidates = pd.DataFrame(
        {
            "GlobalEventID": frame["GlobalEventID"].astype("string"),
            "EventRootCode": roots,
            "NumSources": sources.astype(int),
            "NumArticles": articles.astype(int),
            "DATEADDED": frame["DATEADDED"].astype("string"),
            "SOURCEURL": frame["SOURCEURL"].map(_gdelt_clean_text),
            "Actor1Name": frame["Actor1Name"].map(_gdelt_clean_text),
            "Actor1Code": frame["Actor1Code"].map(_gdelt_clean_text),
            "Actor2Name": frame["Actor2Name"].map(_gdelt_clean_text),
            "Actor2Code": frame["Actor2Code"].map(_gdelt_clean_text),
        }
    ).loc[article_mask]
    candidates = candidates.reset_index(drop=True)
    diag["candidate_rows"] = len(candidates)
    return candidates


def gdelt_breaking_events_from_candidates(
    candidates: pd.DataFrame,
    *,
    diagnostics: dict[str, object] | None = None,
) -> list[NewsEvent]:
    """Convert candidate rows into causal breaking NewsEvents.

    ``published_at`` comes from DATEADDED only.  Rows whose DATEADDED is not a
    full intraday timestamp (the date-only daily export) are rejected with a
    clear error instead of being turned into a fabricated midnight timestamp.
    When an event appears in several 15-minute files the earliest DATEADDED wins
    (first availability) while NumSources/NumArticles keep the maximum observed
    during the day.
    """
    diag = diagnostics if diagnostics is not None else {}
    diag["candidate_rows"] = len(candidates)
    if candidates.empty:
        diag["dateadded_valid"] = 0
        diag["breaking_events"] = 0
        return []

    work = candidates.copy()
    work["published_at"] = _normalize_gdelt_dateadded(work["DATEADDED"])
    valid = work.dropna(subset=["published_at"])
    diag["dateadded_valid"] = len(valid)
    diag["dateadded_missing"] = len(work) - len(valid)
    if valid.empty:
        raise RuntimeError(
            "GDELT candidate rows carry no intraday DATEADDED timestamp "
            f"({len(work)} candidates, sample={work['DATEADDED'].head(3).tolist()}); "
            "the daily export only stores a date-only DATEADDED, so breaking news "
            "must come from the 15-minute intraday export instead of a fabricated "
            "midnight timestamp"
        )

    ordered = valid.sort_values(["published_at", "GlobalEventID"], kind="stable")
    first_seen = ordered.drop_duplicates("GlobalEventID", keep="first")
    totals = ordered.groupby("GlobalEventID", as_index=False).agg(
        max_sources=("NumSources", "max"),
        max_articles=("NumArticles", "max"),
    )
    merged = first_seen.merge(totals, on="GlobalEventID", how="left")
    diag["distinct_events"] = len(merged)

    events: list[NewsEvent] = []
    for row in merged.itertuples(index=False):
        root = str(row.EventRootCode)
        actor1 = row.Actor1Name or row.Actor1Code
        actor2 = row.Actor2Name or row.Actor2Code
        title = f"{actor1} {_gdelt_event_label(root)} {actor2}".strip()
        sources = int(row.max_sources)
        articles = int(row.max_articles)
        published = row.published_at.to_pydatetime()
        summary = (
            "GDELT 15-minute breaking geopolitical event; "
            f"root={root}; sources={sources}; articles={articles}; "
            f"dateadded={_gdelt_clean_text(row.DATEADDED)}."
        )
        classification = classify_text(title, "")
        (
            usd_relevance,
            gold_relevance,
            gold_bias,
            usd_bias,
            topics,
        ) = _gdelt_asset_context(actor1, actor2, title, classification)

        events.append(
            NewsEvent(
                event_id=_event_id("gdelt", f"{row.GlobalEventID}|{title}", published),
                published_at=published,
                event_at=None,
                source="GDELT",
                title=title,
                event_type="geopolitical",
                currency=None,
                impact=classification.impact,
                scheduled=False,
                importance_stars=None,
                usd_relevance=float(min(1.0, usd_relevance)),
                gold_relevance=float(min(1.0, gold_relevance)),
                gold_bias=gold_bias,
                usd_bias=usd_bias,
                confidence=min(
                    0.98,
                    max(
                        classification.confidence,
                        0.45
                        + 0.05 * min(6, sources)
                        + 0.02 * min(8, articles),
                    ),
                ),
                topics=tuple(sorted(topics)),
                summary=summary,
                source_url=row.SOURCEURL,
            )
        )
    diag["breaking_events"] = len(events)
    return events


@dataclass(frozen=True)
class GdeltDailyContext:
    """Date-level GDELT geopolitical context with a one-day causal availability lag."""

    day: date
    raw_rows: int
    candidate_rows: int
    top_roots: tuple[tuple[str, int], ...]
    max_num_sources: int
    max_num_articles: int
    dateadded_width: int
    dateadded_intraday: bool
    gold_relevance: float = 0.0
    usd_relevance: float = 0.0
    gold_bias: str = "neutral"
    usd_bias: str = "neutral"
    confidence: float = 0.0
    causal: bool = False
    source_kind: str = "daily_export"

    @property
    def available_at(self) -> datetime:
        """Earliest safe UTC timestamp at which the daily context may be used."""
        return datetime(
            self.day.year,
            self.day.month,
            self.day.day,
            tzinfo=timezone.utc,
        ) + timedelta(days=1)

    @property
    def candidate_ratio(self) -> float:
        """Share of daily GDELT rows that survive the geopolitical candidate filter."""
        if self.raw_rows <= 0:
            return 0.0
        return float(self.candidate_rows / self.raw_rows)

    def to_dict(self) -> dict[str, object]:
        return {
            "day": self.day.isoformat(),
            "available_at": self.available_at.isoformat(),
            "raw_rows": self.raw_rows,
            "candidate_rows": self.candidate_rows,
            "candidate_ratio": self.candidate_ratio,
            "gold_relevance": self.gold_relevance,
            "usd_relevance": self.usd_relevance,
            "gold_bias": self.gold_bias,
            "usd_bias": self.usd_bias,
            "confidence": self.confidence,
            "top_roots": ";".join(f"{root}={count}" for root, count in self.top_roots),
            "max_num_sources": self.max_num_sources,
            "max_num_articles": self.max_num_articles,
            "dateadded_width": self.dateadded_width,
            "dateadded_intraday": self.dateadded_intraday,
            "causal": self.causal,
            "source_kind": self.source_kind,
            "availability_lag_hours": 24,
            "note": (
                "GDELT daily export DATEADDED is date-only. The context becomes "
                "causally usable only from the next UTC day; it is never a news-lock "
                "or forced-exit trigger."
            ),
        }



def _gdelt_daily_context_from_frame(
    day: date,
    frame: pd.DataFrame,
    *,
    source_kind: str,
) -> GdeltDailyContext:
    """Build date-level descriptive context from one GDELT daily-equivalent frame."""
    candidates = gdelt_candidate_rows(frame)
    if source_kind == "intraday_fallback" and not candidates.empty:
        # Intraday archives repeat the same GlobalEventID across later 15-minute
        # snapshots. Deduplicate before aggregation so repeated sightings do not
        # overweight the daily descriptive context.
        ordered = candidates.sort_values(
            ["DATEADDED", "GlobalEventID"], kind="stable"
        )
        first_seen = ordered.drop_duplicates("GlobalEventID", keep="first").copy()
        totals = ordered.groupby("GlobalEventID", as_index=False).agg(
            max_sources=("NumSources", "max"),
            max_articles=("NumArticles", "max"),
        )
        candidates = first_seen.drop(
            columns=["NumSources", "NumArticles"]
        ).merge(
            totals,
            on="GlobalEventID",
            how="left",
        )
        candidates["NumSources"] = candidates["max_sources"].astype(int)
        candidates["NumArticles"] = candidates["max_articles"].astype(int)
        candidates = candidates.drop(columns=["max_sources", "max_articles"])
        candidates = candidates.reset_index(drop=True)
    roots = frame["EventRootCode"].map(_gdelt_root_code)
    top_roots = tuple(
        (str(root), int(count)) for root, count in roots.value_counts().head(5).items()
    )
    sources = pd.to_numeric(frame["NumSources"], errors="coerce").fillna(0)
    articles = pd.to_numeric(frame["NumArticles"], errors="coerce").fillna(0)
    dateadded_raw = _gdelt_clean_text(frame["DATEADDED"].iloc[0]) if len(frame) else ""

    gold_den = 0.0
    usd_den = 0.0
    gold_signed = 0.0
    usd_signed = 0.0
    evidence = 0.0
    for row in candidates.itertuples(index=False):
        actor1 = row.Actor1Name or row.Actor1Code
        actor2 = row.Actor2Name or row.Actor2Code
        title = f"{actor1} {_gdelt_event_label(str(row.EventRootCode))} {actor2}".strip()
        cls = classify_text(title, "")
        usd_rel, gold_rel, gold_bias, usd_bias, _ = _gdelt_asset_context(
            actor1, actor2, title, cls
        )
        impact_weight = {"high": 3.0, "medium": 1.5, "low": 0.5}.get(cls.impact, 0.5)
        quality = cls.confidence * (
            1.0
            + 0.08 * min(10, int(row.NumSources))
            + 0.03 * min(20, int(row.NumArticles))
        )
        weight = impact_weight * quality
        gold_base = weight * gold_rel
        usd_base = weight * usd_rel
        gold_den += gold_base
        usd_den += usd_base
        if gold_bias == "bullish":
            gold_signed += gold_base
        elif gold_bias == "bearish":
            gold_signed -= gold_base
        if usd_bias == "bullish":
            usd_signed += usd_base
        elif usd_bias == "bearish":
            usd_signed -= usd_base
        evidence += weight

    gold_score = gold_signed / max(gold_den, 1e-9)
    usd_score = usd_signed / max(usd_den, 1e-9)
    directional = (abs(gold_score) + abs(usd_score)) / 2.0
    relevance_strength = min(1.0, (gold_den + usd_den) / 12.0)
    evidence_strength = min(1.0, evidence / 12.0)
    confidence = min(
        1.0,
        0.20
        + 0.40 * relevance_strength
        + 0.20 * directional
        + 0.20 * evidence_strength,
    )
    dateadded_intraday = len(dateadded_raw) == 14
    return GdeltDailyContext(
        day=day,
        raw_rows=len(frame),
        candidate_rows=len(candidates),
        top_roots=top_roots,
        max_num_sources=int(sources.max()) if len(sources) else 0,
        max_num_articles=int(articles.max()) if len(articles) else 0,
        dateadded_width=len(dateadded_raw),
        dateadded_intraday=dateadded_intraday,
        gold_relevance=float(min(1.0, gold_den / max(evidence, 1e-9))),
        usd_relevance=float(min(1.0, usd_den / max(evidence, 1e-9))),
        gold_bias=(
            "bullish" if gold_score > 0.15 else
            "bearish" if gold_score < -0.15 else
            "neutral"
        ),
        usd_bias=(
            "bullish" if usd_score > 0.15 else
            "bearish" if usd_score < -0.15 else
            "neutral"
        ),
        confidence=float(confidence),
        causal=False,
        source_kind=source_kind,
    )


def fetch_gdelt_daily_context(
    day: date,
    *,
    timeout: int = 60,
    cache_dir: Path | None = None,
    max_workers: int = 6,
) -> GdeltDailyContext:
    """Fetch daily GDELT context; use intraday archives when the daily archive is missing.

    A 404 from the native daily export triggers aggregation of the same day's
    96 causal intraday exports. The output remains descriptive only: causal=False
    and available_at remains the next UTC midnight, so it never drives news locks
    or forced exits.
    """
    resolved_cache = gdelt_cache_dir() if cache_dir is None else cache_dir
    cache_path = (
        None
        if resolved_cache is None
        else resolved_cache / f"{day:%Y%m%d}.export.CSV.zip"
    )

    try:
        payload = _gdelt_download(
            GDELT_DAILY_EXPORT_URL.format(day=day), cache_path, timeout=timeout
        )
        frame, _ = read_gdelt_export_frame(payload)
        return _gdelt_daily_context_from_frame(
            day, frame, source_kind="daily_export"
        )
    except HTTPError as exc:
        if exc.code != 404:
            raise
        frame, _ = _fetch_gdelt_intraday_frame_day(
            day,
            timeout=timeout,
            max_workers=max_workers,
            cache_dir=resolved_cache,
        )
        return _gdelt_daily_context_from_frame(
            day, frame, source_kind="intraday_fallback"
        )
