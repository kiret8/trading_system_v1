from __future__ import annotations

import hashlib
import io
import json
import os
import zipfile
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo
from urllib.parse import urlencode
from urllib.request import Request, urlopen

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
                impact=impact,
                scheduled=True,
                importance_stars=stars,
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


FOREX_FACTORY_IMPACT = {
    "high": ("high", 3),
    "medium": ("medium", 2),
    "low": ("low", 1),
    "holiday": ("low", None),
}

GDELT_HIGH_ROOTS = {"13", "14", "15", "16", "17", "18", "19", "20"}


def fetch_forexfactory_calendar_range(start: date, end: date) -> list[NewsEvent]:
    """Load historical Forex Factory calendar data through its parquet cache."""
    if end < start:
        return []

    import forexfactory

    path = forexfactory.get(
        currencies=["USD", "EUR", "GBP", "JPY", "CHF", "CAD", "AUD", "NZD", "CNY"],
        impacts=["high", "medium", "low"],
        start=f"{start:%Y-%m}",
        end=f"{end:%Y-%m}",
        include_no_data=True,
        auto_fetch=True,
    )
    frame = pd.read_parquet(path)
    if frame.empty:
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
        if impact not in {"high", "medium", "low"} or not title:
            continue

        stars = {"high": 3, "medium": 2, "low": 1}[impact]
        cls = classify_text(f"{title} {currency}", "")

        events.append(
            NewsEvent(
                event_id=_event_id("forexfactory", f"{currency}|{title}", event_at),
                published_at=event_at,
                event_at=event_at,
                source="ForexFactory",
                title=title,
                event_type=cls.event_type if cls.event_type != "other" else "economic_calendar",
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
                gold_bias=cls.gold_bias,
                confidence=float(max(cls.confidence, 0.75 if stars == 3 else 0.55)),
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

        cls = classify_text(f"{title} {currency}", "")
        usd_rel = max(cls.usd_relevance, 0.85 if currency == "USD" else 0.20)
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
                impact=impact,
                scheduled=True,
                importance_stars=stars,
                usd_relevance=float(min(1.0, usd_rel)),
                gold_relevance=float(min(1.0, gold_rel)),
                gold_bias=cls.gold_bias,
                confidence=float(max(cls.confidence, 0.75 if stars == 3 else 0.55)),
                topics=tuple(sorted(set(cls.topics) | {f"currency_{currency.lower()}"})),
                summary=f"{currency} scheduled calendar event.",
                source_url=url,
            )
        )

    return events


def _normalize_gdelt_dateadded(series: pd.Series) -> pd.Series:
    """Normalize GDELT DATEADDED whether pandas inferred it as int, float, or string."""
    numeric = pd.to_numeric(series, errors="coerce")
    integer_text = numeric.round().astype("Int64").astype("string")
    return pd.to_datetime(
        integer_text,
        format="%Y%m%d%H%M%S",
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


def fetch_gdelt_breaking_events_day(
    day: date,
    *,
    timeout: int = 60,
    min_sources: int = 2,
    min_articles: int = 2,
) -> list[NewsEvent]:
    """Extract high-severity unscheduled geopolitical events from GDELT."""
    url = f"https://data.gdeltproject.org/events/{day:%Y%m%d}.export.CSV.zip"
    req = Request(url, headers={"User-Agent": "trading-system/0.1 historical-research"})
    with urlopen(req, timeout=timeout) as response:
        payload = response.read()

    GDELT_58_COLUMNS = [
        "GlobalEventID", "SQLDATE", "MonthYear", "Year", "FractionDate",
        "Actor1Code", "Actor1Name", "Actor1CountryCode", "Actor1KnownGroupCode",
        "Actor1EthnicCode", "Actor1Religion1Code", "Actor1Religion2Code",
        "Actor1Type1Code", "Actor1Type2Code", "Actor1Type3Code",
        "Actor2Code", "Actor2Name", "Actor2CountryCode", "Actor2KnownGroupCode",
        "Actor2EthnicCode", "Actor2Religion1Code", "Actor2Religion2Code",
        "Actor2Type1Code", "Actor2Type2Code", "Actor2Type3Code",
        "IsRootEvent", "EventCode", "EventBaseCode", "EventRootCode",
        "QuadClass", "GoldsteinScale", "NumMentions", "NumSources", "NumArticles",
        "AvgTone", "Actor1Geo_Type", "Actor1Geo_FullName",
        "Actor1Geo_CountryCode", "Actor1Geo_ADM1Code",
        "Actor1Geo_Lat", "Actor1Geo_Long", "Actor1Geo_FeatureID",
        "Actor2Geo_Type", "Actor2Geo_FullName", "Actor2Geo_CountryCode",
        "Actor2Geo_ADM1Code", "Actor2Geo_Lat", "Actor2Geo_Long", "Actor2Geo_FeatureID",
        "ActionGeo_Type", "ActionGeo_FullName", "ActionGeo_CountryCode",
        "ActionGeo_ADM1Code", "ActionGeo_Lat", "ActionGeo_Long", "ActionGeo_FeatureID",
        "DATEADDED", "SOURCEURL",
    ]
    GDELT_61_COLUMNS = [
        "GlobalEventID", "SQLDATE", "MonthYear", "Year", "FractionDate",
        "Actor1Code", "Actor1Name", "Actor1CountryCode", "Actor1KnownGroupCode",
        "Actor1EthnicCode", "Actor1Religion1Code", "Actor1Religion2Code",
        "Actor1Type1Code", "Actor1Type2Code", "Actor1Type3Code",
        "Actor2Code", "Actor2Name", "Actor2CountryCode", "Actor2KnownGroupCode",
        "Actor2EthnicCode", "Actor2Religion1Code", "Actor2Religion2Code",
        "Actor2Type1Code", "Actor2Type2Code", "Actor2Type3Code",
        "IsRootEvent", "EventCode", "EventBaseCode", "EventRootCode",
        "QuadClass", "GoldsteinScale", "NumMentions", "NumSources", "NumArticles",
        "AvgTone", "Actor1Geo_Type", "Actor1Geo_FullName",
        "Actor1Geo_CountryCode", "Actor1Geo_ADM1Code", "Actor1Geo_ADM2Code",
        "Actor1Geo_Lat", "Actor1Geo_Long", "Actor1Geo_FeatureID",
        "Actor2Geo_Type", "Actor2Geo_FullName", "Actor2Geo_CountryCode",
        "Actor2Geo_ADM1Code", "Actor2Geo_ADM2Code",
        "Actor2Geo_Lat", "Actor2Geo_Long", "Actor2Geo_FeatureID",
        "ActionGeo_Type", "ActionGeo_FullName", "ActionGeo_CountryCode",
        "ActionGeo_ADM1Code", "ActionGeo_ADM2Code",
        "ActionGeo_Lat", "ActionGeo_Long", "ActionGeo_FeatureID",
        "DATEADDED", "SOURCEURL",
    ]

    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        names = zf.namelist()
        if not names:
            raise RuntimeError("GDELT daily export ZIP contains no files")
        with zf.open(names[0]) as fh:
            frame = pd.read_csv(
                fh,
                sep="\\t",
                header=None,
                low_memory=False,
            )

    field_count = int(frame.shape[1])
    if field_count == len(GDELT_58_COLUMNS):
        frame.columns = GDELT_58_COLUMNS
    elif field_count == len(GDELT_61_COLUMNS):
        frame.columns = GDELT_61_COLUMNS
    else:
        raise RuntimeError(
            f"Unsupported GDELT event export schema: {field_count} fields; "
            f"expected {len(GDELT_58_COLUMNS)} or {len(GDELT_61_COLUMNS)}"
        )

    root_numeric = pd.to_numeric(frame["EventRootCode"], errors="coerce")
    frame["EventRootCode"] = (
        root_numeric.fillna(-1)
        .astype(int)
        .astype(str)
        .str.zfill(2)
    )
    frame = frame[
        frame["EventRootCode"].isin(GDELT_HIGH_ROOTS)
        & (pd.to_numeric(frame["NumSources"], errors="coerce").fillna(0) >= min_sources)
        & (pd.to_numeric(frame["NumArticles"], errors="coerce").fillna(0) >= min_articles)
    ].copy()
    frame["DATEADDED"] = _normalize_gdelt_dateadded(frame["DATEADDED"])
    frame = frame.dropna(subset=["DATEADDED"]).drop_duplicates("GlobalEventID")

    events: list[NewsEvent] = []
    for row in frame.itertuples(index=False):
        root = str(row.EventRootCode)
        actor1 = str(row.Actor1Name or row.Actor1Code or "").strip()
        actor2 = str(row.Actor2Name or row.Actor2Code or "").strip()
        title = f"{actor1} {_gdelt_event_label(root)} {actor2}".strip()
        sources = int(pd.to_numeric(row.NumSources, errors="coerce") or 0)
        articles = int(pd.to_numeric(row.NumArticles, errors="coerce") or 0)

        events.append(
            NewsEvent(
                event_id=_event_id("gdelt", title, row.DATEADDED.to_pydatetime()),
                published_at=row.DATEADDED.to_pydatetime(),
                event_at=None,
                source="GDELT",
                title=title,
                event_type="geopolitical",
                impact="high",
                scheduled=False,
                importance_stars=None,
                usd_relevance=0.60 if "UNITED STATES" in title.upper() else 0.25,
                gold_relevance=0.90,
                gold_bias="bullish",
                confidence=min(0.98, 0.55 + 0.05 * min(6, sources) + 0.03 * min(8, articles)),
                topics=("geopolitics",),
                summary=f"GDELT geopolitical event; root={root}; sources={sources}; articles={articles}.",
                source_url=str(row.SOURCEURL or ""),
            )
        )
    return events
