#!/usr/bin/env python3
r"""Incremental Marketaux news collector v2 for the isolated trading-system research worktree.

What it does
------------
* Polls Marketaux every 20 minutes by default (one API request per run/cycle).
* Searches one combined, XAUUSD-focused query covering gold, USD/Fed, macro data,
  geopolitical risk and energy/commodity shocks.
* Uses Marketaux pagination safely: if a time window has >3 results, the next
  scheduled cycle resumes the next page for the SAME fixed window before opening
  a newer window. The cursor is advanced only when the complete window is read.
* Uses a 60-minute initial bootstrap and a 10-minute overlap between later windows
  to reduce missed stories caused by indexing delays.
* Keeps a persistent local request budget (90 calls/UTC day by default), leaving
  10 calls below the Marketaux Free plan's published 100 calls/day. With 20-minute
  polling (72 base calls/day), up to 18 additional page requests fit inside this cap.
* De-duplicates by Marketaux UUID (URL/hash fallback), keeps a rolling 30-day
  Parquet archive, writes atomic state/status files and JSONL audit logs.
* Uses the trading system's existing fundamental.classifier.classify_text for
  normalized fields, plus a title-level topic gate to reject unrelated results.

Important limits
----------------
* Marketaux Free returns up to 3 articles per request. Polling every 20 minutes
  gives 72 scheduled first-page calls/day; pagination consumes later cycles, not
  extra calls inside the same cycle. If news volume is high, collection can lag,
  but the fixed window/page cursor is not advanced until all pages are read.
* The local budget only counts calls made by this collector. Other tests/apps
  using the same API token also consume Marketaux's account quota. The v2 collector
  deliberately reuses the existing v1 budget file so its local counter is not reset.
* This is an isolated collector. It does NOT modify news_events.parquet, the
  Forex Factory calendar, live MT5 state, strategies, orders, or execution.
* The classifier produces contextual labels, not trading decisions. A headline
  must never be treated as a buy/sell instruction on its own.

Usage (PowerShell)
------------------
  $env:PYTHONPATH = "$research\src"
  $env:MARKETAUX_API_TOKEN = "..."  # preferably set via SecureString in PowerShell
  python scripts/realtime_news_collector_marketaux.py --once
  python scripts/realtime_news_collector_marketaux.py --loop --interval-minutes 20
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

API_ENDPOINT = "https://api.marketaux.com/v1/news/all"
USER_AGENT = "trading-system-marketaux-news-collector/1.0"
DEFAULT_INTERVAL_MINUTES = 20
DEFAULT_MAX_REQUESTS_PER_DAY = 90
DEFAULT_ARTICLE_LIMIT = 3  # Marketaux Free plan maximum.
DEFAULT_RETENTION_DAYS = 30
DEFAULT_LOG_RETENTION_DAYS = 30
DEFAULT_OVERLAP_SECONDS = 600
DEFAULT_BOOTSTRAP_MINUTES = 60

# One combined query prevents four separate polling streams from consuming
# 4x the daily quota. Queries are phrase-focused because Marketaux searches
# full article text as well as titles; the local title gate removes body-only hits.
COMBINED_SEARCH_QUERY = "|".join(
    [
        '"gold price"', '"gold prices"', '"spot gold"', '"gold futures"',
        '"gold bullion"', '"XAUUSD"', '"gold slips"', '"gold falls"',
        '"gold rises"', '"gold edges lower"', '"gold edges higher"',
        '"daily gold trading report"', '"bullion prices"',
        '"Federal Reserve"', '"Fed rate decision"', '"FOMC"',
        '"US CPI"', '"US PCE"', '"US inflation"', '"nonfarm payrolls"',
        '"US jobs report"', '"Treasury yields"', '"US dollar index"',
        '"DXY"', '"interest rate hike"', '"interest rate cut"',
        '"rate decision"', '"Brent crude"', '"oil prices"', '"OPEC"',
        '"natural gas prices"', '"energy supply shock"',
        '"Iran attack"', '"Iran strike"', '"Iran missiles"', '"Iran sanctions"',
        '"Israel attack"', '"Israel airstrike"', '"Israel escalation"',
        '"Ukraine war"', '"Ukraine ceasefire"', '"Ukraine missiles"',
        '"Russia invasion"', '"Russia attack"', '"Russia sanctions"',
        '"Saudi Arabia missiles"', '"Saudi Arabia intercepts"',
        '"Strait of Hormuz"', '"Red Sea attack"',
        '"Middle East escalation"', '"Middle East conflict"',
    ]
)

EVENT_COLUMNS = [
    "event_id", "published_at", "event_at", "source", "title", "event_type",
    "currency", "impact", "scheduled", "importance_stars", "usd_relevance",
    "gold_relevance", "gold_bias", "usd_bias", "confidence", "topics",
    "summary", "source_url", "actual", "forecast", "previous", "source_domain",
    "feed_url", "ingested_at", "query_label", "headline_topic",
    "marketaux_relevance_score", "marketaux_entities_json", "article_uuid",
]


class CollectorError(RuntimeError):
    pass


class MarketauxHTTPError(CollectorError):
    def __init__(self, status_code: int, message: str, retry_after: str | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


def utc_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").floor("s")


def parse_utc(value: Any) -> pd.Timestamp | None:
    if value is None or value == "":
        return None
    stamp = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(stamp):
        return None
    return pd.Timestamp(stamp).tz_convert("UTC")


def iso_api(stamp: pd.Timestamp) -> str:
    return stamp.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S")


def atomic_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def load_json(path: Path, default: dict[str, Any]) -> dict[str, Any]:
    if not path.exists():
        return dict(default)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise CollectorError(f"Cannot read state file {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise CollectorError(f"State file must contain a JSON object: {path}")
    return value


def article_id(article: dict[str, Any]) -> str:
    uuid = str(article.get("uuid") or "").strip()
    if uuid:
        return uuid
    identity = str(article.get("url") or article.get("title") or "").strip()
    return hashlib.sha256(identity.encode("utf-8", errors="replace")).hexdigest()[:32]


def normalize_title(value: str) -> str:
    return " ".join(str(value or "").replace("’", "'").lower().split())


def headline_topic(title: str) -> str | None:
    """Title-only relevance gate; categories are context labels, not signals."""
    text = normalize_title(title)
    if not text:
        return None

    # Reject clear non-market / corporate equity noise, even when body search matched.
    noise = re.search(
        r"\b(earnings call|dividend|share price|shares plunge|shares rise|stock price|"
        r"quarterly results|q[1-4] 20\d{2}|profit rises|revenue rises|record recurring revenue|"
        r"roe|cricket|football|soccer|basketball|mbappe|real madrid|tournament|olympics|"
        r"spacewalk|astronaut|domestic tourism|nifty reclaims)\b",
        text,
    )
    if noise:
        # An actual gold price headline is still valid, but miner/equity valuation stories are not.
        if not re.search(r"\b(gold price|gold prices|spot gold|bullion price|gold futures|gold edges|gold slips|gold falls|gold rises)\b", text):
            return None
        if re.search(r"\b(earnings call|dividend|share price|shares plunge|shares rise|stock price|anglogold)\b", text):
            return None

    # Local FX quote moves (e.g., rupee vs USD) are not US-dollar macro events by themselves.
    if (
        re.search(r"\b(rupee|yen|euro|pound|won|peso|ringgit|baht|rand|lira|real)\b", text)
        and re.search(r"\b(against|versus|vs\.?)\b", text)
        and re.search(r"\b(us dollar|dollar)\b", text)
        and not re.search(r"\b(federal reserve|fed|fomc|us cpi|us pce|treasury yields|dxy|us dollar index)\b", text)
    ):
        return None

    # Direct gold price / market reporting.
    gold = re.search(r"\b(gold|bullion|xauusd|precious metals?)\b", text)
    gold_detail = re.search(
        r"\b(price|prices|spot|futures|trading report|daily report|market report|"
        r"outlook|forecast|levels?|technical|support|resistance|analysis|update|"
        r"rises?|falls?|retreats?|climbs?|slips?|surges?|jumps?|drops?|steadies|"
        r"record|high|low|demand|buying|selling|safe haven|central bank purchases?|"
        r"edges? lower|edges? higher|interest[- ]rate concerns?|rate concerns?|real yields?)\b|\$\s*[0-9]",
        text,
    )
    if gold and gold_detail:
        return "gold_commodities"

    # Gold-mining input costs are a broader commodity/economic context, not spot-gold news.
    if re.search(r"\b(gold miner|gold mining|gold producer|gold producers)\b", text) and re.search(
        r"\b(diesel|fuel|energy costs?|operating costs?|costs? rise|costs? surge|driving up costs)\b", text
    ):
        return "macro_commodities"

    macro = re.search(
        r"\b(federal reserve|fed|fomc|interest rates?|rate cut|rate hike|rate decision|"
        r"hikes? rates?|raises? rates?|cuts? rates?|inflation|cpi|pce|payrolls?|nonfarm|"
        r"jobs report|unemployment|treasury yields?|bond yields?|us dollar index|dxy|"
        r"gdp|economic data|monetary policy|central bank|fed meeting|fed officials|"
        r"markets expect fed|inflation fight|us dollar)\b",
        text,
    )
    if macro:
        return "us_macro_rates_usd"

    commodities = re.search(
        r"\b(commodity prices?|commodities|energy shock|oil prices?|crude oil|brent crude|wti|"
        r"oil supply|opec|natural gas|gas prices?|gas price shock|lng|cold winter|"
        r"energy supply|production cut|oil inventory|oil output|food crisis|commodity price surge|"
        r"diesel|fuel costs?|fuel prices?|energy volatility|energy surge|energy costs?)\b",
        text,
    )
    if commodities:
        return "macro_commodities"

    geo_action = re.search(
        r"\b(war|missiles?|intercept(?:s|ed|ing)?|invasion|airstrikes?|air strikes?|ceasefire|"
        r"sanctions?|tariffs?|attacks?|strikes?|conflict|military|troops|offensive|truce|"
        r"peace deal|peace talks|escalat(?:e|es|ed|ing|ion)|bombing|clashes|hostage|blockade|"
        r"election crisis|withdrawal|withdraw|withdraws|summit|talks|diplomacy)\b",
        text,
    )
    geo_location = re.search(
        r"\b(iran|israel|ukrain\w*|russ\w*|gaza|syria|lebanon|yemen|nato|taiwan|china|"
        r"middle east|red sea|hormuz|persian gulf|saudi arabia|saudi|united arab emirates|"
        r"uae|emirates|gulf|iraq|oman|qatar|bahrain|kuwait)\b",
        text,
    )
    maritime_incident = re.search(
        r"\b(tankers?|ships?|vessels?|cargo ships?|merchant ships?)\b.{0,80}\b("
        r"hit|struck|attacked|attacks?|mines?|explosions?|exploded|caught fire|"
        r"burn(?:s|ed|ing)?|sunk|sinks|damaged|seized|hijacked|detonated|"
        r"blocked|blockade|disrupted|ban(?:s|ned|ning)?|prohibit(?:s|ed|ing)?|restrict(?:s|ed|ing|ion|ions)?|embargo(?:es|ed)?)\b"
        r"|\b(hit|struck|attacked|attacks?|mines?|explosions?|exploded|caught fire|"
        r"burn(?:s|ed|ing)?|sunk|sinks|damaged|seized|hijacked|detonated|"
        r"blocked|blockade|disrupted|ban(?:s|ned|ning)?|prohibit(?:s|ed|ing)?|restrict(?:s|ed|ing|ion|ions)?|embargo(?:es|ed)?)\b.{0,80}\b(tankers?|ships?|vessels?|cargo ships?|merchant ships?)\b",
        text,
    )
    if (geo_action and geo_location) or (maritime_incident and geo_location):
        return "geopolitics_energy"
    return None


def stable_record(article: dict[str, Any], ingested_at: pd.Timestamp) -> dict[str, Any] | None:
    title = str(article.get("title") or "").strip()
    published = parse_utc(article.get("published_at"))
    if not title or published is None:
        return None

    summary = str(article.get("snippet") or article.get("description") or "").strip()
    topic = headline_topic(title)
    if topic is None:
        return None

    try:
        from trading_system.fundamental.classifier import classify_text
    except ImportError as exc:
        raise CollectorError(
            "Cannot import trading_system.fundamental.classifier. Run from the research worktree "
            r"with PYTHONPATH=<worktree>\src and its .venv-py312 environment."
        ) from exc
    classification = classify_text(title, summary)
    source_domain = str(article.get("source") or "Marketaux").strip()
    entities = article.get("entities")
    try:
        entities_json = json.dumps(entities, ensure_ascii=False) if entities is not None else None
    except (TypeError, ValueError):
        entities_json = None

    impact = str(getattr(classification, "impact", "low") or "low").lower()
    if impact not in {"low", "medium", "high"}:
        impact = "low"

    return {
        "event_id": article_id(article),
        "published_at": published,
        "event_at": pd.NaT,
        "source": f"Marketaux ({source_domain})",
        "title": title,
        "event_type": getattr(classification, "event_type", None),
        "currency": None,
        "impact": impact,
        "scheduled": False,
        "importance_stars": None,
        "usd_relevance": float(getattr(classification, "usd_relevance", 0.0) or 0.0),
        "gold_relevance": float(getattr(classification, "gold_relevance", 0.0) or 0.0),
        "gold_bias": str(getattr(classification, "gold_bias", "neutral") or "neutral"),
        "usd_bias": str(getattr(classification, "usd_bias", "neutral") or "neutral"),
        "confidence": float(getattr(classification, "confidence", 0.0) or 0.0),
        "topics": list(getattr(classification, "topics", []) or []),
        "summary": summary,
        "source_url": str(article.get("url") or "").strip(),
        "actual": None,
        "forecast": None,
        "previous": None,
        "source_domain": source_domain,
        "feed_url": API_ENDPOINT,
        "ingested_at": ingested_at,
        "query_label": "combined_xauusd_macro_usd_geopolitics",
        "headline_topic": topic,
        "marketaux_relevance_score": article.get("relevance_score"),
        "marketaux_entities_json": entities_json,
        "article_uuid": str(article.get("uuid") or "") or None,
    }


def request_json(params: dict[str, str], token: str, timeout: int = 30) -> dict[str, Any]:
    query = dict(params)
    query["api_token"] = token
    url = API_ENDPOINT + "?" + urlencode(query)
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urlopen(request, timeout=timeout) as response:
            status = response.status
            body = response.read(2_000_000).decode("utf-8", errors="replace")
            headers = response.headers
    except HTTPError as exc:
        body = exc.read(2000).decode("utf-8", errors="replace")
        raise MarketauxHTTPError(
            exc.code,
            f"HTTP {exc.code}; response={body[:700]}",
            exc.headers.get("Retry-After") if exc.headers else None,
        ) from None
    except (URLError, TimeoutError) as exc:
        raise CollectorError(f"Network error: {type(exc).__name__}: {exc}") from None

    if status != 200:
        raise MarketauxHTTPError(status, f"HTTP {status}; response={body[:700]}")
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        raise CollectorError(f"Marketaux returned non-JSON content: {body[:300]}") from None
    if not isinstance(payload, dict):
        raise CollectorError(f"Unexpected API payload type: {type(payload).__name__}")
    if payload.get("error"):
        raise CollectorError(f"Marketaux API error: {str(payload.get('error'))[:500]}")
    if not isinstance(payload.get("data"), list):
        raise CollectorError(f"Unexpected response structure: keys={list(payload.keys())}")
    return payload


def load_archive(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=EVENT_COLUMNS)
    try:
        frame = pd.read_parquet(path)
    except Exception as exc:
        raise CollectorError(f"Could not read archive {path}: {exc}") from exc
    for column in EVENT_COLUMNS:
        if column not in frame.columns:
            frame[column] = None
    return frame[EVENT_COLUMNS]


def write_archive(path: Path, existing: pd.DataFrame, new_records: list[dict[str, Any]], retention_days: int) -> tuple[pd.DataFrame, int]:
    incoming = pd.DataFrame(new_records, columns=EVENT_COLUMNS)
    combined = pd.concat([existing, incoming], ignore_index=True)
    if combined.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS), 0

    combined["published_at"] = pd.to_datetime(combined["published_at"], utc=True, errors="coerce")
    cutoff = utc_now() - pd.Timedelta(days=retention_days)
    combined = combined[combined["published_at"].notna() & (combined["published_at"] >= cutoff)]
    before = len(combined)
    combined = combined.drop_duplicates(subset=["event_id"], keep="last")
    removed = before - len(combined)
    combined = combined.sort_values("published_at", ascending=False).reset_index(drop=True)

    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.parquet")
    combined[EVENT_COLUMNS].to_parquet(temp, index=False)
    temp.replace(path)
    return combined[EVENT_COLUMNS], removed


def budget_state(path: Path) -> dict[str, Any]:
    today = utc_now().strftime("%Y-%m-%d")
    state = load_json(path, {"utc_day": today, "requests_used": 0, "last_attempt_utc": None})
    if state.get("utc_day") != today:
        state = {"utc_day": today, "requests_used": 0, "last_attempt_utc": None}
    return state


def reserve_request(path: Path, daily_limit: int) -> tuple[bool, dict[str, Any]]:
    state = budget_state(path)
    used = int(state.get("requests_used", 0))
    if used >= daily_limit:
        return False, state
    # Count the attempt before network I/O; failed requests can still count against the provider quota.
    state["requests_used"] = used + 1
    state["last_attempt_utc"] = utc_now().isoformat()
    atomic_json(state, path)
    return True, state


def start_or_resume_window(state: dict[str, Any], now: pd.Timestamp, bootstrap_minutes: int, overlap_seconds: int) -> dict[str, Any]:
    active = state.get("active_window")
    if isinstance(active, dict) and active.get("start_utc") and active.get("end_utc"):
        active.setdefault("next_page", 1)
        return active

    last_completed = parse_utc(state.get("last_completed_until_utc"))
    if last_completed is None:
        start = now - pd.Timedelta(minutes=bootstrap_minutes)
    else:
        start = last_completed - pd.Timedelta(seconds=overlap_seconds)
    # Avoid invalid or excessively long recovery windows if local state was altered.
    if start >= now:
        start = now - pd.Timedelta(seconds=30)
    active = {
        "start_utc": start.isoformat(),
        "end_utc": now.isoformat(),
        "next_page": 1,
        "pages_seen": 0,
        "articles_seen": 0,
        "opened_utc": now.isoformat(),
    }
    state["active_window"] = active
    return active


def _log_record_timestamp(record: Any) -> pd.Timestamp | None:
    """Return the UTC timestamp from a collector log record, if available."""
    if not isinstance(record, dict):
        return None
    for key in ("cycle_utc", "timestamp_utc"):
        value = record.get(key)
        if value:
            stamp = pd.to_datetime(value, utc=True, errors="coerce")
            if not pd.isna(stamp):
                return pd.Timestamp(stamp)
    return None


def prune_jsonl_log(
    path: Path,
    *,
    retention_days: int = DEFAULT_LOG_RETENTION_DAYS,
    now: pd.Timestamp | None = None,
) -> int:
    """Physically remove timestamped JSONL records older than the retention window.

    Invalid or un-timestamped lines are preserved rather than silently deleted.
    The replacement is atomic so an interrupted cleanup cannot leave a partial log.
    """
    if retention_days < 1:
        raise ValueError("retention_days must be at least 1")

    path = Path(path)
    if not path.is_file():
        return 0

    current = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if current.tzinfo is None:
        current = current.tz_localize("UTC")
    else:
        current = current.tz_convert("UTC")
    cutoff = current - pd.Timedelta(days=int(retention_days))

    kept_lines: list[str] = []
    removed = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                kept_lines.append(line if line.endswith("\n") else line + "\n")
                continue

            timestamp = _log_record_timestamp(record)
            if timestamp is None or timestamp >= cutoff:
                kept_lines.append(line if line.endswith("\n") else line + "\n")
            else:
                removed += 1

    if removed:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_suffix(path.suffix + ".tmp")
        try:
            with temp_path.open("w", encoding="utf-8") as handle:
                handle.writelines(kept_lines)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, path)
        finally:
            if temp_path.exists():
                temp_path.unlink()

    return removed


def log_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    prune_jsonl_log(path)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")


def run_once(root: Path, args: argparse.Namespace) -> tuple[int, bool]:
    token = os.environ.get("MARKETAUX_API_TOKEN", "").strip()
    if not token:
        print("ERROR: MARKETAUX_API_TOKEN is not set; do not paste the token into chat or hardcode it in the script.")
        return 2, True

    fundamental = root / "data" / "processed" / "fundamental"
    output_path = fundamental / "news_realtime_marketaux_final_v2.parquet"
    cursor_path = fundamental / "news_realtime_marketaux_final_v2_cursor.json"
    status_path = fundamental / "news_realtime_marketaux_final_v2_status.json"
    # Shared with v1 to preserve local request accounting across collector revisions.
    budget_path = fundamental / "news_realtime_marketaux_final_api_budget.json"
    log_path = root / "logs" / "news_realtime_marketaux_final_v2.jsonl"

    state = load_json(cursor_path, {"schema_version": 1, "last_completed_until_utc": None, "active_window": None})
    allowed, budget = reserve_request(budget_path, args.max_requests_per_day)
    if not allowed:
        status = {
            "status": "DAILY_BUDGET_PAUSED",
            "timestamp_utc": utc_now().isoformat(),
            "requests_used_today_by_this_collector": budget.get("requests_used", 0),
            "internal_daily_request_limit": args.max_requests_per_day,
            "note": "Collector's internal budget reached. Cursor was not advanced. The account dashboard may show additional requests from other clients/tests.",
        }
        atomic_json(status, status_path)
        print(f"CYCLE_STATUS=DAILY_BUDGET_PAUSED | requests_used={budget.get('requests_used', 0)}/{args.max_requests_per_day}")
        return 0, True

    now = utc_now()
    active = start_or_resume_window(state, now, args.bootstrap_minutes, args.overlap_seconds)
    # Save the fixed time window before the request. If interrupted, the same page/window is resumed.
    state["active_window"] = active
    atomic_json(state, cursor_path)

    start = parse_utc(active["start_utc"])
    end = parse_utc(active["end_utc"])
    page = int(active.get("next_page", 1))
    if start is None or end is None:
        raise CollectorError("Active window contains invalid timestamps.")

    params = {
        "language": "en",
        "search": COMBINED_SEARCH_QUERY,
        "published_after": iso_api(start),
        "published_before": iso_api(end),
        "sort": "published_at",
        "limit": str(args.article_limit),
        "page": str(page),
        "group_similar": "true",
    }

    try:
        payload = request_json(params, token)
    except MarketauxHTTPError as exc:
        status_name = "API_AUTH_ERROR" if exc.status_code in {401, 403} else "API_RATE_LIMITED" if exc.status_code == 429 else "API_HTTP_ERROR"
        status = {
            "status": status_name,
            "timestamp_utc": utc_now().isoformat(),
            "http_status": exc.status_code,
            "error": str(exc),
            "cursor_advanced": False,
            "budget": budget_state(budget_path),
        }
        atomic_json(status, status_path)
        log_jsonl(log_path, status)
        print(f"CYCLE_STATUS={status_name} | HTTP={exc.status_code} | CURSOR_ADVANCED=False | error={exc}")
        # Stop loop on auth/rate-limit errors to avoid burning more quota/repeating a hard failure.
        return (2 if exc.status_code in {401, 403, 429} else 1), exc.status_code in {401, 403, 429}
    except Exception as exc:
        status = {
            "status": "API_REQUEST_FAILED",
            "timestamp_utc": utc_now().isoformat(),
            "error": f"{type(exc).__name__}: {exc}",
            "cursor_advanced": False,
            "budget": budget_state(budget_path),
        }
        atomic_json(status, status_path)
        log_jsonl(log_path, status)
        print(f"CYCLE_STATUS=API_REQUEST_FAILED | CURSOR_ADVANCED=False | error={exc}")
        return 1, False

    meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else {}
    articles = payload.get("data", [])
    returned = int(meta.get("returned", len(articles)) or 0)
    found_raw = meta.get("found")
    try:
        found = int(found_raw) if found_raw is not None else None
    except (TypeError, ValueError):
        found = None

    ingested_at = utc_now()
    records: list[dict[str, Any]] = []
    rejected_titles: list[str] = []
    skipped_unusable = 0
    page_ids: set[str] = set()
    for article in articles:
        if not isinstance(article, dict):
            skipped_unusable += 1
            continue
        aid = article_id(article)
        if aid in page_ids:
            continue
        page_ids.add(aid)
        record = stable_record(article, ingested_at)
        if record is None:
            rejected_titles.append(str(article.get("title") or "<missing title>")[:180])
        else:
            records.append(record)

    # Commit article rows before moving the cursor. If state writing fails, replay is safe due to UUID dedupe.
    existing = load_archive(output_path)
    combined, dedup_removed = write_archive(output_path, existing, records, args.retention_days)

    has_more = False
    if returned >= args.article_limit:
        if found is None:
            has_more = True  # Conservative: fetch next page if provider omits meta.found.
        else:
            has_more = (page * args.article_limit) < found

    pages_estimated = ((found + args.article_limit - 1) // args.article_limit) if found is not None else None
    active["pages_seen"] = int(active.get("pages_seen", 0)) + 1
    active["articles_seen"] = int(active.get("articles_seen", 0)) + returned
    active["last_page_returned"] = returned
    active["last_page_found"] = found
    active["last_page_completed_utc"] = utc_now().isoformat()

    if has_more:
        active["next_page"] = page + 1
        state["active_window"] = active
        state["last_status"] = "PENDING_MORE_PAGES"
        cursor_advanced = False
        cycle_status = "PENDING_MORE_PAGES"
    else:
        state["last_completed_until_utc"] = active["end_utc"]
        state["active_window"] = None
        state["last_status"] = "WINDOW_COMPLETE"
        cursor_advanced = True
        cycle_status = "OK" if records else "NO_RELEVANT_HEADLINES"

    state["last_cycle_utc"] = utc_now().isoformat()
    atomic_json(state, cursor_path)

    budget_now = budget_state(budget_path)
    status = {
        "schema_version": 1,
        "status": cycle_status,
        "cycle_utc": ingested_at.isoformat(),
        "query_label": "combined_xauusd_usd_macro_geopolitics_energy",
        "query_window_start_utc": start.isoformat(),
        "query_window_end_utc": end.isoformat(),
        "page": page,
        "article_limit_per_request": args.article_limit,
        "api_found_for_fixed_window": found,
        "api_returned_this_page": returned,
        "estimated_pages_for_fixed_window": pages_estimated,
        "has_more_pages": has_more,
        "cursor_advanced": cursor_advanced,
        "rows_accepted_this_page": len(records),
        "rows_rejected_by_title_filter": len(rejected_titles),
        "rejected_titles": rejected_titles,
        "rows_skipped_unusable": skipped_unusable,
        "archive_rows_after_cycle": len(combined),
        "archive_retention_days": args.retention_days,
        "requests_used_today_by_this_collector": budget_now.get("requests_used", 0),
        "internal_daily_request_limit": args.max_requests_per_day,
        "provider_daily_limit_free_plan_published": 100,
        "note": "One API request per collector cycle. If more pages exist, the next scheduled cycle resumes the same fixed time window/page; cursor advances only after the window is complete. v2 defaults: 60-minute initial bootstrap, 10-minute overlap, 20-minute interval, 90 local requests/day. Headline labels are context only, never trading signals.",
        "output": str(output_path),
        "cursor": str(cursor_path),
        "budget_file": str(budget_path),
    }
    atomic_json(status, status_path)
    log_jsonl(log_path, status)

    print(
        f"CYCLE_STATUS={cycle_status} | page={page} | returned={returned} | found={found} "
        f"| accepted={len(records)} | title_rejected={len(rejected_titles)} "
        f"| has_more_pages={has_more} | cursor_advanced={cursor_advanced}"
    )
    for title in rejected_titles[:8]:
        print(f"  FILTERED OUT: {title}")
    print(f"ARCHIVE_ROWS={len(combined)}")
    print(f"REQUEST_BUDGET_UTC_DAY={budget_now.get('requests_used', 0)}/{args.max_requests_per_day} (collector-local counter)")
    print(f"OUTPUT={output_path}")
    print(f"STATUS={status_path}")
    print(f"CURSOR={cursor_path}")
    print("\nLatest collected headlines:")
    if combined.empty:
        print("(none in retention window)")
    else:
        show = ["published_at", "headline_topic", "source_domain", "impact", "gold_bias", "usd_bias", "gold_relevance", "usd_relevance", "title", "source_url"]
        print(combined[show].head(15).to_string(index=False, max_colwidth=110))

    return 0, False


def filter_self_test() -> int:
    tests = [
        ("Gold Edges Lower On Interest-rate Concerns", "gold_commodities"),
        ("Gold slips on oil-fuelled inflation fears ahead of Fed meeting", "gold_commodities"),
        ("Daily Gold Trading Report - Thursday, October 29, 2026", "gold_commodities"),
        ("Markets expect Fed to hold interest rates; analysts see another potential hike", "us_macro_rates_usd"),
        ("Federal Reserve makes interest rate decision ahead of midterms", "us_macro_rates_usd"),
        ("Oil prices rise, Brent tops $116", "macro_commodities"),
        ("A cold winter risks another gas price shock in Europe as stocks dwindle", "macro_commodities"),
        ("World's No. 2 Gold Miner Says Diesel Risks Driving Up 2027 Costs", "macro_commodities"),
        ("Geopolitical Tensions Escalate as Saudi Arabia Intercepts Missiles and Oil Majors Exit UAE Summit", "geopolitics_energy"),
        ("Qatari Negotiators Hold Marathon Talks in Tehran to Avert US-Iran Escalation", "geopolitics_energy"),
        ("US-brokered truce in Russian-occupied city begins", "geopolitics_energy"),
        ("Iran says 4 tankers hit mines, catch fire in Hormuz Strait", "geopolitics_energy"),
        ("Two ships damaged near the Strait of Hormuz", "geopolitics_energy"),
        ("Iran tanker exports rise as shipping costs ease", None),
        ("Iran Issues Nov 1st Blanket Ban On South Korean Tanker Giant Moving One-Third Of Persian Gulf Oil Exports", "geopolitics_energy"),
        ("Iran bans tanker traffic in the Strait of Hormuz", "geopolitics_energy"),
        ("Iran bans social media platforms", None),
        ("Rupee rises 33 paise against US dollar", None),
        ("Nifty reclaims 23,000 to end October on a positive note", None),
        ("Who is Anil Menon? NASA astronaut on fourth spacewalk", None),
        ("Radico Khaitan Ltd Q2 2027 Earnings Call Highlights", None),
        ("AngloGold Ashanti: The Dividend Survives $4,000 Gold, The Share Price Doesn't", None),
    ]
    failures = 0
    print("FILTER SELF-TEST (offline; no API calls)")
    for title, expected in tests:
        actual = headline_topic(title)
        ok = actual == expected
        print(f"{'PASS' if ok else 'FAIL'} | expected={expected!r} | actual={actual!r} | {title}")
        failures += int(not ok)
    print(f"SELF_TEST_RESULT={'PASS' if failures == 0 else 'FAIL'} | cases={len(tests)} | failures={failures}")
    return 0 if failures == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="run exactly one API page/cycle (default)")
    mode.add_argument("--loop", action="store_true", help="run continuously at the selected interval")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="research worktree root")
    parser.add_argument("--interval-minutes", type=int, default=DEFAULT_INTERVAL_MINUTES)
    parser.add_argument("--max-requests-per-day", type=int, default=DEFAULT_MAX_REQUESTS_PER_DAY)
    parser.add_argument("--article-limit", type=int, default=DEFAULT_ARTICLE_LIMIT)
    parser.add_argument("--retention-days", type=int, default=DEFAULT_RETENTION_DAYS)
    parser.add_argument("--bootstrap-minutes", type=int, default=DEFAULT_BOOTSTRAP_MINUTES)
    parser.add_argument("--overlap-seconds", type=int, default=DEFAULT_OVERLAP_SECONDS)
    parser.add_argument("--self-test-filter", action="store_true", help="offline title-filter test; no API calls")
    args = parser.parse_args()

    if args.self_test_filter:
        return filter_self_test()
    if not 5 <= args.interval_minutes <= 1440:
        parser.error("--interval-minutes must be between 5 and 1440")
    if not 1 <= args.max_requests_per_day <= 90:
        parser.error("--max-requests-per-day must be between 1 and 90 (keeps at least 10 calls below the published 100/day free limit)")
    if not 1 <= args.article_limit <= 3:
        parser.error("--article-limit must be between 1 and 3 on the Free plan")
    if not 1 <= args.retention_days <= 365:
        parser.error("--retention-days must be between 1 and 365")
    if not 1 <= args.bootstrap_minutes <= 1440:
        parser.error("--bootstrap-minutes must be between 1 and 1440")
    if not 0 <= args.overlap_seconds <= 900:
        parser.error("--overlap-seconds must be between 0 and 900")

    root = args.root.resolve()
    if not args.loop:
        code, _halt = run_once(root, args)
        return code

    print(
        f"Starting Marketaux collector loop: interval={args.interval_minutes} min, "
        f"internal daily cap={args.max_requests_per_day}, articles/request={args.article_limit}, "
        f"bootstrap={args.bootstrap_minutes} min, overlap={args.overlap_seconds} sec."
    )
    print("Press Ctrl+C to stop. This collector does not connect to MT5 or place trades.")
    try:
        while True:
            code, halt = run_once(root, args)
            if halt:
                print("Collector loop paused/stopped due to budget or non-retryable API condition.")
                return code
            if code != 0:
                print(f"Cycle returned code {code}; cursor is preserved and the next cycle will retry.")
            time.sleep(args.interval_minutes * 60)
    except KeyboardInterrupt:
        print("\nCollector stopped by user. Cursor, archive and budget files are preserved.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
