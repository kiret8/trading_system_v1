from __future__ import annotations

import argparse
import os
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from trading_system.fundamental.providers import (
    fetch_alpha_vantage_news,
    fetch_trading_economics_calendar,
)
from trading_system.fundamental.schema import NewsEvent


DEFAULT_COUNTRIES = (
    "United States",
    "Euro Area",
    "United Kingdom",
    "China",
    "Japan",
    "Switzerland",
    "Canada",
    "Australia",
)


def _parse_date(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()


def _month_chunks(start: date, end: date, days: int = 31):
    cursor = start
    while cursor <= end:
        chunk_end = min(cursor + timedelta(days=days - 1), end)
        yield cursor, chunk_end
        cursor = chunk_end + timedelta(days=1)


def _as_frame(events: list[NewsEvent]) -> pd.DataFrame:
    if not events:
        return pd.DataFrame(
            columns=[
                "event_id",
                "published_at",
                "event_at",
                "source",
                "title",
                "event_type",
                "impact",
                "scheduled",
                "importance_stars",
                "usd_relevance",
                "gold_relevance",
                "gold_bias",
                "confidence",
                "topics",
                "summary",
                "source_url",
            ]
        )
    rows = [e.to_dict() for e in events]
    return pd.DataFrame(rows)


def _dedupe(events: list[NewsEvent]) -> list[NewsEvent]:
    seen: set[str] = set()
    out: list[NewsEvent] = []
    for event in sorted(events, key=lambda e: e.published_at):
        if event.event_id in seen:
            continue
        seen.add(event.event_id)
        out.append(event)
    return out


def main() -> None:
    p = argparse.ArgumentParser(
        description=(
            "Build a historical causal fundamental/news parquet for the V33.20 "
            "XAUUSD research backtest. Scheduled calendar data comes from "
            "Trading Economics; unscheduled/breaking news comes from Alpha Vantage."
        )
    )
    p.add_argument("--start", required=True, help="YYYY-MM-DD")
    p.add_argument("--end", required=True, help="YYYY-MM-DD")
    p.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/fundamental/news_events.parquet"),
    )
    p.add_argument(
        "--countries",
        nargs="*",
        default=list(DEFAULT_COUNTRIES),
        help="Trading Economics countries to collect; defaults to gold/USD-relevant major economies.",
    )
    p.add_argument("--alpha-limit", type=int, default=1000)
    p.add_argument("--request-sleep-seconds", type=float, default=1.0)
    p.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow output when one provider key is missing. Not suitable for the final full causal backtest.",
    )
    args = p.parse_args()

    start = _parse_date(args.start)
    end = _parse_date(args.end)
    if end < start:
        raise SystemExit("--end must be on or after --start")

    alpha_key = os.getenv("ALPHAVANTAGE_API_KEY", "").strip()
    te_key = os.getenv("TRADINGECONOMICS_API_KEY", "").strip()
    missing = []
    if not te_key:
        missing.append("TRADINGECONOMICS_API_KEY")
    if not alpha_key:
        missing.append("ALPHAVANTAGE_API_KEY")
    if missing and not args.allow_partial:
        raise SystemExit(
            "Missing required API key(s): "
            + ", ".join(missing)
            + ". Set them as environment variables or use --allow-partial for a diagnostic-only dataset."
        )

    events: list[NewsEvent] = []

    if te_key:
        for country in args.countries:
            for chunk_start, chunk_end in _month_chunks(start, end):
                print(f"TE {country}: {chunk_start} -> {chunk_end}")
                try:
                    chunk = fetch_trading_economics_calendar(
                        api_key=te_key,
                        country=country,
                        start=chunk_start.isoformat(),
                        end=chunk_end.isoformat(),
                    )
                except Exception as exc:
                    print(f"  ERROR: {type(exc).__name__}: {exc}")
                    continue
                events.extend(chunk)
                print(f"  events={len(chunk):,}")
                if args.request_sleep_seconds > 0:
                    time.sleep(args.request_sleep_seconds)

    if alpha_key:
        for chunk_start, chunk_end in _month_chunks(start, end):
            time_from = f"{chunk_start:%Y%m%d}T0000"
            time_to = f"{chunk_end:%Y%m%d}T2359"
            print(f"AV: {time_from} -> {time_to}")
            try:
                chunk = fetch_alpha_vantage_news(
                    api_key=alpha_key,
                    limit=args.alpha_limit,
                    time_from=time_from,
                    time_to=time_to,
                )
            except Exception as exc:
                print(f"  ERROR: {type(exc).__name__}: {exc}")
                continue
            events.extend(chunk)
            print(f"  articles={len(chunk):,}")
            if args.request_sleep_seconds > 0:
                time.sleep(args.request_sleep_seconds)

    events = _dedupe(events)
    frame = _as_frame(events)
    if not frame.empty:
        frame["published_at"] = pd.to_datetime(frame["published_at"], utc=True)
        frame["event_at"] = pd.to_datetime(frame["event_at"], utc=True, errors="coerce")
        frame = frame.sort_values(["published_at", "event_id"]).drop_duplicates("event_id").reset_index(drop=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.output, index=False)

    print("\nHISTORICAL_FUNDAMENTAL_BUILD:")
    print(f"START={start.isoformat()}")
    print(f"END={end.isoformat()}")
    print(f"COUNTRIES={len(args.countries)}")
    print(f"EVENTS={len(frame):,}")
    print(f"SCHEDULED={int(frame['scheduled'].sum()) if not frame.empty else 0:,}")
    print(f"HIGH_IMPACT={int((frame['impact'].astype(str).str.lower() == 'high').sum()) if not frame.empty else 0:,}")
    print(f"OUTPUT={args.output.resolve()}")
    if missing:
        print("PARTIAL_MISSING_KEYS=" + ",".join(missing))


if __name__ == "__main__":
    main()
