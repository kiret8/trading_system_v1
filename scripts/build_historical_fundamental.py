from __future__ import annotations

import argparse
import os
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from trading_system.fundamental.providers import (
    fetch_alpha_vantage_news,
    fetch_financecalendar_events,
    fetch_forexfactory_calendar_range,
    fetch_gdelt_breaking_events_day,
    fetch_trading_economics_calendar,
)
from trading_system.fundamental.schema import NewsEvent


DEFAULT_COUNTRIES = ["United States"]


def _week_starts(start: date, end: date):
    cursor = start - timedelta(days=start.weekday())
    while cursor <= end:
        yield cursor
        cursor += timedelta(days=7)


def _as_frame(events: list[NewsEvent]) -> pd.DataFrame:
    columns = [
        "event_id", "published_at", "event_at", "source", "title", "event_type",
        "impact", "scheduled", "importance_stars", "usd_relevance",
        "gold_relevance", "gold_bias", "confidence", "topics", "summary", "source_url",
    ]
    if not events:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame([event.to_dict() for event in events], columns=columns)


def _dedupe(events: list[NewsEvent]) -> list[NewsEvent]:
    seen: set[str] = set()
    out: list[NewsEvent] = []
    for event in sorted(events, key=lambda e: e.published_at):
        if event.event_id not in seen:
            seen.add(event.event_id)
            out.append(event)
    return out


def main() -> None:
    p = argparse.ArgumentParser(
        description=(
            "Build the V33.20 historical causal fundamental/news dataset. "
            "Default sources require no API key: ForexFactory scheduled calendar "
            "plus GDELT unscheduled high-severity geopolitical events."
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
        "--calendar-source",
        choices=("financecalendar", "forexfactory", "trading_economics", "both"),
        default="forexfactory",
    )
    p.add_argument(
        "--breaking-source",
        choices=("gdelt", "alpha_vantage", "both", "none"),
        default="gdelt",
    )
    p.add_argument("--countries", nargs="*", default=DEFAULT_COUNTRIES)
    p.add_argument("--gdelt-min-sources", type=int, default=2)
    p.add_argument("--gdelt-min-articles", type=int, default=2)
    p.add_argument("--request-sleep-seconds", type=float, default=1.0)
    args = p.parse_args()

    start = datetime.strptime(args.start, "%Y-%m-%d").date()
    end = datetime.strptime(args.end, "%Y-%m-%d").date()
    if end < start:
        raise SystemExit("--end must be on or after --start")

    te_key = os.getenv("TRADINGECONOMICS_API_KEY", "").strip()
    alpha_key = os.getenv("ALPHAVANTAGE_API_KEY", "").strip()
    events: list[NewsEvent] = []

    # Scheduled macro/calendar layer. ForexFactory is the default no-key source.
    if args.calendar_source == "forexfactory":
        cursor = start
        while cursor <= end:
            chunk_end = min(cursor + timedelta(days=31), end)
            print(f"FF {cursor} -> {chunk_end}")
            try:
                chunk = fetch_forexfactory_calendar_range(cursor, chunk_end)
                events.extend(chunk)
                print(f"  events={len(chunk):,}")
            except Exception as exc:
                print(f"  ERROR: {type(exc).__name__}: {exc}")
            cursor = chunk_end + timedelta(days=1)

    # FinanceCalendar remains available as an explicitly selected source.
    if args.calendar_source == "financecalendar":
        cursor = start
        while cursor <= end:
            chunk_end = min(cursor + timedelta(days=91), end)
            print(f"FC {cursor} -> {chunk_end}")
            try:
                chunk = fetch_financecalendar_events(cursor, chunk_end)
                events.extend(chunk)
                print(f"  events={len(chunk):,}")
            except Exception as exc:
                print(f"  ERROR: {type(exc).__name__}: {exc}")
            cursor = chunk_end + timedelta(days=1)

    if args.calendar_source in {"trading_economics", "both"}:
        if not te_key:
            raise SystemExit(
                "TRADINGECONOMICS_API_KEY is required for --calendar-source "
                "trading_economics/both"
            )
        cursor = start
        while cursor <= end:
            chunk_end = min(cursor + timedelta(days=30), end)
            for country in args.countries:
                print(f"TE {country}: {cursor} -> {chunk_end}")
                try:
                    chunk = fetch_trading_economics_calendar(
                        api_key=te_key,
                        country=country,
                        start=cursor.isoformat(),
                        end=chunk_end.isoformat(),
                    )
                    events.extend(
                        e for e in chunk
                        if e.event_at is not None and start <= e.event_at.date() <= end
                    )
                    print(f"  events={len(chunk):,}")
                except Exception as exc:
                    print(f"  ERROR: {type(exc).__name__}: {exc}")
                if args.request_sleep_seconds > 0:
                    time.sleep(args.request_sleep_seconds)
            cursor = chunk_end + timedelta(days=1)

    # Unscheduled/breaking layer. GDELT supplies historical event records with
    # DATEADDED, allowing causal publication-time replay without an API key.
    if args.breaking_source in {"gdelt", "both"}:
        cursor = start
        while cursor <= end:
            print(f"GDELT {cursor}")
            try:
                chunk = fetch_gdelt_breaking_events_day(
                    cursor,
                    min_sources=args.gdelt_min_sources,
                    min_articles=args.gdelt_min_articles,
                )
                events.extend(chunk)
                print(f"  events={len(chunk):,}")
            except Exception as exc:
                print(f"  ERROR: {type(exc).__name__}: {exc}")
            cursor += timedelta(days=1)

    if args.breaking_source in {"alpha_vantage", "both"}:
        if not alpha_key:
            raise SystemExit(
                "ALPHAVANTAGE_API_KEY is required for --breaking-source "
                "alpha_vantage/both"
            )
        cursor = start
        while cursor <= end:
            chunk_end = min(cursor + timedelta(days=30), end)
            print(f"AV {cursor} -> {chunk_end}")
            try:
                chunk = fetch_alpha_vantage_news(
                    api_key=alpha_key,
                    limit=1000,
                    time_from=f"{cursor:%Y%m%d}T0000",
                    time_to=f"{chunk_end:%Y%m%d}T2359",
                )
                events.extend(chunk)
                print(f"  articles={len(chunk):,}")
            except Exception as exc:
                print(f"  ERROR: {type(exc).__name__}: {exc}")
            cursor = chunk_end + timedelta(days=1)

    events = _dedupe(events)
    frame = _as_frame(events)
    if not frame.empty:
        frame["published_at"] = pd.to_datetime(frame["published_at"], utc=True, errors="coerce")
        frame["event_at"] = pd.to_datetime(frame["event_at"], utc=True, errors="coerce")
        frame = frame.dropna(subset=["published_at"]).sort_values(
            ["published_at", "event_id"]
        ).reset_index(drop=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.output, index=False)

    if frame.empty:
        raise SystemExit(
            "Historical fundamental build produced zero events. "
            "Do not use this dataset for the final backtest."
        )

    print("\nHISTORICAL_FUNDAMENTAL_BUILD:")
    print(f"START={start.isoformat()}")
    print(f"END={end.isoformat()}")
    print(f"CALENDAR_SOURCE={args.calendar_source}")
    print(f"BREAKING_SOURCE={args.breaking_source}")
    print(f"EVENTS={len(frame):,}")
    print(f"SCHEDULED={int(frame['scheduled'].sum()) if not frame.empty else 0:,}")
    print(
        "HIGH_IMPACT="
        f"{int((frame['impact'].astype(str).str.lower() == 'high').sum()) if not frame.empty else 0:,}"
    )
    if not frame.empty:
        print(
            "HIGH_SCHEDULED_3STAR="
            f"{int(((frame['scheduled']) & (frame['importance_stars'] == 3)).sum()):,}"
        )
        print("BY_SOURCE:")
        print(frame.groupby(["source", "impact"]).size().to_string())
    print(f"OUTPUT={args.output.resolve()}")


if __name__ == "__main__":
    main()
