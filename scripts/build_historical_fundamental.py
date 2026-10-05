from __future__ import annotations

import argparse
import os
import time
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from trading_system.fundamental.providers import (
    ensure_forexfactory_calendar_months,
    fetch_alpha_vantage_news,
    fetch_financecalendar_events,
    fetch_forexfactory_calendar_range,
    fetch_gdelt_breaking_events_day,
    fetch_gdelt_daily_context,
    fetch_trading_economics_calendar,
)
from trading_system.fundamental.schema import NewsEvent

DEFAULT_COUNTRIES = ["United States"]

EVENT_COLUMNS = [
    "event_id",
    "published_at",
    "event_at",
    "source",
    "title",
    "event_type",
    "currency",
    "impact",
    "scheduled",
    "importance_stars",
    "usd_relevance",
    "gold_relevance",
    "gold_bias",
    "usd_bias",
    "confidence",
    "actual",
    "forecast",
    "previous",
    "topics",
    "summary",
    "source_url",
]


def _as_frame(events: list[NewsEvent]) -> pd.DataFrame:
    if not events:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    return pd.DataFrame([event.to_dict() for event in events], columns=EVENT_COLUMNS)


def _dedupe(events: list[NewsEvent]) -> list[NewsEvent]:
    seen: set[str] = set()
    out: list[NewsEvent] = []
    for event in sorted(events, key=lambda e: (e.published_at, e.event_id)):
        if event.event_id in seen:
            continue
        seen.add(event.event_id)
        out.append(event)
    return out


def _iter_dates(start: date, end: date):
    cursor = start
    while cursor <= end:
        yield cursor
        cursor += timedelta(days=1)


def _print_layer_summary(
    label: str,
    events: list[NewsEvent],
) -> None:
    print(f"{label}_COUNT={len(events):,}")
    if not events:
        return
    by_source = Counter(event.source for event in events)
    by_impact = Counter(event.impact for event in events)
    print(f"{label}_BY_SOURCE=" + ";".join(f"{k}={v:,}" for k, v in sorted(by_source.items())))
    print(f"{label}_BY_IMPACT=" + ";".join(f"{k}={v:,}" for k, v in sorted(by_impact.items())))


def _normalize_output(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    frame = frame.copy()
    frame["published_at"] = pd.to_datetime(frame["published_at"], utc=True, errors="coerce")
    frame["event_at"] = pd.to_datetime(frame["event_at"], utc=True, errors="coerce")
    frame = (
        frame.dropna(subset=["published_at"])
        .sort_values(["published_at", "event_id"])
        .reset_index(drop=True)
    )
    return frame


def merge_daily_context(output: Path, new_rows: pd.DataFrame) -> pd.DataFrame:
    """Upsert rebuilt days into the existing daily context by ``day``.

    A narrow rebuild must never truncate previously built coverage.
    """
    if not output.exists():
        return new_rows.sort_values("day").reset_index(drop=True)
    existing = pd.read_parquet(output)
    if existing.empty or "day" not in existing.columns:
        return new_rows.sort_values("day").reset_index(drop=True)
    existing["day"] = (
        pd.to_datetime(existing["day"], errors="raise").dt.date.astype("string")
    )
    kept = existing[~existing["day"].isin(set(new_rows["day"]))]
    merged = pd.concat([kept, new_rows], ignore_index=True, sort=False)
    return merged.sort_values("day").reset_index(drop=True)


def _build_macro_context(
    start: date,
    end: date,
    *,
    output: Path,
    max_workers: int = 6,
) -> None:
    days = list(_iter_dates(start, end))
    rows: list[dict[str, object]] = []
    errors: list[str] = []

    def load(day: date):
        try:
            return day, fetch_gdelt_daily_context(day).to_dict(), None
        except Exception as exc:  # noqa: BLE001 - builder must report source failures
            return day, None, f"{day}:{type(exc).__name__}: {exc}"

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        for day, row, error in pool.map(load, days):
            print(f"GDELT_DAILY_CONTEXT {day}")
            if row is not None:
                row["availability_status"] = "available"
                row["availability_error"] = ""
                rows.append(row)
            if error is not None:
                errors.append(error)
                rows.append(
                    {
                        "day": day.isoformat(),
                        "available_at": (
                            datetime(day.year, day.month, day.day)
                            + timedelta(days=1)
                        ).isoformat() + "+00:00",
                        "raw_rows": 0,
                        "candidate_rows": 0,
                        "candidate_ratio": 0.0,
                        "gold_relevance": 0.0,
                        "usd_relevance": 0.0,
                        "gold_bias": "neutral",
                        "usd_bias": "neutral",
                        "confidence": 0.0,
                        "top_roots": "",
                        "max_num_sources": 0,
                        "max_num_articles": 0,
                        "dateadded_width": 0,
                        "dateadded_intraday": False,
                        "causal": False,
                        "source_kind": "unavailable",
                        "availability_lag_hours": 24,
                        "availability_status": "unavailable",
                        "availability_error": error,
                        "note": (
                            "GDELT source unavailable for this day. "
                            "No geopolitical context is inferred from the gap."
                        ),
                    }
                )
                print(f"  ERROR: {error}")

    rows.sort(key=lambda row: str(row.get("day", "")))
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise SystemExit(
            "Requested GDELT daily macro context, but no context rows were built. "
            "No macro-context parquet was written."
        )
    frame["day"] = pd.to_datetime(frame["day"], errors="raise").dt.date.astype("string")
    frame = merge_daily_context(output, frame)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output, index=False)
    print(
        f"MACRO_CONTEXT_OUTPUT={output.resolve()} "
        f"ROWS={len(frame):,} CAUSAL=False"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build the V33.20 historical fundamental/news dataset with separate "
            "causal scheduled and breaking-news layers."
        )
    )
    parser.add_argument("--start", required=True, help="YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="YYYY-MM-DD")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/fundamental/news_events.parquet"),
    )
    parser.add_argument(
        "--calendar-source",
        choices=("financecalendar", "forexfactory", "trading_economics", "both", "none"),
        default="forexfactory",
    )
    parser.add_argument(
        "--breaking-source",
        choices=("gdelt", "gdelt_daily_context", "alpha_vantage", "both", "none"),
        default="gdelt_daily_context",
        help=(
            "Historical unscheduled layer. 'gdelt' downloads causal 15-minute "
            "archives (96 files/day); 'gdelt_daily_context' downloads one "
            "date-level GDELT file/day and writes non-causal context only."
        ),
    )
    parser.add_argument("--countries", nargs="*", default=DEFAULT_COUNTRIES)
    parser.add_argument("--gdelt-min-sources", type=int, default=2)
    parser.add_argument("--gdelt-min-articles", type=int, default=2)
    parser.add_argument("--gdelt-max-workers", type=int, default=6)
    parser.add_argument(
        "--gdelt-daily-context-output",
        type=Path,
        default=None,
        help="Optional parquet path for non-causal GDELT daily macro context.",
    )
    parser.add_argument("--request-sleep-seconds", type=float, default=1.0)
    parser.add_argument(
        "--forexfactory-force-refresh",
        action="store_true",
        help="Refresh requested ForexFactory months using current currency/impact filters.",
    )
    args = parser.parse_args()

    if args.breaking_source == "gdelt_daily_context" and args.gdelt_daily_context_output is None:
        args.gdelt_daily_context_output = Path(
            "data/processed/fundamental/gdelt_daily_context.parquet"
        )

    if args.gdelt_max_workers < 1:
        raise SystemExit("--gdelt-max-workers must be >= 1")
    if args.request_sleep_seconds < 0:
        raise SystemExit("--request-sleep-seconds must be >= 0")

    start = datetime.strptime(args.start, "%Y-%m-%d").date()
    end = datetime.strptime(args.end, "%Y-%m-%d").date()
    if end < start:
        raise SystemExit("--end must be on or after --start")

    te_key = os.getenv("TRADINGECONOMICS_API_KEY", "").strip()
    alpha_key = os.getenv("ALPHAVANTAGE_API_KEY", "").strip()

    scheduled_events: list[NewsEvent] = []
    breaking_events: list[NewsEvent] = []
    layer_errors: list[str] = []

    if args.calendar_source in {"forexfactory", "both"}:
        try:
            if args.forexfactory_force_refresh:
                population = ensure_forexfactory_calendar_months(
                    start,
                    end,
                    force_refresh=True,
                )
            else:
                population = ensure_forexfactory_calendar_months(start, end)
            print(
                "FOREXFACTORY_POPULATE="
                f"missing={population['missing']:,};"
                f"fetched={population['fetched']:,};"
                f"failed={population['failed']:,}"
            )
        except Exception as exc:  # noqa: BLE001 - surface provider failure
            message = f"forexfactory populate: {type(exc).__name__}: {exc}"
            layer_errors.append(message)
            print(f"ERROR: {message}")

        cursor = start
        while cursor <= end:
            chunk_end = min(cursor + timedelta(days=31), end)
            print(f"FF {cursor} -> {chunk_end}")
            try:
                chunk = fetch_forexfactory_calendar_range(
                    cursor,
                    chunk_end,
                    auto_populate=False,
                )
                scheduled_events.extend(chunk)
                print(f"  events={len(chunk):,}")
            except Exception as exc:  # noqa: BLE001 - keep other layers running
                message = f"forexfactory {cursor}:{chunk_end}: {type(exc).__name__}: {exc}"
                layer_errors.append(message)
                print(f"  ERROR: {type(exc).__name__}: {exc}")
            cursor = chunk_end + timedelta(days=1)

    if args.calendar_source == "financecalendar":
        cursor = start
        while cursor <= end:
            chunk_end = min(cursor + timedelta(days=91), end)
            print(f"FC {cursor} -> {chunk_end}")
            try:
                chunk = fetch_financecalendar_events(cursor, chunk_end)
                scheduled_events.extend(chunk)
                print(f"  events={len(chunk):,}")
            except Exception as exc:  # noqa: BLE001
                message = f"financecalendar {cursor}:{chunk_end}: {type(exc).__name__}: {exc}"
                layer_errors.append(message)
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
                    scheduled_events.extend(
                        event
                        for event in chunk
                        if event.event_at is not None
                        and start <= event.event_at.date() <= end
                    )
                    print(f"  events={len(chunk):,}")
                except Exception as exc:  # noqa: BLE001
                    message = f"trading_economics {country} {cursor}:{chunk_end}: {type(exc).__name__}: {exc}"
                    layer_errors.append(message)
                    print(f"  ERROR: {type(exc).__name__}: {exc}")
                if args.request_sleep_seconds > 0:
                    time.sleep(args.request_sleep_seconds)
            cursor = chunk_end + timedelta(days=1)

    if args.breaking_source in {"gdelt", "both"}:
        for day in _iter_dates(start, end):
            print(f"GDELT {day}")
            diagnostics: dict[str, object] = {}
            try:
                chunk = fetch_gdelt_breaking_events_day(
                    day,
                    min_sources=args.gdelt_min_sources,
                    min_articles=args.gdelt_min_articles,
                    max_workers=args.gdelt_max_workers,
                    diagnostics=diagnostics,
                )
                breaking_events.extend(chunk)
                print(f"  events={len(chunk):,}")
                print(
                    "  funnel="
                    + ";".join(
                        f"{key}={value}"
                        for key, value in diagnostics.items()
                        if key not in {"failed_slots"}
                    )
                )
            except Exception as exc:  # noqa: BLE001
                message = f"gdelt {day}: {type(exc).__name__}: {exc}"
                layer_errors.append(message)
                print(f"  ERROR: {type(exc).__name__}: {exc}")

    if args.breaking_source == "gdelt_daily_context":
        print(
            "GDELT_DAILY_CONTEXT_MODE=enabled "
            f"workers={args.gdelt_max_workers}"
        )
        try:
            _build_macro_context(
                start,
                end,
                output=args.gdelt_daily_context_output,
                max_workers=args.gdelt_max_workers,
            )
        except Exception as exc:  # noqa: BLE001
            message = f"gdelt_daily_context: {type(exc).__name__}: {exc}"
            layer_errors.append(message)
            print(f"ERROR: {message}")

    if args.breaking_source in {"alpha_vantage", "both"}:
        if not alpha_key:
            raise SystemExit(
                "ALPHAVANTAGE_API_KEY is required for --breaking-source "
                "alpha_vantage/both"
            )
        for day in _iter_dates(start, end):
            try:
                chunk = fetch_alpha_vantage_news(
                    api_key=alpha_key,
                    limit=1000,
                    time_from=f"{day:%Y%m%d}T0000",
                    time_to=f"{day:%Y%m%d}T2359",
                )
                breaking_events.extend(chunk)
            except Exception as exc:  # noqa: BLE001
                message = f"alpha_vantage {day}: {type(exc).__name__}: {exc}"
                layer_errors.append(message)
                print(f"AV {day} ERROR: {type(exc).__name__}: {exc}")

    scheduled_events = _dedupe(scheduled_events)
    breaking_events = _dedupe(breaking_events)
    all_events = _dedupe(scheduled_events + breaking_events)
    frame = _normalize_output(_as_frame(all_events))

    print("\nHISTORICAL_FUNDAMENTAL_BUILD:")
    print(f"START={start.isoformat()}")
    print(f"END={end.isoformat()}")
    print(f"CALENDAR_SOURCE={args.calendar_source}")
    print(f"BREAKING_SOURCE={args.breaking_source}")
    print(f"SCHEDULED_EVENTS={len(scheduled_events):,}")
    print(f"BREAKING_EVENTS={len(breaking_events):,}")
    print(f"TOTAL_EVENTS={len(frame):,}")

    _print_layer_summary("SCHEDULED_EVENTS", scheduled_events)
    _print_layer_summary("BREAKING_EVENTS", breaking_events)

    if scheduled_events:
        stars = Counter(event.importance_stars for event in scheduled_events)
        print(
            "SCHEDULED_STARS="
            + ";".join(f"{key}={stars[key]:,}" for key in (1, 2, 3) if stars[key])
        )

    if layer_errors:
        print("LAYER_ERRORS:")
        for error in layer_errors[:20]:
            print(f"  {error}")

    scheduled_requested = args.calendar_source != "none"
    breaking_requested = args.breaking_source in {"gdelt", "alpha_vantage", "both"}
    if scheduled_requested and not scheduled_events:
        print("WARNING:SCHEDULED_LAYER_ZERO")
    if breaking_requested and not breaking_events:
        print("WARNING:BREAKING_LAYER_ZERO")

    if frame.empty:
        context_only = (
            args.breaking_source == "gdelt_daily_context"
            and args.calendar_source == "none"
            and args.gdelt_daily_context_output is not None
        )
        if not context_only:
            raise SystemExit(
                "Historical fundamental build produced zero events across all requested "
                "layers. No empty parquet was written."
            )
        print("OUTPUT=not_written_context_only")
        print("OUTPUT_NONEMPTY=False")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(args.output, index=False)

        print(f"OUTPUT={args.output.resolve()}")
        print("OUTPUT_NONEMPTY=True")


if __name__ == "__main__":
    main()
