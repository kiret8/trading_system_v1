"""Raw-source diagnostics for the V33.20 historical fundamental ingestion.

Reports, for every configured source, what is actually available at the raw
level and where the candidate funnel loses rows, so a zero build can never be
mistaken for "the source has no data".

Usage:
    python scripts/diagnose_fundamental_sources.py --start 2025-01-06 --end 2025-01-12
"""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from trading_system.fundamental.providers import (
    GDELT_DAILY_EXPORT_URL,
    GDELT_EXPORT_COLUMNS_58,
    GDELT_EXPORT_COLUMNS_61,
    GDELT_INTRADAY_EXPORT_URL,
    _gdelt_download,
    fetch_gdelt_breaking_events_day,
    fetch_gdelt_daily_context,
    forexfactory_cache_dir,
    forexfactory_cached_months,
    gdelt_candidate_rows,
    gdelt_intraday_slot_times,
    missing_forexfactory_months,
    read_gdelt_export_frame,
)


def _get(url: str, timeout: int = 30) -> bytes:
    request = Request(url, headers={"User-Agent": "trading-system/0.1 diagnostic"})
    with urlopen(request, timeout=timeout) as response:
        body = response.read()
        print(f"HTTP_STATUS={getattr(response, 'status', 'unknown')}")
        print(f"CONTENT_TYPE={response.headers.get('Content-Type', '')}")
        print(f"BYTES={len(body):,}")
        return body


def diagnose_financecalendar(start: date, end: date) -> None:
    print("\n=== FINANCECALENDAR ===")
    url = "https://www.financecalendar.com/wp-json/fc/v1/calendar?" + urlencode(
        {"from": start.isoformat(), "to": end.isoformat(), "limit": 500}
    )
    print(f"URL={url}")
    try:
        text = _get(url).decode("utf-8", errors="replace")
        payload = json.loads(text)
        print(f"TOP_LEVEL_TYPE={type(payload).__name__}")
        if isinstance(payload, dict):
            print(f"TOP_LEVEL_KEYS={sorted(payload.keys())}")
            items = (
                payload.get("events") or payload.get("data") or payload.get("calendar") or []
            )
        else:
            items = payload
        print(f"RAW_ITEMS={len(items) if isinstance(items, list) else 'not-a-list'}")
        if isinstance(items, list) and items:
            print("FIRST_ITEM=" + json.dumps(items[0], default=str, ensure_ascii=False)[:600])
    except Exception as exc:  # noqa: BLE001 - diagnostic
        print(f"ERROR={type(exc).__name__}: {exc}")


def diagnose_gdelt_daily(day: date) -> None:
    """Show that the daily export carries a date-only DATEADDED (non-causal)."""
    print("\n=== GDELT DAILY EXPORT (date-level context only) ===")
    print(f"URL={GDELT_DAILY_EXPORT_URL.format(day=day)}")
    print(f"DECLARED_SCHEMA_58_FIELDS={list(GDELT_EXPORT_COLUMNS_58)}")
    try:
        context = fetch_gdelt_daily_context(day)
    except Exception as exc:  # noqa: BLE001 - diagnostic
        print(f"ERROR={type(exc).__name__}: {exc}")
        return
    print("CONTEXT=" + json.dumps(context.to_dict(), ensure_ascii=False))
    print(f"CAUSAL={context.causal} (date-only DATEADDED cannot be a publication time)")


def diagnose_gdelt_intraday(day: date, slot_limit: int) -> None:
    """Show the causal 15-minute export: real DATEADDED per slot."""
    print("\n=== GDELT 15-MINUTE INTRADAY EXPORT (causal breaking layer) ===")
    slots = gdelt_intraday_slot_times(day)
    print(f"URL_TEMPLATE={GDELT_INTRADAY_EXPORT_URL}")
    print(f"SLOTS_PER_DAY={len(slots)} FIRST={slots[0].isoformat()} LAST={slots[-1].isoformat()}")
    print(f"DECLARED_SCHEMA_61_FIELDS={list(GDELT_EXPORT_COLUMNS_61)}")
    for slot in slots[: max(1, slot_limit)]:
        url = GDELT_INTRADAY_EXPORT_URL.format(stamp=slot)
        try:
            payload = _gdelt_download(url, None, timeout=60)
            frame, diag = read_gdelt_export_frame(payload)
            candidates = gdelt_candidate_rows(frame)
            print(
                f"SLOT={slot:%Y%m%d%H%M%S} raw_rows={diag['raw_rows']:,} "
                f"fields={diag['field_count']} candidates={len(candidates)} "
                f"dateadded_sample={frame['DATEADDED'].iloc[0]!r} "
                f"sourceurl_empty={int((frame['SOURCEURL'].astype('string').fillna('') == '').sum())} "
                f"zip_bytes={len(payload):,}"
            )
        except Exception as exc:  # noqa: BLE001 - diagnostic
            print(f"SLOT={slot:%Y%m%d%H%M%S} ERROR={type(exc).__name__}: {exc}")

    diagnostics: dict[str, object] = {}
    try:
        events = fetch_gdelt_breaking_events_day(day, diagnostics=diagnostics)
    except Exception as exc:  # noqa: BLE001 - diagnostic
        print(f"DAY_FETCH_ERROR={type(exc).__name__}: {exc}")
        return
    print("DAY_FUNNEL=" + json.dumps(diagnostics, default=str))
    print(f"DAY_BREAKING_EVENTS={len(events)}")
    for event in events[:5]:
        print(
            "  SAMPLE "
            f"published_at={event.published_at.isoformat()} impact={event.impact} "
            f"scheduled={event.scheduled} stars={event.importance_stars} "
            f"type={event.event_type} url={event.source_url[:70]}"
        )


def diagnose_forexfactory(start: date, end: date) -> None:
    print("\n=== FOREXFACTORY CACHE ===")
    cache_dir = forexfactory_cache_dir()
    print(f"CACHE_DIR={cache_dir} EXISTS={cache_dir.is_dir()}")
    cached = sorted(forexfactory_cached_months())
    print(f"CACHED_MONTHS={cached[-12:] if cached else []} (total {len(cached)})")
    missing = missing_forexfactory_months(start, end)
    print(f"REQUESTED={start.isoformat()}..{end.isoformat()} MISSING_MONTHS={missing}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Raw-source diagnostics for historical ingestion.")
    parser.add_argument("--start", default="2025-01-06")
    parser.add_argument("--end", default="2025-01-12")
    parser.add_argument("--gdelt-day", default="")
    parser.add_argument("--gdelt-slot-limit", type=int, default=2)
    parser.add_argument("--skip-financecalendar", action="store_true")
    args = parser.parse_args()

    start = datetime.strptime(args.start, "%Y-%m-%d").date()
    end = datetime.strptime(args.end, "%Y-%m-%d").date()
    day = datetime.strptime(args.gdelt_day, "%Y-%m-%d").date() if args.gdelt_day else start

    if not args.skip_financecalendar:
        diagnose_financecalendar(start, end)
    diagnose_forexfactory(start, end)
    diagnose_gdelt_daily(day)
    diagnose_gdelt_intraday(day, args.gdelt_slot_limit)


if __name__ == "__main__":
    main()

