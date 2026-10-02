from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from trading_system.fundamental.pipeline import events_to_frame
from trading_system.fundamental.providers import (
    fetch_gdelt_breaking_events_day,
    fetch_gdelt_daily_context,
)
from trading_system.fundamental.replay import prepare_daily_context, prepare_news_events


def _parse_utc(value: str, name: str) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        raise SystemExit(f"--{name} must be timezone-aware.")
    return ts.tz_convert("UTC")


def _load_scheduled(path: Path, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(
            f"Scheduled news file missing: {path}. "
            "Build it first with scripts/build_historical_fundamental.py."
        )
    frame = prepare_news_events(pd.read_parquet(path))
    if frame.empty:
        raise SystemExit(f"Scheduled news file is empty: {path}")

    lo = start - pd.Timedelta(hours=72)
    hi = end + pd.Timedelta(minutes=15)
    scheduled = frame.loc[
        frame["scheduled"].fillna(False).astype(bool)
        & frame["published_at"].between(lo, hi, inclusive="both")
    ].copy()
    if scheduled.empty:
        raise SystemExit(
            "No scheduled events cover the requested replay window "
            f"(including 72h warm-up): {start}->{end}"
        )
    return scheduled


def _build_daily_context(
    path: Path,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    max_workers: int,
    cache_dir: Path | None,
) -> pd.DataFrame:
    """Rebuild the complete daily macro-context layer for the replay window.

    Daily context is descriptive only and becomes available at the following
    UTC midnight, so it cannot create same-day lookahead.
    """
    first_day = (start - pd.Timedelta(hours=72)).date()
    last_day = (end - pd.Timedelta(days=1)).date()
    days = list(pd.date_range(first_day, last_day, freq="D").date)

    rows: list[dict[str, object]] = []

    def load(day: date) -> dict[str, object]:
        try:
            context = fetch_gdelt_daily_context(
                day,
                cache_dir=cache_dir,
                max_workers=max_workers,
            ).to_dict()
            context["availability_status"] = "available"
            context["availability_error"] = ""
            return context
        except Exception as exc:  # noqa: BLE001 - preserve explicit source gaps
            return {
                "day": day.isoformat(),
                "available_at": (
                    pd.Timestamp(day).tz_localize("UTC")
                    + pd.Timedelta(days=1)
                ).isoformat(),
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
                "availability_error": f"{type(exc).__name__}: {exc}",
                "note": (
                    "GDELT source unavailable for this day. "
                    "No geopolitical context is inferred from the gap."
                ),
            }

    print(
        f"BUILD_DAILY_CONTEXT window={first_day.isoformat()}->{last_day.isoformat()} "
        f"days={len(days):,} workers={max_workers}"
    )
    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        for idx, row in enumerate(pool.map(load, days), start=1):
            rows.append(row)
            if idx % 20 == 0 or idx == len(days):
                print(f"DAILY_CONTEXT_PROGRESS={idx:,}/{len(days):,}")

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise SystemExit("Daily GDELT context rebuild returned zero rows.")

    frame["day"] = pd.to_datetime(frame["day"], errors="raise").dt.date.astype("string")
    frame = frame.sort_values("day").reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    print(
        f"DAILY_CONTEXT_REBUILT={path.resolve()} "
        f"rows={len(frame):,} "
        f"unavailable={int((frame['availability_status'].astype(str).str.lower() == 'unavailable').sum())}"
    )
    return prepare_daily_context(frame)


def _validate_daily_context(
    context: pd.DataFrame,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    if context.empty:
        raise SystemExit("Daily GDELT context is empty.")
    if "day" not in context.columns:
        raise SystemExit("Daily GDELT context has no day column.")

    days = pd.to_datetime(context["day"], errors="raise").dt.date
    expected_start = (start - pd.Timedelta(hours=72)).date()
    expected_end = (end - pd.Timedelta(days=1)).date()
    expected = pd.date_range(expected_start, expected_end, freq="D").date
    present = set(days.tolist())
    missing = [day.isoformat() for day in expected if day not in present]
    duplicate_days = int(days.duplicated().sum())
    unavailable = int(
        context.get(
            "availability_status",
            pd.Series("available", index=context.index),
        )
        .astype(str)
        .str.lower()
        .eq("unavailable")
        .sum()
    )
    if missing or duplicate_days:
        preview = ", ".join(missing[:10])
        raise SystemExit(
            "Daily GDELT context coverage is incomplete for the final replay: "
            f"expected_days={len(expected):,}, rows={len(context):,}, "
            f"missing_days={len(missing):,}, duplicate_days={duplicate_days}, "
            f"unavailable_rows={unavailable}. "
            f"Missing sample={preview or 'none'}"
        )
    return context


def _merge_news(scheduled: pd.DataFrame, breaking: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    lo = start - pd.Timedelta(hours=72)
    hi = end + pd.Timedelta(minutes=15)
    frames = [scheduled, breaking]
    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined["published_at"] = pd.to_datetime(
        combined["published_at"], utc=True, errors="raise"
    )
    combined = combined.loc[
        combined["published_at"].between(lo, hi, inclusive="both")
    ].copy()
    combined = (
        combined.sort_values(["published_at", "event_id"], kind="stable")
        .drop_duplicates("event_id", keep="first")
        .reset_index(drop=True)
    )
    combined.attrs["_prepared_news_events"] = True
    return combined


def _validate_or_classify_gdelt_failures(
    failures: list[str],
    *,
    timeout: int = 60,
) -> tuple[list[str], list[str]]:
    """Separate true failures from GDELT archives that were never published.

    A 15-minute slot is accepted as an explicit upstream gap only when:
    1) the request failed with HTTP 404, and
    2) that exact archive filename is absent from GDELT's masterfilelist.txt.

    No neighboring slot or alternate source is substituted.
    """
    if not failures:
        return [], []

    from trading_system.fundamental.providers import fetch_gdelt_intraday_masterfilelist

    published = fetch_gdelt_intraday_masterfilelist(timeout=timeout)
    remaining: list[str] = []
    unpublished: list[str] = []

    for failure in failures:
        stamp_match = re.search(r"(\d{14})", failure)
        filename = (
            f"{stamp_match.group(1)}.export.CSV.zip"
            if stamp_match
            else ""
        )
        is_404 = "HTTPError:HTTP Error 404: Not Found" in failure
        if is_404 and filename and filename not in published:
            unpublished.append(failure)
        else:
            remaining.append(failure)

    return remaining, unpublished


def build(
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    scheduled_path: Path,
    daily_context_path: Path,
    output_path: Path,
    cache_dir: Path | None,
    max_workers: int,
    min_sources: int,
    min_articles: int,
) -> dict[str, object]:
    if start >= end:
        raise SystemExit("--start must be before --end.")

    scheduled = _load_scheduled(scheduled_path, start, end)
    daily = _build_daily_context(
        daily_context_path,
        start=start,
        end=end,
        max_workers=max_workers,
        cache_dir=cache_dir,
    )
    daily = _validate_daily_context(
        daily,
        start=start,
        end=end,
    )

    first_day = (start - pd.Timedelta(hours=72)).date()
    last_day = end.date()
    day = first_day
    breaking_events = []
    failures: list[str] = []
    days_processed = 0

    print(
        f"CAUSAL_FUNDAMENTAL_WINDOW={start.isoformat()}->{end.isoformat()}"
    )
    print(
        f"GDELT_WARMUP_WINDOW={(start - pd.Timedelta(hours=72)).isoformat()}"
    )

    while day <= last_day:
        diag: dict[str, object] = {}
        try:
            events = fetch_gdelt_breaking_events_day(
                day,
                min_sources=int(min_sources),
                min_articles=int(min_articles),
                max_workers=int(max_workers),
                cache_dir=cache_dir,
                diagnostics=diag,
            )
            slots_loaded = int(diag.get("slots_loaded", 0) or 0)
            slots_failed = int(diag.get("slots_failed", 0) or 0)
            if slots_loaded != 96 or slots_failed != 0:
                failed_slot_details = tuple(
                    str(item) for item in (diag.get("failed_slots") or ())
                )
                if slots_failed and len(failed_slot_details) == slots_failed:
                    unresolved_slots, unpublished_slots = _validate_or_classify_gdelt_failures(
                        list(failed_slot_details),
                        timeout=60,
                    )
                    if unresolved_slots or len(unpublished_slots) != slots_failed:
                        detail = (
                            f" failed_slots={failed_slot_details}"
                            if failed_slot_details
                            else ""
                        )
                        raise RuntimeError(
                            f"GDELT causal coverage incomplete for {day.isoformat()}: "
                            f"slots_loaded={slots_loaded}, slots_failed={slots_failed}.{detail} "
                            "The final replay must not silently accept an unexplained partial 15-minute archive day."
                        )
                    upstream_unpublished_slots.extend(unpublished_slots)
                    breaking_events.extend(events)
                    print(
                        f"GDELT {day.isoformat()} events={len(events):,} "
                        f"slots_loaded={slots_loaded} "
                        f"slots_failed={slots_failed} "
                        f"upstream_unpublished_slots={len(unpublished_slots)} "
                        f"dateadded_valid={diag.get('dateadded_valid', '?')} "
                        f"breaking_events={diag.get('breaking_events', '?')}"
                    )
                    days_processed += 1
                    day += timedelta(days=1)
                    continue
                detail = (
                    f" failed_slots={failed_slot_details}"
                    if failed_slot_details
                    else ""
                )
                raise RuntimeError(
                    f"GDELT causal coverage incomplete for {day.isoformat()}: "
                    f"slots_loaded={slots_loaded}, slots_failed={slots_failed}.{detail} "
                    "The final replay must not silently accept a partial 15-minute archive day."
                )
            breaking_events.extend(events)
            print(
                f"GDELT {day.isoformat()} events={len(events):,} "
                f"slots_loaded={slots_loaded} "
                f"slots_failed={slots_failed} "
                f"dateadded_valid={diag.get('dateadded_valid', '?')} "
                f"breaking_events={diag.get('breaking_events', '?')}"
            )
        except Exception as exc:
            failures.append(
                f"{day.isoformat()}:{type(exc).__name__}:{exc}"
            )
            print(
                f"GDELT_ERROR {day.isoformat()} "
                f"{type(exc).__name__}: {exc}"
            )
        days_processed += 1
        day += timedelta(days=1)

    upstream_unpublished_slots: list[str] = []
    if failures:
        unresolved_failures, unpublished_failures = _validate_or_classify_gdelt_failures(
            failures,
            timeout=60,
        )
        upstream_unpublished_slots.extend(unpublished_failures)
        if unresolved_failures:
            preview = "\n".join(f"  {item}" for item in unresolved_failures[:10])
            raise SystemExit(
                f"GDELT causal build had {len(unresolved_failures)} unresolved failed day/slot(s). "
                "The final replay must not silently treat unexplained source failures as no news.\n"
                + preview
            )
        if unpublished_failures:
            print(
                "GDELT_UPSTREAM_UNPUBLISHED_SLOTS="
                f"{len(unpublished_failures):,}"
            )
            for item in unpublished_failures[:10]:
                print(f"GDELT_UPSTREAM_UNPUBLISHED {item}")

    breaking = (
        events_to_frame(breaking_events)
        if breaking_events
        else pd.DataFrame(
            columns=[
                "event_id", "published_at", "event_at", "source", "title",
                "event_type", "impact", "scheduled", "importance_stars",
                "usd_relevance", "gold_relevance", "gold_bias", "confidence",
                "topics", "summary", "source_url", "actual", "forecast", "previous",
                "currency", "usd_bias",
            ]
        )
    )
    breaking = prepare_news_events(breaking)

    merged = _merge_news(scheduled, breaking, start, end)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(output_path, index=False)

    scheduled_count = int(merged["scheduled"].fillna(False).astype(bool).sum())
    breaking_count = int((~merged["scheduled"].fillna(False).astype(bool)).sum())

    manifest = {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "warmup_hours": 72,
        "days_processed": days_processed,
        "scheduled_events": scheduled_count,
        "breaking_events": breaking_count,
        "total_events": int(len(merged)),
        "daily_context_rows": int(len(daily)),
        "daily_context_causal": False,
        "causal_breaking_timestamp_field": "published_at=GDELT DATEADDED",
        "gdelt_min_sources": int(min_sources),
        "gdelt_min_articles": int(min_articles),
        "gdelt_upstream_unpublished_slots": len(upstream_unpublished_slots),
        "gdelt_upstream_unpublished_failure_records": upstream_unpublished_slots[:100],
        "output": str(output_path.resolve()),
    }
    manifest_path = output_path.with_name(output_path.stem + "_manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print(f"SCHEDULED_EVENTS={scheduled_count:,}")
    print(f"BREAKING_EVENTS={breaking_count:,}")
    print(f"TOTAL_EVENTS={len(merged):,}")
    print(f"DAILY_CONTEXT_ROWS={len(daily):,}")
    print(f"OUTPUT={output_path.resolve()}")
    print(f"MANIFEST={manifest_path.resolve()}")

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build the causal fundamental/news dataset used by the final "
            "historical replay. Scheduled events come from the existing "
            "ForexFactory parquet; unscheduled breaking events come from "
            "the GDELT 15-minute intraday archives with real DATEADDED timestamps."
        )
    )
    parser.add_argument("--start", default="2025-09-10T00:00:00Z")
    parser.add_argument("--end", default="2026-09-10T00:00:00Z")
    parser.add_argument(
        "--scheduled-path",
        type=Path,
        default=Path("data/processed/fundamental/news_events.parquet"),
    )
    parser.add_argument(
        "--daily-context-path",
        type=Path,
        default=Path("data/processed/fundamental/gdelt_daily_context.parquet"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/fundamental/news_events_true_replay.parquet"),
    )
    parser.add_argument("--gdelt-max-workers", type=int, default=6)
    parser.add_argument("--gdelt-min-sources", type=int, default=2)
    parser.add_argument("--gdelt-min-articles", type=int, default=2)
    parser.add_argument("--cache-dir", type=Path, default=None)
    args = parser.parse_args()

    build(
        _parse_utc(args.start, "start"),
        _parse_utc(args.end, "end"),
        scheduled_path=args.scheduled_path,
        daily_context_path=args.daily_context_path,
        output_path=args.output,
        cache_dir=args.cache_dir,
        max_workers=max(1, int(args.gdelt_max_workers)),
        min_sources=max(1, int(args.gdelt_min_sources)),
        min_articles=max(1, int(args.gdelt_min_articles)),
    )


if __name__ == "__main__":
    main()
