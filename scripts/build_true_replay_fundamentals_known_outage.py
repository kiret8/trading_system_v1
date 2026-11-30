"""Build causal news/daily-context inputs for a replay window with a declared
upstream GDELT outage.

This wraps scripts/build_true_replay_fundamentals.py helpers without modifying
them. Days inside the declared outage are never downloaded: their daily-context
rows are marked unavailable and no breaking events are created for them. Every
other day follows the original build rules, including unexplained-failure aborts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_true_replay_fundamentals as base  # noqa: E402

from trading_system.fundamental.pipeline import events_to_frame  # noqa: E402
from trading_system.fundamental.providers import (  # noqa: E402
    fetch_gdelt_breaking_events_day,
    fetch_gdelt_daily_context,
)
from trading_system.fundamental.replay import (  # noqa: E402
    prepare_daily_context,
    prepare_news_events,
)

CANONICAL_PROTECTED = {
    "news_events_true_replay.parquet",
    "news_events_true_replay_manifest.json",
    "gdelt_daily_context.parquet",
    "news_events.parquet",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _outage_row(day: date, label: str) -> dict[str, object]:
    return {
        "day": day.isoformat(),
        "available_at": (
            pd.Timestamp(day).tz_localize("UTC") + pd.Timedelta(days=1)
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
        "availability_error": f"known_upstream_outage:{label}",
        "note": (
            "Known GDELT upstream outage; not downloaded. No geopolitical "
            "context is inferred from the gap."
        ),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--outage-start", required=True, help="First outage day (UTC date).")
    p.add_argument("--outage-end", required=True, help="Last outage day (UTC date, inclusive).")
    p.add_argument(
        "--scheduled-path",
        type=Path,
        default=Path("data/processed/fundamental/news_events.parquet"),
    )
    p.add_argument("--daily-context-path", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--gdelt-max-workers", type=int, default=6)
    p.add_argument("--gdelt-min-sources", type=int, default=2)
    p.add_argument("--gdelt-min-articles", type=int, default=2)
    p.add_argument("--cache-dir", type=Path, default=None)
    a = p.parse_args()

    start = base._parse_utc(a.start, "start")
    end = base._parse_utc(a.end, "end")
    if start >= end:
        raise SystemExit("--start must be before --end.")
    o_start = date.fromisoformat(a.outage_start)
    o_end = date.fromisoformat(a.outage_end)
    outage_label = f"{o_start.isoformat()}..{o_end.isoformat()}"

    for target in (a.output, a.daily_context_path):
        if target.name in CANONICAL_PROTECTED:
            raise SystemExit(f"Refusing to write protected canonical file name: {target}")
        if target.exists():
            raise SystemExit(f"Refusing to overwrite existing file: {target}")
    manifest_path = a.output.with_name(a.output.stem + "_manifest.json")
    if manifest_path.exists():
        raise SystemExit(f"Refusing to overwrite existing manifest: {manifest_path}")

    def in_outage(d: date) -> bool:
        return o_start <= d <= o_end

    scheduled = base._load_scheduled(a.scheduled_path, start, end)

    first_day = (start - pd.Timedelta(hours=72)).date()
    last_context_day = (end - pd.Timedelta(days=1)).date()
    ctx_days = list(pd.date_range(first_day, last_context_day, freq="D").date)

    def load_ctx(day: date) -> dict[str, object]:
        if in_outage(day):
            return _outage_row(day, outage_label)
        try:
            row = fetch_gdelt_daily_context(
                day, cache_dir=a.cache_dir, max_workers=a.gdelt_max_workers
            ).to_dict()
            row["availability_status"] = "available"
            row["availability_error"] = ""
            return row
        except Exception as exc:  # noqa: BLE001 - surfaced, never silently accepted
            row = _outage_row(day, "")
            row["availability_error"] = f"UNEXPLAINED:{type(exc).__name__}:{exc}"
            row["note"] = "GDELT source unavailable outside the declared outage."
            return row

    print(f"DAILY_CONTEXT days={len(ctx_days)} window={ctx_days[0]}..{ctx_days[-1]}")
    rows = []
    with ThreadPoolExecutor(max_workers=max(1, a.gdelt_max_workers)) as pool:
        for i, row in enumerate(pool.map(load_ctx, ctx_days), start=1):
            rows.append(row)
            if i % 20 == 0 or i == len(ctx_days):
                print(f"DAILY_CONTEXT_PROGRESS={i}/{len(ctx_days)}", flush=True)
    daily_raw = pd.DataFrame(rows)
    daily_raw["day"] = (
        pd.to_datetime(daily_raw["day"], errors="raise").dt.date.astype("string")
    )
    daily_raw = daily_raw.sort_values("day").reset_index(drop=True)
    unexplained = daily_raw[
        daily_raw["availability_error"].astype(str).str.startswith("UNEXPLAINED")
    ]
    a.daily_context_path.parent.mkdir(parents=True, exist_ok=True)
    daily_raw.to_parquet(a.daily_context_path, index=False)
    daily = base._validate_daily_context(
        prepare_daily_context(daily_raw), start=start, end=end
    )
    print(
        f"DAILY_CONTEXT_WRITTEN={a.daily_context_path.resolve()} rows={len(daily_raw)} "
        f"unavailable={int((daily_raw['availability_status'] == 'unavailable').sum())} "
        f"unexplained_unavailable={len(unexplained)}"
    )

    day = first_day
    last_day = end.date()
    breaking_events = []
    failures: list[str] = []
    unpublished_all: list[str] = []
    skipped_outage_days: list[str] = []
    partial_days: dict[str, list[str]] = {}
    published_cache: list[set[str]] = []

    def _unpublished_slots_for_day(d: date) -> set[str]:
        from trading_system.fundamental.providers import fetch_gdelt_intraday_masterfilelist

        if not published_cache:
            published_cache.append(set(fetch_gdelt_intraday_masterfilelist(timeout=60)))
        stamps = pd.date_range(
            pd.Timestamp(d), periods=96, freq="15min"
        ).strftime("%Y%m%d%H%M%S")
        return {s for s in stamps if f"{s}.export.CSV.zip" not in published_cache[0]}

    days_processed = 0
    while day <= last_day:
        if in_outage(day):
            skipped_outage_days.append(day.isoformat())
            day += timedelta(days=1)
            continue
        diag: dict[str, object] = {}
        try:
            events = fetch_gdelt_breaking_events_day(
                day,
                min_sources=a.gdelt_min_sources,
                min_articles=a.gdelt_min_articles,
                max_workers=a.gdelt_max_workers,
                cache_dir=a.cache_dir,
                diagnostics=diag,
            )
            loaded = int(diag.get("slots_loaded", 0) or 0)
            failed = int(diag.get("slots_failed", 0) or 0)
            if loaded != 96 or failed != 0:
                details = tuple(str(x) for x in (diag.get("failed_slots") or ()))
                if failed and len(details) == failed:
                    unresolved, unpublished = base._validate_or_classify_gdelt_failures(
                        list(details), timeout=60
                    )
                    if unresolved or len(unpublished) != failed:
                        raise RuntimeError(
                            f"GDELT coverage incomplete for {day}: loaded={loaded} "
                            f"failed={failed} details={details}"
                        )
                    unpublished_all.extend(unpublished)
                elif failed and loaded + failed == 96 and details:
                    # diagnostics keep only the first 5 failures, so verify the complete
                    # failed set against the masterfilelist instead of dropping the day.
                    missing = _unpublished_slots_for_day(day)
                    first_ok = all(
                        "HTTP Error 404" in d and d[:14] in missing for d in details
                    )
                    if not first_ok or len(missing) != failed:
                        raise RuntimeError(
                            f"GDELT coverage incomplete for {day}: loaded={loaded} "
                            f"failed={failed} details={details}"
                        )
                    unpublished_all.extend(
                        f"{s}:HTTPError:HTTP Error 404: Not Found (masterfilelist-absent)"
                        for s in sorted(missing)
                    )
                    partial_days[day.isoformat()] = sorted(missing)
                else:
                    raise RuntimeError(
                        f"GDELT coverage incomplete for {day}: loaded={loaded} "
                        f"failed={failed} details={details}"
                    )
            breaking_events.extend(events)
            print(
                f"GDELT {day} events={len(events):,} loaded={loaded} failed={failed}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{day.isoformat()}:{type(exc).__name__}:{exc}")
            print(f"GDELT_ERROR {day} {type(exc).__name__}: {exc}", flush=True)
        days_processed += 1
        day += timedelta(days=1)

    if failures:
        unresolved, unpublished = base._validate_or_classify_gdelt_failures(
            failures, timeout=60
        )
        unpublished_all.extend(unpublished)
        if unresolved:
            preview = "\n".join(f"  {x}" for x in unresolved[:10])
            raise SystemExit(
                f"{len(unresolved)} unresolved GDELT failure(s) outside the declared "
                f"outage; refusing to build.\n{preview}"
            )

    breaking = prepare_news_events(
        events_to_frame(breaking_events) if breaking_events else pd.DataFrame()
    )
    merged = base._merge_news(scheduled, breaking, start, end)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(a.output, index=False)

    sched = merged["scheduled"].fillna(False).astype(bool)
    manifest = {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "warmup_hours": 72,
        "days_processed": days_processed,
        "known_outage": {
            "start": o_start.isoformat(),
            "end": o_end.isoformat(),
            "handling": "not downloaded; daily context unavailable; no breaking events",
            "skipped_breaking_days": skipped_outage_days,
        },
        "scheduled_events": int(sched.sum()),
        "breaking_events": int((~sched).sum()),
        "total_events": int(len(merged)),
        "daily_context_rows": int(len(daily)),
        "daily_context_unavailable_rows": int(
            (daily_raw["availability_status"] == "unavailable").sum()
        ),
        "daily_context_causal": False,
        "gdelt_min_sources": a.gdelt_min_sources,
        "gdelt_min_articles": a.gdelt_min_articles,
        "gdelt_upstream_unpublished_slots_outside_outage": len(unpublished_all),
        "gdelt_upstream_unpublished_records": unpublished_all,
        "gdelt_partial_coverage_days_events_kept": partial_days,
        "partial_day_policy": (
            "events from loaded slots are kept; every failed slot is verified as HTTP 404 "
            "and absent from the GDELT masterfilelist; not part of the known outage"
        ),
        "scheduled_source": {
            "path": str(a.scheduled_path),
            "sha256": _sha256(a.scheduled_path),
        },
        "output": str(a.output.resolve()),
        "output_sha256": _sha256(a.output),
        "daily_context_output": str(a.daily_context_path.resolve()),
        "daily_context_sha256": _sha256(a.daily_context_path),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"SCHEDULED_EVENTS={manifest['scheduled_events']:,}")
    print(f"BREAKING_EVENTS={manifest['breaking_events']:,}")
    print(f"OUTPUT={a.output.resolve()}")
    print(f"MANIFEST={manifest_path.resolve()}")


if __name__ == "__main__":
    main()
