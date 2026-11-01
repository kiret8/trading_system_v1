from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from trading_system.fundamental.pipeline import events_to_frame
from trading_system.fundamental.providers import fetch_forexfactory_calendar_range
from trading_system.fundamental.replay import (
    prepare_daily_context,
    prepare_news_events,
    setup_reading_allowed,
    snapshot_at,
)


@dataclass
class LiveNewsFeed:
    """Combine scheduled ForexFactory events with context-only Marketaux news.

    ForexFactory remains the authoritative scheduled calendar and readiness
    source. Marketaux is optional supplementary context and is never allowed
    to create scheduled-news locks or force-close cutoffs.
    """

    path: Path = Path("data/processed/fundamental/news_events.parquet")
    max_age_minutes: int = 30
    daily_context_path: Path = Path(
        "data/processed/fundamental/gdelt_daily_context.parquet"
    )
    marketaux_path: Path = Path(
        "data/processed/fundamental/news_realtime_marketaux_final_v2.parquet"
    )

    def __post_init__(self) -> None:
        self._events = pd.DataFrame()
        self._calendar_events = pd.DataFrame()
        self._marketaux_events = pd.DataFrame()
        self._loaded_mtime_ns: int | None = None
        self._marketaux_loaded_mtime_ns: int | None = None
        self._valid = False
        self._marketaux_error: str | None = None
        self._daily_context = pd.DataFrame()
        self._daily_loaded_mtime_ns: int | None = None

    def refresh(self, now: pd.Timestamp) -> pd.DataFrame:
        now = pd.Timestamp(now)
        if now.tzinfo is None:
            now = now.tz_localize("UTC")
        else:
            now = now.tz_convert("UTC")

        # The historical V33 fundamental builder uses Forex Factory as the
        # scheduled calendar source. Refresh a rolling local-date window with
        # that exact provider when the normalized parquet is missing/stale.
        if not self.is_fresh(now):
            try:
                local_date = now.tz_convert("Europe/Skopje").date()
                start = local_date - timedelta(days=4)
                end = local_date + timedelta(days=2)
                events: list = []
                for event_start, event_end in (
                    (start, min(end, start + timedelta(days=31))),
                ):
                    events.extend(
                        fetch_forexfactory_calendar_range(
                            event_start,
                            event_end,
                            auto_populate=True,
                        )
                    )
                frame = events_to_frame(events)
                self.path.parent.mkdir(parents=True, exist_ok=True)
                frame.to_parquet(self.path, index=False)
            except Exception:
                # Live entry remains fail-closed below if the source cannot
                # be refreshed.
                pass

        if not self.path.exists():
            self._events = pd.DataFrame()
            self._loaded_mtime_ns = None
            self._valid = False
            return self._events

        stat = self.path.stat()
        if self._loaded_mtime_ns != stat.st_mtime_ns:
            try:
                raw = pd.read_parquet(self.path)
                required = {"published_at", "event_at", "impact", "currency", "scheduled"}
                self._valid = required.issubset(raw.columns)
                self._calendar_events = (
                    prepare_news_events(raw) if self._valid else pd.DataFrame()
                )
            except Exception:
                self._calendar_events = pd.DataFrame()
                self._valid = False
            self._loaded_mtime_ns = stat.st_mtime_ns

        # Marketaux is deliberately a separate, optional archive. Its rows are
        # forcibly normalized as unscheduled context so they can never activate
        # the ForexFactory scheduled-news entry lock or force-close rules.
        self._refresh_marketaux_archive()

        frames = [
            frame
            for frame in (self._calendar_events, self._marketaux_events)
            if not frame.empty
        ]
        if frames:
            combined = pd.concat(frames, ignore_index=True, sort=False)
            if "event_id" in combined.columns:
                combined = combined.drop_duplicates(
                    subset=["event_id"], keep="last"
                )
            if "published_at" in combined.columns:
                combined["published_at"] = pd.to_datetime(
                    combined["published_at"], utc=True, errors="coerce"
                )
                combined = combined.dropna(subset=["published_at"])
                combined = combined.sort_values("published_at")
            self._events = combined.reset_index(drop=True)
        else:
            self._events = pd.DataFrame()

        if self.daily_context_path.exists():
            daily_stat = self.daily_context_path.stat()
            if self._daily_loaded_mtime_ns != daily_stat.st_mtime_ns:
                try:
                    self._daily_context = prepare_daily_context(
                        pd.read_parquet(self.daily_context_path)
                    )
                except Exception:
                    self._daily_context = pd.DataFrame()
                self._daily_loaded_mtime_ns = daily_stat.st_mtime_ns
        else:
            self._daily_context = pd.DataFrame()
            self._daily_loaded_mtime_ns = None

        return self._events

    def _refresh_marketaux_archive(self) -> None:
        """Load Marketaux breaking-news context without affecting FF readiness."""
        if not self.marketaux_path.exists():
            self._marketaux_events = pd.DataFrame()
            self._marketaux_loaded_mtime_ns = None
            self._marketaux_error = None
            return

        try:
            stat = self.marketaux_path.stat()
        except OSError as exc:
            self._marketaux_error = f"{type(exc).__name__}: {exc}"
            return

        if self._marketaux_loaded_mtime_ns == stat.st_mtime_ns:
            return

        try:
            raw = pd.read_parquet(self.marketaux_path)
            required = {"event_id", "published_at", "title", "impact"}
            missing = required.difference(raw.columns)
            if missing:
                raise ValueError(
                    "Marketaux archive is missing required columns: "
                    + ", ".join(sorted(missing))
                )

            raw = raw.copy()
            # Hard isolation invariant: Marketaux stories are descriptive
            # breaking-news context only, never scheduled calendar events.
            raw["event_at"] = pd.NaT
            raw["scheduled"] = False
            raw["importance_stars"] = pd.NA
            raw["currency"] = None
            self._marketaux_events = prepare_news_events(raw)
            self._marketaux_error = None
        except Exception as exc:
            # The supplementary provider must not invalidate the ForexFactory
            # calendar or stop an otherwise-ready live news feed.
            self._marketaux_events = pd.DataFrame()
            self._marketaux_error = f"{type(exc).__name__}: {exc}"
        finally:
            self._marketaux_loaded_mtime_ns = stat.st_mtime_ns

    def is_fresh(self, now: pd.Timestamp) -> bool:
        if not self.path.exists() or not self._valid:
            return False
        age = max(0.0, now.to_pydatetime().timestamp() - self.path.stat().st_mtime)
        return age <= max(1, self.max_age_minutes) * 60

    def is_ready(self, now: pd.Timestamp) -> bool:
        self.refresh(now)
        return self.is_fresh(now)

    def events(self, now: pd.Timestamp) -> pd.DataFrame:
        return self.refresh(now)

    def entry_allowed(self, ts: pd.Timestamp) -> tuple[bool, str]:
        return setup_reading_allowed(ts, self._events)

    def fundamental_snapshot(self, ts: pd.Timestamp):
        return snapshot_at(
            self._events,
            ts,
            daily_context=self._daily_context,
        )


__all__ = ["LiveNewsFeed"]
