from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from time import monotonic
from typing import Any, Callable

import pandas as pd

from .market_data import ICMARKETS_TIMEZONE_NAME, MT5MarketData


@dataclass(frozen=True)
class BrokerClockSnapshot:
    now_utc: pd.Timestamp | None
    last_tick_utc: pd.Timestamp | None
    tick_age_seconds: float | None
    ready: bool
    fresh: bool
    reason: str | None = None


class BrokerClock:
    """Broker-time clock anchored to MT5 ticks and advanced with monotonic time.

    The first observed tick is only a baseline. The clock becomes ready after
    MT5 reports a strictly newer tick. This avoids treating an old quote from
    before startup (for example, after a weekend) as the current time.

    IC Markets' November fallback hour is resolved from the ordered live tick
    sequence. If the process starts inside that ambiguous hour, entries remain
    blocked until a rollback or an unambiguous 03:00 server-time tick resolves it.
    """

    _FALLBACK_SECONDS = 60 * 60
    _FALLBACK_TOLERANCE_SECONDS = 120.0

    def __init__(
        self,
        mt5: Any,
        *,
        symbol: str = "XAUUSD",
        server_timezone: str = ICMARKETS_TIMEZONE_NAME,
        max_tick_age_seconds: float = 30.0,
        monotonic_fn: Callable[[], float] = monotonic,
        timestamp_converter: Callable[[float], pd.Timestamp] | None = None,
    ) -> None:
        if max_tick_age_seconds <= 0:
            raise ValueError("max_tick_age_seconds must be positive")

        self.mt5 = mt5
        self.symbol = str(symbol)
        self.server_timezone = str(server_timezone)
        self.max_tick_age_seconds = float(max_tick_age_seconds)
        self._monotonic = monotonic_fn
        self._uses_default_icmarkets_converter = (
            timestamp_converter is None
            and self.server_timezone.casefold() == ICMARKETS_TIMEZONE_NAME.casefold()
        )
        self._convert_timestamp = timestamp_converter or (
            lambda seconds: MT5MarketData.mt5_time_to_utc(
                seconds, self.server_timezone
            )
        )

        self._last_tick_msc: int | None = None
        self._last_tick_utc: pd.Timestamp | None = None
        self._last_tick_wall_time: pd.Timestamp | None = None
        self._last_tick_seen_monotonic: float | None = None

        self._ambiguous_fallback_date: date | None = None
        self._ambiguous_fallback_fold: int | None = None

        self._anchor_tick_utc: pd.Timestamp | None = None
        self._anchor_monotonic: float | None = None

        self._snapshot = BrokerClockSnapshot(
            now_utc=None,
            last_tick_utc=None,
            tick_age_seconds=None,
            ready=False,
            fresh=False,
            reason="not_initialized",
        )

    @staticmethod
    def _extract_tick_time(tick: Any) -> tuple[int, float, pd.Timestamp]:
        raw_msc = getattr(tick, "time_msc", None)

        if raw_msc is not None and int(raw_msc) > 0:
            tick_msc = int(raw_msc)
            seconds = tick_msc / 1000.0
        else:
            raw_seconds = getattr(tick, "time", None)
            if raw_seconds is None or float(raw_seconds) <= 0:
                raise ValueError("MT5 tick has no usable time or time_msc")
            seconds = float(raw_seconds)
            tick_msc = int(round(seconds * 1000.0))

        # MT5's encoded epoch decodes to the broker wall-clock fields. Keep
        # those fields naive for ordered DST-transition detection.
        wall_time = pd.Timestamp(pd.to_datetime(tick_msc, unit="ms"))
        return tick_msc, seconds, wall_time

    def _read_tick(self) -> tuple[int, float, pd.Timestamp] | None:
        tick = self.mt5.symbol_info_tick(self.symbol)
        if tick is None:
            return None
        return self._extract_tick_time(tick)

    @staticmethod
    def _first_sunday_in_november(year: int) -> date:
        first = date(year, 11, 1)
        return first + timedelta(days=(6 - first.weekday()) % 7)

    def _is_ambiguous_fallback_hour(self, wall_time: pd.Timestamp) -> bool:
        return (
            self._uses_default_icmarkets_converter
            and wall_time.month == 11
            and wall_time.date() == self._first_sunday_in_november(wall_time.year)
            and wall_time.hour == 2
        )

    def _resolve_ambiguous_fold(
        self,
        wall_time: pd.Timestamp,
        now_monotonic: float,
    ) -> tuple[int | None, bool]:
        """Resolve the repeated IC Markets November hour from ordered ticks.

        The difference between monotonic elapsed time and broker wall-clock
        advance reveals the one-hour rollback, including across quote gaps.
        If startup occurs mid-hour without enough context, remain unresolved.
        """
        if not self._is_ambiguous_fallback_hour(wall_time):
            if (
                self._ambiguous_fallback_date is not None
                and (
                    wall_time.date() != self._ambiguous_fallback_date
                    or wall_time.hour != 2
                )
            ):
                self._ambiguous_fallback_date = None
                self._ambiguous_fallback_fold = None
            return None, False

        previous = self._last_tick_wall_time
        if previous is not None and previous.date() == wall_time.date():
            elapsed = (
                max(0.0, now_monotonic - self._last_tick_seen_monotonic)
                if self._last_tick_seen_monotonic is not None
                else 0.0
            )
            wall_delta = (wall_time - previous).total_seconds()
            inferred_offset = elapsed - wall_delta

            # Across fallback, real elapsed time exceeds the broker wall-clock
            # delta by one hour. This also handles a quote gap spanning rollback.
            if abs(inferred_offset - self._FALLBACK_SECONDS) <= self._FALLBACK_TOLERANCE_SECONDS:
                self._ambiguous_fallback_date = wall_time.date()
                self._ambiguous_fallback_fold = 1
                return 1, wall_time < previous

            # Matching monotonic and wall-clock advances identifies the first
            # occurrence when entering 02:00 from an earlier server hour.
            if previous < wall_time and previous.hour < 2:
                self._ambiguous_fallback_date = wall_time.date()
                self._ambiguous_fallback_fold = 0
                return 0, False

        if self._ambiguous_fallback_date == wall_time.date():
            return self._ambiguous_fallback_fold, False
        return None, False

    def _convert_tick_timestamp(
        self,
        seconds: float,
        *,
        ambiguous_fold: int | None,
    ) -> pd.Timestamp:
        if self._uses_default_icmarkets_converter:
            if ambiguous_fold in (0, 1):
                # Resolve this one ambiguous hour from ordered live ticks.
                # Keep the stateless historical converter fail-closed.
                wall_as_utc = pd.Timestamp(
                    pd.to_datetime(seconds, unit="s", utc=True)
                )
                server_utc_offset_hours = 3 if ambiguous_fold == 0 else 2
                timestamp = wall_as_utc - pd.Timedelta(
                    hours=server_utc_offset_hours
                )
            else:
                timestamp = MT5MarketData.mt5_time_to_utc(
                    seconds, self.server_timezone
                )
        else:
            timestamp = self._convert_timestamp(seconds)

        timestamp = pd.Timestamp(timestamp)
        if timestamp.tzinfo is None:
            raise ValueError("Broker timestamp converter must return timezone-aware UTC")
        return timestamp.tz_convert("UTC")

    def _wait_for_tick_resolution(
        self,
        tick_msc: int,
        wall_time: pd.Timestamp,
        now_monotonic: float,
        reason: str,
    ) -> BrokerClockSnapshot:
        self._last_tick_msc = tick_msc
        self._last_tick_utc = None
        self._last_tick_wall_time = wall_time
        self._last_tick_seen_monotonic = now_monotonic
        self._anchor_tick_utc = None
        self._anchor_monotonic = None
        self._snapshot = BrokerClockSnapshot(
            now_utc=None,
            last_tick_utc=None,
            tick_age_seconds=None,
            ready=False,
            fresh=False,
            reason=reason,
        )
        return self._snapshot

    def _build_snapshot(
        self,
        now_monotonic: float,
        reason: str | None = None,
    ) -> BrokerClockSnapshot:
        if self._anchor_tick_utc is None or self._anchor_monotonic is None:
            self._snapshot = BrokerClockSnapshot(
                now_utc=None,
                last_tick_utc=self._last_tick_utc,
                tick_age_seconds=None,
                ready=False,
                fresh=False,
                reason=reason or "waiting_for_new_tick",
            )
            return self._snapshot

        elapsed = max(0.0, now_monotonic - self._anchor_monotonic)
        tick_age = (
            max(0.0, now_monotonic - self._last_tick_seen_monotonic)
            if self._last_tick_seen_monotonic is not None
            else None
        )

        # An unavailable or otherwise invalid current poll is never fresh,
        # even when the previous tick is still younger than the age threshold.
        fresh = (
            reason is None
            and tick_age is not None
            and tick_age <= self.max_tick_age_seconds
        )

        self._snapshot = BrokerClockSnapshot(
            now_utc=self._anchor_tick_utc + pd.Timedelta(seconds=elapsed),
            last_tick_utc=self._last_tick_utc,
            tick_age_seconds=tick_age,
            ready=True,
            fresh=fresh,
            reason=None if fresh else (reason or "tick_stale"),
        )
        return self._snapshot

    def prime(self) -> BrokerClockSnapshot:
        """Read a startup baseline; do not yet declare the clock synchronized."""
        now_monotonic = self._monotonic()
        observation = self._read_tick()

        if observation is None:
            self._snapshot = BrokerClockSnapshot(
                None, None, None, False, False, "tick_unavailable_at_startup"
            )
            return self._snapshot

        tick_msc, seconds, wall_time = observation
        fold, _is_fallback_rollback = self._resolve_ambiguous_fold(
            wall_time, now_monotonic
        )
        if self._is_ambiguous_fallback_hour(wall_time) and fold is None:
            return self._wait_for_tick_resolution(
                tick_msc,
                wall_time,
                now_monotonic,
                "ambiguous_broker_time_waiting_for_resolution",
            )

        try:
            tick_utc = self._convert_tick_timestamp(
                seconds, ambiguous_fold=fold
            )
        except ValueError:
            return self._wait_for_tick_resolution(
                tick_msc,
                wall_time,
                now_monotonic,
                "broker_timestamp_conversion_unresolved",
            )

        self._last_tick_msc = tick_msc
        self._last_tick_utc = tick_utc
        self._last_tick_wall_time = wall_time
        self._last_tick_seen_monotonic = now_monotonic
        self._anchor_tick_utc = None
        self._anchor_monotonic = None

        return self._build_snapshot(now_monotonic, "waiting_for_tick_advance")

    def poll(self) -> BrokerClockSnapshot:
        """Refresh from MT5 and return the current broker-time estimate."""
        now_monotonic = self._monotonic()
        observation = self._read_tick()

        if observation is None:
            return self._build_snapshot(now_monotonic, "tick_unavailable")

        tick_msc, seconds, wall_time = observation

        if self._last_tick_msc is None:
            fold, _is_fallback_rollback = self._resolve_ambiguous_fold(
                wall_time, now_monotonic
            )
            if self._is_ambiguous_fallback_hour(wall_time) and fold is None:
                return self._wait_for_tick_resolution(
                    tick_msc,
                    wall_time,
                    now_monotonic,
                    "ambiguous_broker_time_waiting_for_resolution",
                )
            try:
                tick_utc = self._convert_tick_timestamp(
                    seconds, ambiguous_fold=fold
                )
            except ValueError:
                return self._wait_for_tick_resolution(
                    tick_msc,
                    wall_time,
                    now_monotonic,
                    "broker_timestamp_conversion_unresolved",
                )
            self._last_tick_msc = tick_msc
            self._last_tick_utc = tick_utc
            self._last_tick_wall_time = wall_time
            self._last_tick_seen_monotonic = now_monotonic
            return self._build_snapshot(now_monotonic, "waiting_for_tick_advance")

        fold, is_fallback_rollback = self._resolve_ambiguous_fold(
            wall_time, now_monotonic
        )
        is_ambiguous = self._is_ambiguous_fallback_hour(wall_time)

        if tick_msc < self._last_tick_msc and not is_fallback_rollback:
            # An unexpected backward timestamp must never be silently accepted.
            self._last_tick_msc = tick_msc
            self._last_tick_utc = None
            self._last_tick_wall_time = wall_time
            self._last_tick_seen_monotonic = now_monotonic
            self._ambiguous_fallback_date = None
            self._ambiguous_fallback_fold = None
            self._anchor_tick_utc = None
            self._anchor_monotonic = None
            return self._build_snapshot(
                now_monotonic, "broker_tick_timestamp_regressed"
            )

        if is_ambiguous and fold is None:
            if tick_msc > self._last_tick_msc:
                return self._wait_for_tick_resolution(
                    tick_msc,
                    wall_time,
                    now_monotonic,
                    "ambiguous_broker_time_waiting_for_resolution",
                )
            return self._build_snapshot(
                now_monotonic, "ambiguous_broker_time_waiting_for_resolution"
            )

        if tick_msc == self._last_tick_msc:
            return self._build_snapshot(now_monotonic)

        try:
            tick_utc = self._convert_tick_timestamp(
                seconds, ambiguous_fold=fold
            )
        except ValueError:
            return self._wait_for_tick_resolution(
                tick_msc,
                wall_time,
                now_monotonic,
                "broker_timestamp_conversion_unresolved",
            )

        self._last_tick_msc = tick_msc
        self._last_tick_utc = tick_utc
        self._last_tick_wall_time = wall_time
        self._last_tick_seen_monotonic = now_monotonic
        self._anchor_tick_utc = tick_utc
        self._anchor_monotonic = now_monotonic

        return self._build_snapshot(now_monotonic)

    @property
    def snapshot(self) -> BrokerClockSnapshot:
        return self._snapshot

    @property
    def is_fresh(self) -> bool:
        return self._snapshot.ready and self._snapshot.fresh

    def now_utc(self) -> pd.Timestamp:
        if not self._snapshot.ready or self._snapshot.now_utc is None:
            raise RuntimeError(
                "Broker clock is not synchronized: "
                f"{self._snapshot.reason}"
            )
        return self._snapshot.now_utc
