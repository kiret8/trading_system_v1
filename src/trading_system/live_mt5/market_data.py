from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dateutil import tz
from dateutil.relativedelta import SU, relativedelta
import pandas as pd


TIMEFRAME_NAMES = ("D1", "H4", "H1", "M15", "M5")

# Preserve the historical rolling windows used by the existing replay scripts.
DEFAULT_COUNTS = {
    "D1": 120,
    "H4": 300,
    "H1": 750,
    "M15": 1500,
    "M5": 3000,
}

# The two-strategy demo runner needs 200+ D1 bars for EMA200 and M1 bars
# to manage its server-side trailing stop.
DEFAULT_LIVE_COUNTS = {
    "D1": 260,
    "H4": 300,
    "H1": 750,
    "M15": 1500,
    "M5": 3000,
    "M1": 5000,
}

ICMARKETS_TIMEZONE_NAME = "ICMarkets"
MT5_TIMESTAMP_MODE_UTC_EPOCH = "utc_epoch"
MT5_TIMESTAMP_MODE_BROKER_WALL_CLOCK = "broker_wall_clock"
SUPPORTED_MT5_TIMESTAMP_MODES = frozenset({
    MT5_TIMESTAMP_MODE_UTC_EPOCH,
    MT5_TIMESTAMP_MODE_BROKER_WALL_CLOCK,
})


def validate_timestamp_mode(timestamp_mode: str) -> str:
    """Validate how numeric MT5 timestamps are interpreted."""
    if not isinstance(timestamp_mode, str) or not timestamp_mode.strip():
        raise ValueError(
            "timestamp_mode must be 'utc_epoch' or 'broker_wall_clock'."
        )
    normalized = timestamp_mode.strip().casefold()
    if normalized not in SUPPORTED_MT5_TIMESTAMP_MODES:
        allowed = ", ".join(sorted(SUPPORTED_MT5_TIMESTAMP_MODES))
        raise ValueError(
            f"Unknown MT5 timestamp mode {timestamp_mode!r}; expected one of: {allowed}."
        )
    return normalized


def validate_server_timezone(server_timezone: str) -> str:
    """Validate the explicit broker server-time profile.

    ICMarkets is a narrowly scoped legacy/vendor profile. Other profiles must
    be valid IANA timezone identifiers (for example, Europe/Athens).
    """
    if not isinstance(server_timezone, str) or not server_timezone.strip():
        raise ValueError("server_timezone must be a non-empty IANA name or 'ICMarkets'.")
    normalized = server_timezone.strip()
    if normalized.casefold() == ICMARKETS_TIMEZONE_NAME.casefold():
        return ICMARKETS_TIMEZONE_NAME
    try:
        ZoneInfo(normalized)
    except (ZoneInfoNotFoundError, ValueError, TypeError) as exc:
        raise ValueError(
            f"Unknown broker server timezone {normalized!r}; use an IANA timezone "
            "such as 'Europe/Athens' or the explicit 'ICMarkets' profile."
        ) from exc
    return normalized


def _localize_iana_wall_times(
    naive: pd.DatetimeIndex,
    server_timezone: str,
    *,
    ambiguous: str | bool,
) -> pd.DatetimeIndex:
    """Localize broker wall-clock values without shifting nonexistent times."""
    profile = validate_server_timezone(server_timezone)
    if profile.casefold() == ICMARKETS_TIMEZONE_NAME.casefold():
        raise ValueError("ICMarkets timestamps must use the dedicated broker converter.")
    try:
        return naive.tz_localize(
            profile,
            ambiguous=ambiguous,
            nonexistent="raise",
        ).tz_convert("UTC")
    except Exception as exc:
        raise ValueError(
            f"Cannot safely normalize broker wall-clock timestamps for "
            f"{profile!r}: {exc}. Ambiguous fall-back data must include enough "
            "ordered bars to infer the DST fold; nonexistent spring-forward "
            "times cannot be normalized."
        ) from exc


# IC Markets server time uses GMT+2 in standard time and GMT+3 during its
# broker DST season. Its DST dates follow the second Sunday in March through
# the first Sunday in November, not the Europe/Athens DST transition dates.
_ICMARKETS_SERVER_TZ = tz.tzrange(
    "ICMarketsStandard",
    timedelta(hours=2),
    "ICMarketsDST",
    timedelta(hours=3),
    start=relativedelta(month=3, day=1, weekday=SU(2), hours=2),
    end=relativedelta(month=11, day=1, weekday=SU(1), hours=2),
)


def _first_sunday_in_november(year: int) -> date:
    first = date(year, 11, 1)
    return first + timedelta(days=(6 - first.weekday()) % 7)


def _icmarkets_server_times_to_utc(
    naive: pd.DatetimeIndex,
) -> pd.DatetimeIndex:
    """Normalize observed IC Markets server-wall-clock timestamps to UTC.

    The terminal's time field has been observed to contain broker wall-clock
    values encoded as epoch seconds. The custom tzrange follows IC Markets'
    GMT+2/GMT+3 DST schedule, which differs from the European timezone calendar.
    Repeated fall-back-hour timestamps are resolved by detecting the clock's
    backward step in the ordered broker bars; ambiguous isolated samples fail
    closed rather than silently shifting bars by an hour.
    """
    values = list(naive.to_pydatetime())
    rollback_days: set[date] = set()
    previous: datetime | None = None
    for value in values:
        if (
            previous is not None
            and value < previous
            and value.date() == previous.date()
            and value.date() == _first_sunday_in_november(value.year)
        ):
            rollback_days.add(value.date())
        previous = value

    utc_values: list[datetime] = []
    previous = None
    after_rollback: set[date] = set()
    for value in values:
        start_sunday = date(value.year, 3, 1)
        start_sunday += timedelta(days=(6 - start_sunday.weekday()) % 7 + 7)
        if value.date() == start_sunday and value.hour == 2:
            raise ValueError(
                "Ambiguous/nonexistent IC Markets server time during the spring DST transition; "
                "refusing to normalize this bar timestamp."
            )

        fallback_day = _first_sunday_in_november(value.year)
        if (
            previous is not None
            and value < previous
            and value.date() == previous.date()
            and value.date() == fallback_day
        ):
            after_rollback.add(value.date())

        if value.date() == fallback_day and value.hour == 2:
            if value.date() not in rollback_days:
                raise ValueError(
                    "Ambiguous IC Markets server time in the fall DST hour; "
                    "fetch a bar window spanning the clock rollback and retry."
                )
            fold = 1 if value.date() in after_rollback else 0
        else:
            fold = 0

        aware = value.replace(tzinfo=_ICMARKETS_SERVER_TZ, fold=fold)
        utc_values.append(aware.astimezone(timezone.utc))
        previous = value

    return pd.DatetimeIndex(utc_values)


@dataclass(frozen=True)
class MarketDataConfig:
    counts: dict[str, int] | None = None
    # Used only when timestamp_mode is broker_wall_clock.
    server_timezone: str = ICMARKETS_TIMEZONE_NAME
    # Preserve the established IC Markets behavior unless a broker has been
    # independently validated as returning true UTC epoch timestamps.
    timestamp_mode: str = MT5_TIMESTAMP_MODE_BROKER_WALL_CLOCK

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "timestamp_mode", validate_timestamp_mode(self.timestamp_mode)
        )
        object.__setattr__(
            self, "server_timezone", validate_server_timezone(self.server_timezone)
        )

    def resolved_counts(self) -> dict[str, int]:
        return {
            **DEFAULT_COUNTS,
            **(self.counts or {}),
        }


class MT5MarketData:
    """Live OHLC adapter. MT5 broker-server timestamps are normalized to UTC."""

    def __init__(
        self,
        mt5: Any,
        *,
        symbol: str = "XAUUSD",
        config: MarketDataConfig | None = None,
    ) -> None:
        self.mt5 = mt5
        self.symbol = symbol
        self.config = config or MarketDataConfig()

    def ensure_symbol(self) -> Any:
        info = self.mt5.symbol_info(self.symbol)
        if info is None:
            raise RuntimeError(f"MT5 symbol not found: {self.symbol}")
        if not bool(getattr(info, "visible", True)):
            if not self.mt5.symbol_select(self.symbol, True):
                raise RuntimeError(
                    f"Unable to select symbol {self.symbol}: {self.mt5.last_error()}"
                )
            info = self.mt5.symbol_info(self.symbol)
        if info is None:
            raise RuntimeError(f"Symbol info unavailable after selection: {self.symbol}")
        return info

    def _server_epoch_to_utc(self, values: Any) -> pd.DatetimeIndex:
        if self.config.timestamp_mode == MT5_TIMESTAMP_MODE_UTC_EPOCH:
            return pd.DatetimeIndex(pd.to_datetime(values, unit="s", utc=True))

        # In broker_wall_clock mode, the numeric epoch decodes to naive broker
        # clock fields. Apply the separately configured broker timezone/DST rule.
        naive = pd.DatetimeIndex(pd.to_datetime(values, unit="s"))
        if self.config.server_timezone.casefold() == ICMARKETS_TIMEZONE_NAME.casefold():
            return _icmarkets_server_times_to_utc(naive)
        return _localize_iana_wall_times(
            naive,
            self.config.server_timezone,
            ambiguous="infer",
        )

    def fetch(self, timeframe: str, count: int | None = None) -> pd.DataFrame:
        self.ensure_symbol()
        name = str(timeframe).upper()
        if name not in (*TIMEFRAME_NAMES, "M1"):
            raise ValueError(f"Unsupported timeframe: {timeframe}")

        tf = getattr(self.mt5, f"TIMEFRAME_{name}")
        if count is not None:
            n = int(count)
        else:
            resolved = self.config.resolved_counts()
            n = int(resolved.get(name, 5000 if name == "M1" else 0))
            if n <= 0:
                raise ValueError(f"No default bar count configured for timeframe: {name}")
        rates = self.mt5.copy_rates_from_pos(self.symbol, tf, 0, n)
        if rates is None:
            raise RuntimeError(
                f"copy_rates_from_pos failed for {self.symbol} {name}: {self.mt5.last_error()}"
            )

        frame = pd.DataFrame(rates)
        if frame.empty:
            raise RuntimeError(f"No market data returned for {self.symbol} {name}")

        # The connected IC Markets terminal returns broker-server wall-clock
        # epoch values. Treat the decoded clock as server local time, then
        # convert to canonical UTC. This is required for live causal windows.
        frame["timestamp"] = self._server_epoch_to_utc(frame["time"])
        frame = (
            frame.drop(columns=["time"], errors="ignore")
            .sort_values("timestamp")
            .drop_duplicates("timestamp", keep="last")
            .reset_index(drop=True)
        )

        # Position 0 is the currently forming bar. The repository's causal
        # analysis layers already understand the is_complete convention.
        frame["is_complete"] = True
        frame.loc[frame.index[-1], "is_complete"] = False
        return frame

    def fetch_range(
        self,
        timeframe: str,
        start_utc: datetime,
        end_utc: datetime,
    ) -> pd.DataFrame:
        """Fetch a historical MT5 range and normalize broker-server timestamps to UTC."""
        self.ensure_symbol()
        name = str(timeframe).upper()
        timeframe_map = {
            "M1": "TIMEFRAME_M1",
            "M5": "TIMEFRAME_M5",
            "M15": "TIMEFRAME_M15",
            "H1": "TIMEFRAME_H1",
            "H4": "TIMEFRAME_H4",
            "D1": "TIMEFRAME_D1",
        }
        if name not in timeframe_map:
            raise ValueError(f"Unsupported timeframe: {timeframe}")
        if start_utc.tzinfo is None or end_utc.tzinfo is None:
            raise ValueError("start_utc and end_utc must be timezone-aware")
        start = start_utc.astimezone(timezone.utc)
        end = end_utc.astimezone(timezone.utc)
        if start >= end:
            raise ValueError("start_utc must be before end_utc")

        tf = getattr(self.mt5, timeframe_map[name])
        rates = self.mt5.copy_rates_range(self.symbol, tf, start, end)
        if rates is None:
            raise RuntimeError(
                f"copy_rates_range failed for {self.symbol} {name}: {self.mt5.last_error()}"
            )
        frame = pd.DataFrame(rates)
        if frame.empty:
            return frame

        frame["timestamp"] = self._server_epoch_to_utc(frame["time"])
        frame = (
            frame.drop(columns=["time"], errors="ignore")
            .sort_values("timestamp")
            .drop_duplicates("timestamp", keep="last")
            .reset_index(drop=True)
        )
        return frame

    def fetch_completed(self, timeframe: str, count: int | None = None) -> pd.DataFrame:
        frame = self.fetch(timeframe, count)
        return frame[frame["is_complete"].fillna(False)].copy().reset_index(drop=True)

    def fetch_all(self) -> dict[str, pd.DataFrame]:
        return {tf: self.fetch_completed(tf) for tf in TIMEFRAME_NAMES}

    @staticmethod
    def mt5_time_to_utc(
        value: int | float,
        server_timezone: str = ICMARKETS_TIMEZONE_NAME,
        timestamp_mode: str = MT5_TIMESTAMP_MODE_BROKER_WALL_CLOCK,
    ) -> pd.Timestamp:
        """Convert an MT5 numeric timestamp to canonical, timezone-aware UTC."""
        mode = validate_timestamp_mode(timestamp_mode)
        if mode == MT5_TIMESTAMP_MODE_UTC_EPOCH:
            return pd.Timestamp(pd.to_datetime(value, unit="s", utc=True))

        profile = validate_server_timezone(server_timezone)
        naive = pd.DatetimeIndex([pd.Timestamp(pd.to_datetime(value, unit="s"))])
        if profile.casefold() == ICMARKETS_TIMEZONE_NAME.casefold():
            return _icmarkets_server_times_to_utc(naive)[0]
        localized = _localize_iana_wall_times(
            naive,
            profile,
            ambiguous="raise",
        )
        return localized[0]

    @staticmethod
    def ambiguous_utc_candidates(
        value: Any,
        server_timezone: str,
    ) -> tuple[pd.Timestamp, pd.Timestamp] | None:
        """Return the two possible UTC instants for an ambiguous IANA wall time."""
        profile = validate_server_timezone(server_timezone)
        if profile.casefold() == ICMARKETS_TIMEZONE_NAME.casefold():
            return None
        naive = pd.DatetimeIndex([pd.Timestamp(value)])
        try:
            first = _localize_iana_wall_times(
                naive, profile, ambiguous=True
            )[0]
            second = _localize_iana_wall_times(
                naive, profile, ambiguous=False
            )[0]
        except ValueError:
            # Nonexistent spring-forward values are rejected by the real
            # conversion path; they are not treated as ambiguous fall-back time.
            return None
        if first == second:
            return None
        return first, second

    @staticmethod
    def latest_timestamp(frame: pd.DataFrame):
        if frame is None or frame.empty:
            raise ValueError("Cannot read latest timestamp from empty frame")
        return pd.Timestamp(frame["timestamp"].max())
