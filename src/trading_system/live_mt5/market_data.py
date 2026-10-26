from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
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


@dataclass(frozen=True)
class MarketDataConfig:
    counts: dict[str, int] | None = None
    # IC Markets terminal observed timestamps correspond to broker/server
    # local wall-clock time. Normalize them to canonical UTC with this
    # timezone (DST-aware) before strategy evaluation.
    server_timezone: str = "Europe/Athens"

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
        # pd.to_datetime(Series) returns a Series, whose timezone methods live
        # under .dt. Convert to DatetimeIndex so the same vectorized path works
        # for Series, lists, arrays, and other sequence-like inputs.
        naive = pd.DatetimeIndex(pd.to_datetime(values, unit="s"))
        localized = naive.tz_localize(
            self.config.server_timezone,
            ambiguous="infer",
            nonexistent="shift_forward",
        )
        return localized.tz_convert("UTC")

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
        server_timezone: str = "Europe/Athens",
    ) -> pd.Timestamp:
        """Convert an MT5 broker-server epoch timestamp to canonical UTC."""
        naive = pd.Timestamp(pd.to_datetime(value, unit="s"))
        return naive.tz_localize(server_timezone).tz_convert("UTC")

    @staticmethod
    def latest_timestamp(frame: pd.DataFrame):
        if frame is None or frame.empty:
            raise ValueError("Cannot read latest timestamp from empty frame")
        return pd.Timestamp(frame["timestamp"].max())
