from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd


TIMEFRAME_NAMES = ("D1", "H4", "H1", "M15", "M5")


@dataclass(frozen=True)
class MarketDataConfig:
    counts: dict[str, int] | None = None
    server_timezone: str = "Europe/Athens"

    def resolved_counts(self) -> dict[str, int]:
        return {
            "D1": 120,
            "H4": 300,
            "H1": 750,
            "M15": 1500,
            "M5": 3000,
            **(self.counts or {}),
        }


class MT5MarketData:
    """Live OHLC adapter. MT5 timestamps are normalized to UTC."""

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

    def fetch(self, timeframe: str, count: int | None = None) -> pd.DataFrame:
        self.ensure_symbol()
        name = str(timeframe).upper()
        if name not in TIMEFRAME_NAMES:
            raise ValueError(f"Unsupported timeframe: {timeframe}")

        tf = getattr(self.mt5, f"TIMEFRAME_{name}")
        n = int(count or self.config.resolved_counts()[name])
        rates = self.mt5.copy_rates_from_pos(self.symbol, tf, 0, n)
        if rates is None:
            raise RuntimeError(
                f"copy_rates_from_pos failed for {self.symbol} {name}: {self.mt5.last_error()}"
            )

        frame = pd.DataFrame(rates)
        if frame.empty:
            raise RuntimeError(f"No market data returned for {self.symbol} {name}")

        # IC Markets exposes bar timestamps in broker server time. The server
        # runs GMT+2/GMT+3, matching Europe/Athens DST rules, so localize the
        # raw epoch as server time first and then convert to canonical UTC.
        server_tz = ZoneInfo(self.config.server_timezone)
        frame["timestamp"] = (
            pd.to_datetime(frame["time"], unit="s")
            .dt.tz_localize(server_tz)
            .dt.tz_convert("UTC")
        )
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
        return (
            pd.Timestamp(pd.to_datetime(value, unit="s"))
            .tz_localize(ZoneInfo(server_timezone))
            .tz_convert("UTC")
        )

    @staticmethod
    def latest_timestamp(frame: pd.DataFrame):
        if frame is None or frame.empty:
            raise ValueError("Cannot read latest timestamp from empty frame")
        return pd.Timestamp(frame["timestamp"].max())
