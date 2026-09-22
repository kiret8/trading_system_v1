from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd


class MT5TickClient:
    """Small wrapper for MT5 historical tick retrieval."""

    def __init__(self) -> None:
        self.mt5: Any | None = None

    def initialize(self) -> None:
        try:
            import MetaTrader5 as mt5
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "MetaTrader5 package is not installed. Run: pip install MetaTrader5"
            ) from exc
        self.mt5 = mt5
        if not mt5.initialize():
            raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")

    def shutdown(self) -> None:
        if self.mt5 is not None:
            self.mt5.shutdown()
            self.mt5 = None

    def __enter__(self) -> "MT5TickClient":
        self.initialize()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.shutdown()

    def ensure_symbol(self, symbol: str) -> None:
        if self.mt5 is None:
            raise RuntimeError("MT5 is not initialized")
        info = self.mt5.symbol_info(symbol)
        if info is None:
            raise ValueError(f"Symbol not found in MT5: {symbol}")
        if not info.visible and not self.mt5.symbol_select(symbol, True):
            raise RuntimeError(f"Could not select symbol in Market Watch: {symbol}")

    def ticks_range(
        self,
        symbol: str,
        start_utc: datetime,
        end_utc: datetime,
        all_ticks: bool = True,
    ) -> pd.DataFrame:
        if self.mt5 is None:
            raise RuntimeError("MT5 is not initialized")
        if start_utc.tzinfo is None or end_utc.tzinfo is None:
            raise ValueError("start_utc and end_utc must be timezone-aware")
        if start_utc >= end_utc:
            raise ValueError("start_utc must be before end_utc")
        start_utc = start_utc.astimezone(timezone.utc)
        end_utc = end_utc.astimezone(timezone.utc)
        self.ensure_symbol(symbol)
        flags = self.mt5.COPY_TICKS_ALL if all_ticks else self.mt5.COPY_TICKS_TRADE
        ticks = self.mt5.copy_ticks_range(symbol, start_utc, end_utc, flags)
        if ticks is None:
            raise RuntimeError(
                f"MT5 tick request failed for {symbol}: {self.mt5.last_error()}"
            )
        df = pd.DataFrame(ticks)
        if df.empty:
            return df
        time_source = "time_msc" if "time_msc" in df.columns else "time"
        unit = "ms" if time_source == "time_msc" else "s"
        df["timestamp"] = pd.to_datetime(df[time_source], unit=unit, utc=True)
        keep = [
            c for c in
            ["timestamp", "bid", "ask", "last", "volume", "flags", "volume_real"]
            if c in df.columns
        ]
        return (
            df[keep]
            .sort_values("timestamp")
            .drop_duplicates(subset=["timestamp", "flags", "last", "volume_real"], keep="last")
            .reset_index(drop=True)
        )
