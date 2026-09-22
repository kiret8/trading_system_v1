from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd

from .models import SymbolSpec


_TIMEFRAME_MAP = {
    "M1": "TIMEFRAME_M1",
    "M5": "TIMEFRAME_M5",
    "M15": "TIMEFRAME_M15",
    "H1": "TIMEFRAME_H1",
    "H4": "TIMEFRAME_H4",
    "D1": "TIMEFRAME_D1",
}


class MT5Client:
    """Small, testable wrapper around the MetaTrader5 Python API."""

    def __init__(self) -> None:
        self.mt5: Any | None = None

    def initialize(self) -> None:
        try:
            import MetaTrader5 as mt5
        except ImportError as exc:  # pragma: no cover - environment dependent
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

    def __enter__(self) -> "MT5Client":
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
        if not info.visible:
            if not self.mt5.symbol_select(symbol, True):
                raise RuntimeError(f"Could not select symbol in Market Watch: {symbol}")

    def symbol_spec(self, symbol: str) -> SymbolSpec:
        if self.mt5 is None:
            raise RuntimeError("MT5 is not initialized")
        self.ensure_symbol(symbol)
        info = self.mt5.symbol_info(symbol)
        assert info is not None
        return SymbolSpec(
            symbol=info.name,
            digits=int(info.digits),
            point=float(info.point),
            tick_size=float(info.trade_tick_size),
            tick_value=float(info.trade_tick_value),
            contract_size=float(info.trade_contract_size),
            volume_min=float(info.volume_min),
            volume_max=float(info.volume_max),
            volume_step=float(info.volume_step),
            currency_base=str(info.currency_base),
            currency_profit=str(info.currency_profit),
            currency_margin=str(info.currency_margin),
        )

    def rates_range(
        self, symbol: str, timeframe: str, start_utc: datetime, end_utc: datetime
    ) -> pd.DataFrame:
        if self.mt5 is None:
            raise RuntimeError("MT5 is not initialized")
        if timeframe not in _TIMEFRAME_MAP:
            raise ValueError(f"Unsupported timeframe: {timeframe}")
        if start_utc.tzinfo is None or end_utc.tzinfo is None:
            raise ValueError("start_utc and end_utc must be timezone-aware")
        if start_utc >= end_utc:
            raise ValueError("start_utc must be before end_utc")

        start_utc = start_utc.astimezone(timezone.utc)
        end_utc = end_utc.astimezone(timezone.utc)
        self.ensure_symbol(symbol)
        mt5_timeframe = getattr(self.mt5, _TIMEFRAME_MAP[timeframe])
        rates = self.mt5.copy_rates_range(symbol, mt5_timeframe, start_utc, end_utc)
        if rates is None:
            raise RuntimeError(
                f"MT5 rates request failed for {symbol} {timeframe}: {self.mt5.last_error()}"
            )
        df = pd.DataFrame(rates)
        if df.empty:
            return df

        df["timestamp"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df = df.drop(columns=["time"])
        df = df[
            [
                "timestamp",
                "open",
                "high",
                "low",
                "close",
                "tick_volume",
                "spread",
                "real_volume",
            ]
        ].sort_values("timestamp")
        df = df.drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
        return df
