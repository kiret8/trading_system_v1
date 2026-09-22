from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class SymbolSpec:
    symbol: str
    digits: int
    point: float
    tick_size: float
    tick_value: float
    contract_size: float
    volume_min: float
    volume_max: float
    volume_step: float
    currency_base: str
    currency_profit: str
    currency_margin: str


@dataclass(frozen=True)
class DownloadRequest:
    symbol: str
    timeframe: str
    start_utc: datetime
    end_utc: datetime
    output_path: str
