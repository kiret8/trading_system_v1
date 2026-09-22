from datetime import datetime, timezone

import pandas as pd

from trading_system.data.models import DownloadRequest, SymbolSpec


def test_download_request_accepts_utc_datetime() -> None:
    request = DownloadRequest(
        symbol="XAUUSD",
        timeframe="M1",
        start_utc=datetime(2026, 1, 1, tzinfo=timezone.utc),
        end_utc=datetime(2026, 1, 2, tzinfo=timezone.utc),
        output_path="data/raw/XAUUSD_M1.parquet",
    )
    assert request.symbol == "XAUUSD"
    assert request.timeframe == "M1"


def test_symbol_spec_is_symbol_specific() -> None:
    spec = SymbolSpec(
        symbol="XAUUSD",
        digits=2,
        point=0.01,
        tick_size=0.01,
        tick_value=1.0,
        contract_size=100.0,
        volume_min=0.01,
        volume_max=100.0,
        volume_step=0.01,
        currency_base="XAU",
        currency_profit="USD",
        currency_margin="USD",
    )
    assert spec.tick_size > 0
    assert spec.contract_size > 0
