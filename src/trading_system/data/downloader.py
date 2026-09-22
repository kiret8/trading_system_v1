from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from .mt5_client import MT5Client


def _parse_utc(text: str) -> datetime:
    value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _download_in_chunks(
    client: MT5Client,
    symbol: str,
    timeframe: str,
    start_utc: datetime,
    end_utc: datetime,
    chunk_days: int,
) -> pd.DataFrame:
    if chunk_days <= 0:
        raise ValueError("chunk_days must be positive")

    frames: list[pd.DataFrame] = []
    cursor = start_utc
    chunk_delta = timedelta(days=chunk_days)
    chunk_number = 0

    while cursor < end_utc:
        chunk_end = min(cursor + chunk_delta, end_utc)
        chunk_number += 1
        frame = client.rates_range(symbol, timeframe, cursor, chunk_end)
        print(
            f"CHUNK {chunk_number}: {cursor.isoformat()} -> {chunk_end.isoformat()} "
            f"({len(frame):,} rows)"
        )
        if not frame.empty:
            frames.append(frame)
        cursor = chunk_end

    if not frames:
        return pd.DataFrame()

    result = pd.concat(frames, ignore_index=True)
    result["timestamp"] = pd.to_datetime(result["timestamp"], utc=True, errors="raise")
    result = (
        result.sort_values("timestamp")
        .drop_duplicates(subset=["timestamp"], keep="last")
        .reset_index(drop=True)
    )
    return result


def download_to_parquet(
    symbol: str,
    timeframe: str,
    start_utc: datetime,
    end_utc: datetime,
    output: Path,
    chunk_days: int = 30,
) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    with MT5Client() as client:
        spec = client.symbol_spec(symbol)
        print("CONNECTED: True")
        print(f"SYMBOL: {spec.symbol}")
        print(
            f"SPEC: digits={spec.digits}, point={spec.point}, tick_size={spec.tick_size}, "
            f"tick_value={spec.tick_value}, contract_size={spec.contract_size}, "
            f"volume=[{spec.volume_min}, {spec.volume_max}, step={spec.volume_step}]"
        )
        df = _download_in_chunks(
            client, symbol, timeframe, start_utc, end_utc, chunk_days=chunk_days
        )

    if df.empty:
        raise RuntimeError("No historical bars were returned. Check the symbol/history availability in MT5.")

    df.to_parquet(output, index=False)
    print(f"ROWS: {len(df):,}")
    print(f"FIRST: {df['timestamp'].iloc[0].isoformat()}")
    print(f"LAST:  {df['timestamp'].iloc[-1].isoformat()}")
    print(f"OUTPUT: {output.resolve()}")
    return len(df)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download historical bars from the connected MT5 terminal in bounded chunks."
    )
    parser.add_argument("--symbol", default="XAUUSD")
    parser.add_argument("--timeframe", default="M1", choices=["M1", "M5", "M15", "H1", "H4", "D1"])
    parser.add_argument("--start", required=False, help="UTC ISO timestamp, e.g. 2026-09-01T00:00:00Z")
    parser.add_argument("--end", required=False, help="UTC ISO timestamp; defaults to now")
    parser.add_argument("--days", type=int, help="Alternative to --start/--end: download the last N days")
    parser.add_argument("--chunk-days", type=int, default=30, help="Maximum number of calendar days per MT5 request")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if args.chunk_days <= 0:
        parser.error("--chunk-days must be positive")

    end = _parse_utc(args.end) if args.end else datetime.now(timezone.utc)
    if args.days is not None:
        if args.days <= 0:
            raise ValueError("--days must be positive")
        start = end - timedelta(days=args.days)
    elif args.start:
        start = _parse_utc(args.start)
    else:
        parser.error("Provide --start or --days")

    output = Path(args.output) if args.output else Path("data/raw") / f"{args.symbol}_{args.timeframe}.parquet"
    download_to_parquet(
        args.symbol, args.timeframe, start, end, output, chunk_days=args.chunk_days
    )


if __name__ == "__main__":
    main()
