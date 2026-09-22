from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from .ticks import MT5TickClient


def _parse_utc(text: str) -> datetime:
    x = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if x.tzinfo is None:
        x = x.replace(tzinfo=timezone.utc)
    return x.astimezone(timezone.utc)


def download_ticks(symbol: str, start: datetime, end: datetime, output: Path, chunk_days: int = 1) -> int:
    frames: list[pd.DataFrame] = []
    cursor = start.astimezone(timezone.utc)
    end = end.astimezone(timezone.utc)
    with MT5TickClient() as client:
        print("CONNECTED: True")
        count = 0
        while cursor < end:
            chunk_end = min(cursor + timedelta(days=chunk_days), end)
            count += 1
            frame = client.ticks_range(symbol, cursor, chunk_end, all_ticks=True)
            print(f"CHUNK {count}: {cursor.isoformat()} -> {chunk_end.isoformat()} ({len(frame):,} ticks)")
            if not frame.empty:
                frames.append(frame)
            cursor = chunk_end
    if not frames:
        raise RuntimeError("No ticks returned. Check MT5 symbol/tick history availability.")
    out = pd.concat(frames, ignore_index=True)
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True, errors="raise")
    out = out.sort_values("timestamp").drop_duplicates().reset_index(drop=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(output, index=False)
    verified = ((out["flags"].astype(int) & 32) != 0) ^ ((out["flags"].astype(int) & 64) != 0)
    print(f"TICKS: {len(out):,}")
    print(f"VERIFIED_FLOW_TICKS: {int(verified.sum()):,} ({verified.mean()*100:.2f}%)")
    print(f"FIRST: {out['timestamp'].iloc[0].isoformat()}")
    print(f"LAST:  {out['timestamp'].iloc[-1].isoformat()}")
    print(f"OUTPUT: {output.resolve()}")
    return len(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download MT5 historical ticks for CVD research.")
    parser.add_argument("--symbol", default="XAUUSD")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end")
    parser.add_argument("--days", type=int)
    parser.add_argument("--chunk-days", type=int, default=1)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    end = _parse_utc(args.end) if args.end else datetime.now(timezone.utc)
    if args.days is not None:
        start = end - timedelta(days=args.days)
    else:
        start = _parse_utc(args.start)
    out = Path(args.output) if args.output else Path("data/raw") / f"{args.symbol}_ticks.parquet"
    download_ticks(args.symbol, start, end, out, args.chunk_days)


if __name__ == "__main__":
    main()
