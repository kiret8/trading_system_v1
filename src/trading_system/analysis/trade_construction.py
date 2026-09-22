from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from trading_system.trade.construction import build_trade_frame


def main() -> None:
    p = argparse.ArgumentParser(description="Research-only trade geometry from unique setup events; no order execution.")
    p.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    p.add_argument("--output-dir", type=Path, default=Path("data/processed/trade_plans"))
    p.add_argument("--target-r", type=float, default=2.0)
    p.add_argument("--risk-fraction", type=float, default=0.01)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for tf in ("M15", "M5"):
        bars_path = args.processed_dir / f"XAUUSD_{tf}.parquet"
        events_path = args.processed_dir / "trade_events" / f"XAUUSD_{tf}_trade_events.parquet"
        if not bars_path.exists() or not events_path.exists():
            print(f"{tf}: SKIP (missing bars/events)")
            continue
        bars = pd.read_parquet(bars_path)
        events = pd.read_parquet(events_path)
        out = build_trade_frame(bars, events, target_r=args.target_r, risk_fraction=args.risk_fraction)
        dest = args.output_dir / f"XAUUSD_{tf}_trade_plans.parquet"
        out.to_parquet(dest, index=False)
        print(f"{tf}: TRADE_PLANS={len(out):,} -> {dest.resolve()}")


if __name__ == "__main__":
    main()
