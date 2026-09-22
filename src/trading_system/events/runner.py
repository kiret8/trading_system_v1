from __future__ import annotations

from pathlib import Path
import argparse
import pandas as pd

from .setup_instances import run as run_instances
from .trade_events import build_trade_events


def main() -> None:
    p = argparse.ArgumentParser(description="Run setup-instance and trade-event consolidation.")
    p.add_argument("--input-dir", type=Path, default=Path("data/processed"))
    p.add_argument("--setup-dir", type=Path, default=Path("data/processed/setup_instances"))
    p.add_argument("--event-dir", type=Path, default=Path("data/processed/trade_events"))
    args = p.parse_args()
    args.event_dir.mkdir(parents=True, exist_ok=True)
    for tf in ("M15", "M5"):
        setup_path = run_instances(args.input_dir, args.setup_dir, tf)
        instances = pd.read_parquet(setup_path)
        events = build_trade_events(instances)
        event_path = args.event_dir / f"XAUUSD_{tf}_trade_events.parquet"
        events.to_parquet(event_path, index=False)
        print(f"{tf}: SETUP_INSTANCES={len(instances):,} TRADE_EVENTS={len(events):,}")


if __name__ == "__main__":
    main()
