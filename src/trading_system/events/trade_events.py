from __future__ import annotations

from pathlib import Path
import argparse
import pandas as pd


def build_trade_events(instances: pd.DataFrame) -> pd.DataFrame:
    if instances.empty:
        return pd.DataFrame(columns=[
            "trade_event_id", "setup_instance_id", "strategy_id", "direction", "timeframe",
            "event_timestamp", "event_type"
        ])
    x = instances.copy()
    x["event_timestamp"] = pd.to_datetime(x["trigger_timestamp"], utc=True, errors="raise")
    x = x.sort_values(["event_timestamp", "strategy_id", "direction"]).reset_index(drop=True)
    # This remains an event representation only; it does not enter a position or assign PnL.
    out = x[["setup_instance_id", "strategy_id", "direction", "timeframe", "event_timestamp"]].copy()
    out.insert(0, "trade_event_id", out["setup_instance_id"].astype(str).map(lambda v: f"EVENT:{v}"))
    out["event_type"] = "SETUP_TRIGGER"
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Create research-only setup trigger events from unique setup instances.")
    p.add_argument("--input-dir", type=Path, default=Path("data/processed/setup_instances"))
    p.add_argument("--output-dir", type=Path, default=Path("data/processed/trade_events"))
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for tf in ("M15", "M5"):
        src = args.input_dir / f"XAUUSD_{tf}_setup_instances.parquet"
        if not src.exists():
            print(f"{tf}: SKIP (missing {src})")
            continue
        out = build_trade_events(pd.read_parquet(src))
        dest = args.output_dir / f"XAUUSD_{tf}_trade_events.parquet"
        out.to_parquet(dest, index=False)
        print(f"{tf}: TRADE_EVENTS={len(out):,} -> {dest.resolve()}")


if __name__ == "__main__":
    main()
