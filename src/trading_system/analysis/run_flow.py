from __future__ import annotations

import argparse
from pathlib import Path

from .market_profile import analyze_file as analyze_market_profile
from .volume import analyze_file as analyze_volume


TIMEFRAMES = ("D1", "H4", "H1", "M15", "M5")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run volume and prior-session market-profile features.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--volume-dir", type=Path, default=Path("data/processed/volume"))
    parser.add_argument("--market-profile-dir", type=Path, default=Path("data/processed/market_profile"))
    parser.add_argument("--price-step", type=float, default=0.01)
    args = parser.parse_args()
    for tf in TIMEFRAMES:
        path = args.input_dir / f"XAUUSD_{tf}.parquet"
        if not path.exists():
            print(f"{tf}: SKIP (missing {path})")
            continue
        analyze_volume(path, args.volume_dir)
        analyze_market_profile(path, args.market_profile_dir, args.price_step)


if __name__ == "__main__":
    main()
