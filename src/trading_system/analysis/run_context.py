from __future__ import annotations

import argparse
from pathlib import Path
from .price_action import analyze_file as analyze_price_action
from .smc import analyze_file as analyze_smc


def main() -> None:
    parser = argparse.ArgumentParser(description="Run causal SMC and price-action analysis for selected timeframes.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--timeframes", nargs="+", default=["H4", "H1", "M15", "M5"])
    args = parser.parse_args()

    for tf in args.timeframes:
        path = args.input_dir / f"XAUUSD_{tf}.parquet"
        if not path.exists():
            print(f"SKIP {tf}: {path} not found")
            continue
        swings = args.input_dir / "structure" / f"XAUUSD_{tf}_swings.parquet"
        analyze_smc(path, args.output_dir / "smc", swings if swings.exists() else None)
        analyze_price_action(path, args.output_dir / "price_action")


if __name__ == "__main__":
    main()
