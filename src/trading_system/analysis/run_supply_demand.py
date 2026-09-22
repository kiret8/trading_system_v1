from __future__ import annotations
import argparse
from pathlib import Path
from .supply_demand import analyze_file

def main() -> None:
    parser = argparse.ArgumentParser(description="Run causal supply/demand analysis across selected timeframes.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/supply_demand"))
    parser.add_argument("--timeframes", nargs="+", default=["D1", "H4", "H1", "M15", "M5"])
    args = parser.parse_args()
    for tf in args.timeframes:
        path = args.input_dir / f"XAUUSD_{tf}.parquet"
        if path.exists():
            analyze_file(path, args.output_dir)
        else:
            print(f"SKIP {tf}: {path} not found")

if __name__ == "__main__":
    main()
