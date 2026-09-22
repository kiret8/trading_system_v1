from __future__ import annotations

import argparse
from pathlib import Path

from trading_system.analysis.market_structure import analyze_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Run market structure for D1, H4 and H1 datasets.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/structure"))
    args = parser.parse_args()

    for tf in ["D1", "H4", "H1"]:
        path = args.input_dir / f"XAUUSD_{tf}.parquet"
        if not path.exists():
            raise FileNotFoundError(path)
        analyze_file(path, args.output_dir)


if __name__ == "__main__":
    main()
