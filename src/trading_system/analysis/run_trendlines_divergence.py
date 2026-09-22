from __future__ import annotations

import argparse
from pathlib import Path

from trading_system.analysis.trendlines import run as run_trendlines
from trading_system.analysis.divergence import run as run_divergence


def main() -> None:
    p = argparse.ArgumentParser(description="Build trendline and M15/M5 divergence evidence datasets.")
    p.add_argument("--input-dir", type=Path, default=Path("data/processed"))
    p.add_argument("--trendline-dir", type=Path, default=Path("data/processed/trendlines"))
    p.add_argument("--divergence-dir", type=Path, default=Path("data/processed/divergence"))
    p.add_argument("--min-touches", type=int, default=3)
    args = p.parse_args()
    run_trendlines(args.input_dir, args.trendline_dir, min_touches=args.min_touches)
    run_divergence(args.input_dir, args.divergence_dir)


if __name__ == "__main__":
    main()
