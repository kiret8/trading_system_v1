from __future__ import annotations

from pathlib import Path

import pandas as pd


def main() -> None:
    paths = sorted(Path("data/processed").glob("XAUUSD_*.parquet"))
    if not paths:
        print("No processed parquet files found in data/processed")
        return
    for path in paths:
        df = pd.read_parquet(path)
        if "is_complete" not in df.columns:
            print(f"{path.name}: missing completeness metadata")
            continue
        complete = int(df["is_complete"].sum())
        total = len(df)
        pct = 100.0 * complete / total if total else 0.0
        avg_cov = float(df["completeness"].mean()) if "completeness" in df.columns and total else 0.0
        print(f"{path.name}: {complete:,}/{total:,} complete ({pct:.2f}%), mean_coverage={avg_cov:.4f}")


if __name__ == "__main__":
    main()
