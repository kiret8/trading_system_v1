from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


REQUIRED = ("event_at", "currency", "impact", "scheduled")


def export_news(source: Path, output: Path) -> None:
    df = pd.read_parquet(source).copy()

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {source}: {missing}")

    cols = list(REQUIRED)
    if "published_at" not in df.columns:
        raise ValueError("Source news_events.parquet must contain published_at for causal fallback")
    out = df.loc[:, cols + ["published_at"]].copy()
    out["event_at"] = pd.to_datetime(out["event_at"], utc=True, errors="coerce")
    out["published_at"] = pd.to_datetime(out["published_at"], utc=True, errors="coerce")
    # Match Python replay semantics exactly: use scheduled event_at when present;
    # otherwise use published_at as the causal timestamp fallback.
    out["event_at"] = out["event_at"].where(out["event_at"].notna(), out["published_at"])
    out["currency"] = out["currency"].astype("string").str.strip().str.upper()
    out["impact"] = out["impact"].astype("string").str.strip().str.lower()
    # Normalize both native booleans and string booleans safely. Plain
    # astype(bool) would incorrectly treat the string "False" as True.
    def as_bool(value) -> bool:
        if pd.isna(value):
            return False
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in {"1", "true", "yes", "y"}
    out["scheduled"] = out["scheduled"].map(as_bool)

    # Preserve every source event row. Do not deduplicate here: multiple
    # calendar records at the same timestamp are distinct source events and
    # must remain available for exact historical parity.
    out = (
        out.dropna(subset=["event_at"])
        .sort_values(["event_at", "currency", "impact"])
        .reset_index(drop=True)
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    # Format is deliberately simple because the native MQL5 parser expects UTC
    # timestamps without a timezone suffix other than optional trailing Z.
    out["event_at"] = out["event_at"].dt.strftime("%Y-%m-%d %H:%M:%SZ")
    out = out.loc[:, list(REQUIRED)]
    out.to_csv(output, index=False, encoding="utf-8", lineterminator="\n")

    usd_hi = (
        (out["currency"] == "USD")
        & (out["impact"] == "high")
        & (out["scheduled"].astype(str).str.lower().isin({"true", "1"}))
    )
    print(f"SOURCE_ROWS={len(df):,}")
    print(f"EXPORT_ROWS={len(out):,}")
    print(f"SCHEDULED_USD_HIGH={int(usd_hi.sum()):,}")
    print(f"OUTPUT={output.resolve()}")


def main() -> None:
    p = argparse.ArgumentParser(description="Export V33.20 historical news for the native MT5 EA.")
    p.add_argument(
        "--source",
        type=Path,
        default=Path("data/processed/fundamental/news_events.parquet"),
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("mt5/V33_20_EA/news_events.csv"),
    )
    args = p.parse_args()
    export_news(args.source, args.output)


if __name__ == "__main__":
    main()
