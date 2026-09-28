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

    out = df.loc[:, list(REQUIRED)].copy()
    out["event_at"] = pd.to_datetime(out["event_at"], utc=True, errors="coerce")
    out["currency"] = out["currency"].astype("string").str.strip().str.upper()
    out["impact"] = out["impact"].astype("string").str.strip().str.lower()
    out["scheduled"] = out["scheduled"].fillna(False).astype(bool)

    # The native EA consumes only scheduled USD high-impact events as hard gates,
    # but we intentionally export the complete historical calendar so the file
    # remains a faithful source and future context logic can reuse it.
    out = (
        out.dropna(subset=["event_at"])
        .sort_values(["event_at", "currency", "impact"])
        .drop_duplicates(["event_at", "currency", "impact", "scheduled"], keep="first")
        .reset_index(drop=True)
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    # Format is deliberately simple because the native MQL5 parser expects UTC
    # timestamps without a timezone suffix other than optional trailing Z.
    out["event_at"] = out["event_at"].dt.strftime("%Y-%m-%d %H:%M:%SZ")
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
