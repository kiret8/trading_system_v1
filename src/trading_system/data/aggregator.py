from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

TIMEFRAME_RULES = {
    "M5": "5min",
    "M15": "15min",
    "H1": "1h",
    "H4": "4h",
    "D1": "1D",
}

EXPECTED_RATIO_THRESHOLD = 0.95


def _bucket_key(index: pd.DatetimeIndex, timeframe: str) -> pd.Series:
    if timeframe == "D1":
        return pd.Series(index.dayofweek, index=index, dtype="int64")

    minutes = index.hour * 60 + index.minute
    if timeframe == "M5":
        slot = minutes // 5
    elif timeframe == "M15":
        slot = minutes // 15
    elif timeframe == "H1":
        slot = minutes // 60
    elif timeframe == "H4":
        slot = minutes // 240
    else:
        raise ValueError(timeframe)
    key = index.dayofweek * 100 + slot
    return pd.Series(key, index=index, dtype="int64")


def _expected_counts(index: pd.DatetimeIndex, counts: pd.Series, timeframe: str) -> pd.Series:
    keys = _bucket_key(index, timeframe)
    profile = counts.groupby(keys).quantile(0.90).round().astype("int64")
    # Avoid treating a bucket with sparse history as having an artificially tiny denominator.
    max_profile = counts.groupby(keys).max().astype("int64")
    profile = pd.concat([profile.rename("p90"), max_profile.rename("max")], axis=1)
    # The normal bucket should be close to the upper end of observed counts; using the
    # smaller of p90/max reduces sensitivity to one-off outliers while never becoming zero.
    expected = profile["p90"].clip(lower=1)
    fallback = profile["max"].clip(lower=1)
    expected = expected.where(expected > 0, fallback)
    return keys.map(expected).astype("int64")


def aggregate_bars(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    if timeframe not in TIMEFRAME_RULES:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    required = {"timestamp", "open", "high", "low", "close", "tick_volume", "spread", "real_volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input data missing columns: {sorted(missing)}")

    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True, errors="raise")
    work = work.sort_values("timestamp").drop_duplicates("timestamp", keep="last").set_index("timestamp")

    rule = TIMEFRAME_RULES[timeframe]
    agg = work.resample(rule, label="left", closed="left").agg({
        "open": "first", "high": "max", "low": "min", "close": "last",
        "tick_volume": "sum", "spread": "mean", "real_volume": "sum",
    })
    counts = work["open"].resample(rule, label="left", closed="left").count().rename("m1_count")
    agg = agg.join(counts).dropna(subset=["open", "high", "low", "close"])

    expected = _expected_counts(agg.index, agg["m1_count"], timeframe)
    agg["expected_m1_count"] = expected
    agg["completeness"] = (agg["m1_count"] / agg["expected_m1_count"]).clip(upper=1.0)
    agg["is_complete"] = agg["completeness"] >= EXPECTED_RATIO_THRESHOLD
    agg["coverage_basis"] = "historical_p90_by_weekday_and_time_bucket"
    return agg.reset_index()


def build_from_m1(input_path: Path, output_dir: Path) -> None:
    df = pd.read_parquet(input_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    symbol = input_path.stem.rsplit("_", 1)[0]

    for tf in ["M5", "M15", "H1", "H4", "D1"]:
        result = aggregate_bars(df, tf)
        out = output_dir / f"{symbol}_{tf}.parquet"
        result.to_parquet(out, index=False)
        complete = int(result["is_complete"].sum())
        print(f"{tf}: {len(result):,} rows ({complete:,} complete) -> {out.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate M1 bars into higher timeframes with feed-derived completeness metadata.")
    parser.add_argument("--input", type=Path, default=Path("data/raw/XAUUSD_M1.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    build_from_m1(args.input, args.output_dir)


if __name__ == "__main__":
    main()
