from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    required = {"timestamp", "open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True, errors="raise")
    if "is_complete" in work.columns:
        work = work[work["is_complete"].fillna(False)]
    work = work.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)

    rng = (work["high"] - work["low"]).clip(lower=0.0)
    body = (work["close"] - work["open"]).abs()
    upper = work["high"] - work[["open", "close"]].max(axis=1)
    lower = work[["open", "close"]].min(axis=1) - work["low"]
    work["range"] = rng
    work["body"] = body
    work["body_ratio"] = (body / rng.replace(0, pd.NA)).fillna(0.0)
    work["upper_wick_ratio"] = (upper / rng.replace(0, pd.NA)).fillna(0.0)
    work["lower_wick_ratio"] = (lower / rng.replace(0, pd.NA)).fillna(0.0)
    work["close_location"] = ((work["close"] - work["low"]) / rng.replace(0, pd.NA)).fillna(0.5)

    work["direction"] = "neutral"
    work.loc[work["close"] > work["open"], "direction"] = "bullish"
    work.loc[work["close"] < work["open"], "direction"] = "bearish"
    work["bullish_rejection"] = (work["lower_wick_ratio"] >= 0.55) & (work["close_location"] >= 0.60)
    work["bearish_rejection"] = (work["upper_wick_ratio"] >= 0.55) & (work["close_location"] <= 0.40)
    work["strong_body"] = work["body_ratio"] >= 0.65
    work["inside_bar"] = (work["high"] < work["high"].shift(1)) & (work["low"] > work["low"].shift(1))
    work["outside_bar"] = (work["high"] > work["high"].shift(1)) & (work["low"] < work["low"].shift(1))
    work["engulfing_bullish"] = (
        (work["close"] > work["open"])
        & (work["open"] <= work["close"].shift(1))
        & (work["close"] >= work["open"].shift(1))
        & (work["close"].shift(1) < work["open"].shift(1))
    )
    work["engulfing_bearish"] = (
        (work["close"] < work["open"])
        & (work["open"] >= work["close"].shift(1))
        & (work["close"] <= work["open"].shift(1))
        & (work["close"].shift(1) > work["open"].shift(1))
    )
    return work

def analyze_file(path: Path, output_dir: Path) -> Path:
    outdf = prepare(pd.read_parquet(path))
    output_dir.mkdir(parents=True, exist_ok=True)
    symbol, timeframe = path.stem.rsplit("_", 1)
    out = output_dir / f"{symbol}_{timeframe}_price_action.parquet"
    cols = ["timestamp", "open", "high", "low", "close", "range", "body", "body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_location", "direction", "bullish_rejection", "bearish_rejection", "strong_body", "inside_bar", "outside_bar", "engulfing_bullish", "engulfing_bearish"]
    outdf[cols].to_parquet(out, index=False)
    print(f"{timeframe}: PRICE_ACTION_ROWS={len(outdf):,} -> {out.resolve()}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Causal price-action feature extraction.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/price_action"))
    args = parser.parse_args()
    analyze_file(args.input, args.output_dir)


if __name__ == "__main__":
    main()
