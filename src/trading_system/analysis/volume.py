from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    required = {"timestamp", "open", "high", "low", "close", "tick_volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True, errors="raise")
    if "is_complete" in work.columns:
        work = work[work["is_complete"].fillna(False)]
    work = work.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
    v = pd.to_numeric(work["tick_volume"], errors="coerce").fillna(0.0).clip(lower=0.0)
    work["tick_volume"] = v
    work["typical_price"] = (work["high"].astype(float) + work["low"].astype(float) + work["close"].astype(float)) / 3.0
    prior_median = v.rolling(20, min_periods=20).median().shift(1)
    prior_mean = v.rolling(50, min_periods=20).mean().shift(1)
    prior_std = v.rolling(50, min_periods=20).std(ddof=0).shift(1)
    work["relative_volume_20"] = (v / prior_median.replace(0, np.nan)).fillna(0.0)
    work["volume_zscore_50"] = ((v - prior_mean) / prior_std.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    work["volume_spike"] = work["relative_volume_20"] >= 1.5
    work["high_volume"] = work["relative_volume_20"] >= 2.0
    direction = np.sign(work["close"].astype(float) - work["open"].astype(float))
    work["up_volume_proxy"] = np.where(direction > 0, v, 0.0)
    work["down_volume_proxy"] = np.where(direction < 0, v, 0.0)
    work["delta_proxy"] = work["up_volume_proxy"] - work["down_volume_proxy"]
    rng = (work["high"].astype(float) - work["low"].astype(float)).clip(lower=1e-12)
    work["volume_per_range"] = v / rng
    work["vwap_weight"] = v * work["typical_price"]
    return work


def analyze_file(path: Path, output_dir: Path) -> Path:
    work = prepare(pd.read_parquet(path))
    cols = [
        "timestamp", "tick_volume", "typical_price", "relative_volume_20",
        "volume_zscore_50", "volume_spike", "high_volume", "up_volume_proxy",
        "down_volume_proxy", "delta_proxy", "volume_per_range", "vwap_weight",
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    symbol, timeframe = path.stem.rsplit("_", 1)
    out = output_dir / f"{symbol}_{timeframe}_volume.parquet"
    work[cols].to_parquet(out, index=False)
    print(f"{timeframe}: VOLUME_ROWS={len(work):,} -> {out.resolve()}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Causal volume feature extraction.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/volume"))
    args = parser.parse_args()
    analyze_file(args.input, args.output_dir)


if __name__ == "__main__":
    main()
