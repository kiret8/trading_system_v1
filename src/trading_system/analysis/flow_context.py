from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def build_flow_context(
    base_path: Path,
    volume_path: Path,
    profile_path: Path,
    output_path: Path,
) -> Path:
    base = pd.read_parquet(base_path)
    vol = pd.read_parquet(volume_path)
    profile = pd.read_parquet(profile_path)
    for frame in (base, vol, profile):
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="raise")
    base = base.sort_values("timestamp")
    vol = vol.sort_values("timestamp")
    profile = profile.sort_values("timestamp")
    cols_v = [c for c in vol.columns if c != "timestamp"]
    cols_p = [c for c in profile.columns if c != "timestamp"]
    merged = base[[c for c in ["timestamp", "open", "high", "low", "close", "is_complete"] if c in base.columns]].merge(
        vol[["timestamp", *cols_v]], on="timestamp", how="left", validate="one_to_one"
    ).merge(
        profile[["timestamp", *cols_p]], on="timestamp", how="left", validate="one_to_one"
    )
    # Explicitly mark proxy/order-flow limitations rather than implying true bid/ask delta.
    if "delta_proxy" in merged.columns:
        merged["delta_proxy_is_true_orderflow"] = False
        merged["delta_proxy_sign"] = np.sign(merged["delta_proxy"].fillna(0.0)).astype(int)
    if {"prev_va_low", "prev_va_high"}.issubset(merged.columns):
        width = (merged["prev_va_high"] - merged["prev_va_low"]).astype(float)
        merged["prev_value_area_width"] = width
        merged["distance_to_prev_poc"] = (merged["close"].astype(float) - merged["prev_poc"].astype(float)).abs()
        merged["value_area_position"] = np.where(
            merged["close"].astype(float) < merged["prev_va_low"].astype(float),
            -1,
            np.where(merged["close"].astype(float) > merged["prev_va_high"].astype(float), 1, 0),
        )
        merged["value_area_position"] = pd.Series(merged["value_area_position"], index=merged.index).where(
            merged["prev_va_low"].notna() & merged["prev_va_high"].notna(), np.nan
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(output_path, index=False)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Join causal volume + prior-session profile features.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--volume-dir", type=Path, default=Path("data/processed/volume"))
    parser.add_argument("--market-profile-dir", type=Path, default=Path("data/processed/market_profile"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/flow"))
    args = parser.parse_args()
    for tf in ("D1", "H4", "H1", "M15", "M5"):
        base = args.input_dir / f"XAUUSD_{tf}.parquet"
        vol = args.volume_dir / f"XAUUSD_{tf}_volume.parquet"
        profile = args.market_profile_dir / f"XAUUSD_{tf}_market_profile.parquet"
        if not (base.exists() and vol.exists() and profile.exists()):
            print(f"{tf}: SKIP (missing required flow inputs)")
            continue
        out = args.output_dir / f"XAUUSD_{tf}_flow_context.parquet"
        build_flow_context(base, vol, profile, out)
        print(f"{tf}: FLOW_CONTEXT_ROWS={len(pd.read_parquet(out)):,} -> {out.resolve()}")


if __name__ == "__main__":
    main()
