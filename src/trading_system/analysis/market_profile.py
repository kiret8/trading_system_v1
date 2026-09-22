from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _value_area(profile: pd.Series, fraction: float = 0.70) -> tuple[float, float, float]:
    if profile.empty or float(profile.sum()) <= 0:
        return np.nan, np.nan, np.nan
    ordered = profile.sort_values(ascending=False)
    target = float(profile.sum()) * fraction
    used = 0.0
    selected: list[float] = []
    for price, weight in ordered.items():
        selected.append(float(price))
        used += float(weight)
        if used >= target:
            break
    return float(profile.idxmax()), float(min(selected)), float(max(selected))


def _profiles(df: pd.DataFrame, price_step: float = 0.01, use_volume: bool = True) -> pd.DataFrame:
    required = {"timestamp", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True, errors="raise")
    if "is_complete" in work.columns:
        work = work[work["is_complete"].fillna(False)]
    work = work.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
    if price_step <= 0:
        raise ValueError("price_step must be > 0")
    typical = (work["high"].astype(float) + work["low"].astype(float) + work["close"].astype(float)) / 3.0
    work["session"] = work["timestamp"].dt.floor("D")
    work["price_bin"] = np.round(typical / price_step) * price_step
    weight = work["tick_volume"].astype(float) if use_volume and "tick_volume" in work.columns else pd.Series(1.0, index=work.index)
    work["profile_weight"] = weight.clip(lower=0.0)

    rows: list[dict] = []
    sessions = list(work.groupby("session", sort=True))
    previous: dict | None = None
    for session, group in sessions:
        profile = group.groupby("price_bin")["profile_weight"].sum()
        poc, va_low, va_high = _value_area(profile)
        current = {
            "session": session,
            "poc": poc,
            "va_low": va_low,
            "va_high": va_high,
            "profile_count": len(profile),
            "profile_weight": float(profile.sum()),
        }
        if previous is not None:
            current.update({
                "prev_poc": previous["poc"],
                "prev_va_low": previous["va_low"],
                "prev_va_high": previous["va_high"],
            })
        else:
            current.update({"prev_poc": np.nan, "prev_va_low": np.nan, "prev_va_high": np.nan})
        rows.append(current)
        previous = current

    profiles = pd.DataFrame(rows)
    work = work.merge(profiles[["session", "prev_poc", "prev_va_low", "prev_va_high"]], on="session", how="left")
    work["above_prev_value_area"] = work["close"].astype(float) > work["prev_va_high"]
    work["below_prev_value_area"] = work["close"].astype(float) < work["prev_va_low"]
    work["inside_prev_value_area"] = (~work["above_prev_value_area"]) & (~work["below_prev_value_area"])
    work["near_prev_poc"] = (work["close"].astype(float) - work["prev_poc"].astype(float)).abs() <= price_step * 2
    return work


def analyze_file(path: Path, output_dir: Path, price_step: float = 0.01) -> Path:
    work = _profiles(pd.read_parquet(path), price_step=price_step, use_volume=True)
    cols = [
        "timestamp", "prev_poc", "prev_va_low", "prev_va_high",
        "above_prev_value_area", "below_prev_value_area", "inside_prev_value_area",
        "near_prev_poc",
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    symbol, timeframe = path.stem.rsplit("_", 1)
    out = output_dir / f"{symbol}_{timeframe}_market_profile.parquet"
    work[cols].to_parquet(out, index=False)
    print(f"{timeframe}: MARKET_PROFILE_ROWS={len(work):,} -> {out.resolve()}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Causal prior-session market-profile features.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/market_profile"))
    parser.add_argument("--price-step", type=float, default=0.01)
    args = parser.parse_args()
    analyze_file(args.input, args.output_dir, args.price_step)


if __name__ == "__main__":
    main()
