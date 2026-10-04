from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SMCEvent:
    timestamp: pd.Timestamp
    event: str
    direction: str | None
    level: float | None
    reference_timestamp: pd.Timestamp | None
    strength: str


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    required = {"timestamp", "open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if (
        pd.api.types.is_datetime64tz_dtype(df["timestamp"].dtype)
        and str(df["timestamp"].dt.tz) == "UTC"
        and df["timestamp"].is_monotonic_increasing
        and not df["timestamp"].duplicated().any()
        and ("is_complete" not in df.columns or bool(df["is_complete"].fillna(False).all()))
    ):
        return df
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True, errors="raise")
    if "is_complete" in work.columns:
        work = work[work["is_complete"].fillna(False)]
    return work.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)


def _strength(row: pd.Series, median_range: float) -> str:
    rng = max(float(row.high) - float(row.low), 0.0)
    body = abs(float(row.close) - float(row.open))
    close_pos = (float(row.close) - float(row.low)) / rng if rng else 0.5
    large = median_range > 0 and rng >= 1.5 * median_range
    directional = close_pos >= 0.70 or close_pos <= 0.30
    return "strong" if large and directional and body / rng >= 0.55 else "normal"


def detect_fair_value_gaps(df: pd.DataFrame) -> list[SMCEvent]:
    work = _prep(df)
    if len(work) < 3:
        return []
    high_m2 = work["high"].astype(float).shift(2)
    low_m2 = work["low"].astype(float).shift(2)
    low = work["low"].astype(float)
    high = work["high"].astype(float)
    ts = work["timestamp"]
    rows: list[SMCEvent] = []
    bull = low > high_m2
    bear = high < low_m2
    for i in bull[bull].index:
        rows.append(SMCEvent(
            ts.loc[i], "FVG", "bullish", float(high_m2.loc[i]), ts.loc[i - 2], "normal"
        ))
    for i in bear[bear].index:
        rows.append(SMCEvent(
            ts.loc[i], "FVG", "bearish", float(low_m2.loc[i]), ts.loc[i - 2], "normal"
        ))
    rows.sort(key=lambda e: (e.timestamp, e.event))
    return rows

def detect_displacement(df: pd.DataFrame, lookback: int = 20, multiplier: float = 1.5) -> list[SMCEvent]:
    if lookback < 5:
        raise ValueError("lookback must be >= 5")
    work = _prep(df)
    ranges = (work["high"].astype(float) - work["low"].astype(float)).clip(lower=0.0)
    medians = ranges.rolling(lookback, min_periods=lookback).median().shift(1)

    high = work["high"].astype(float).to_numpy()
    low = work["low"].astype(float).to_numpy()
    open_ = work["open"].astype(float).to_numpy()
    close = work["close"].astype(float).to_numpy()
    median_values = medians.to_numpy()

    valid_median = np.isfinite(median_values) & (median_values > 0)
    candle_ranges = np.maximum(high - low, 0.0)
    bodies = np.abs(close - open_)
    body_ratios = np.divide(
        bodies,
        candle_ranges,
        out=np.zeros_like(bodies),
        where=candle_ranges > 0,
    )
    qualifies = (
        valid_median
        & (candle_ranges >= multiplier * median_values)
        & (body_ratios >= 0.60)
    )

    events: list[SMCEvent] = []
    for i in np.flatnonzero(qualifies):
        direction = "bullish" if close[i] > open_[i] else "bearish" if close[i] < open_[i] else None
        if direction is None:
            continue

        median_range = float(median_values[i])
        rng = float(candle_ranges[i])
        body = float(bodies[i])
        close_pos = (float(close[i]) - float(low[i])) / rng if rng else 0.5
        large = rng >= 1.5 * median_range
        directional = close_pos >= 0.70 or close_pos <= 0.30
        strength = "strong" if large and directional and body / rng >= 0.55 else "normal"
        events.append(
            SMCEvent(
                work["timestamp"].iat[i],
                "DISPLACEMENT",
                direction,
                float(close[i]),
                None,
                strength,
            )
        )
    return events
def detect_order_block_candidates(df: pd.DataFrame, displacement_events: list[SMCEvent]) -> list[SMCEvent]:
    work = _prep(df)
    positions_by_ts = dict(zip(work["timestamp"], work.index))
    ordered = sorted(displacement_events, key=lambda e: e.timestamp)
    events: list[SMCEvent] = []
    for e in ordered:
        if e.timestamp not in positions_by_ts:
            continue
        pos = int(positions_by_ts[e.timestamp])
        if pos == 0:
            continue
        prev = work.iloc[pos - 1]
        bullish_ob = e.direction == "bullish" and float(prev.close) < float(prev.open)
        bearish_ob = e.direction == "bearish" and float(prev.close) > float(prev.open)
        if bullish_ob or bearish_ob:
            low, high = float(prev.low), float(prev.high)
            events.append(SMCEvent(e.timestamp, "ORDER_BLOCK_CANDIDATE", e.direction, (low + high) / 2.0, prev.timestamp, e.strength))
    return events


def detect_liquidity_sweeps(df: pd.DataFrame, swings: pd.DataFrame) -> list[SMCEvent]:
    work = _prep(df)
    if swings.empty:
        return []
    s = swings.copy()
    s["timestamp"] = pd.to_datetime(s["timestamp"], utc=True, errors="raise")
    s["confirmed_at"] = pd.to_datetime(s["confirmed_at"], utc=True, errors="raise")
    s = s.sort_values("confirmed_at")
    highs = s[s.kind == "high"].to_dict("records")
    lows = s[s.kind == "low"].to_dict("records")
    hi_ptr = lo_ptr = 0
    active_high: dict | None = None
    active_low: dict | None = None
    events: list[SMCEvent] = []
    timestamps = work["timestamp"].array
    highs_by_bar = work["high"].to_numpy()
    lows_by_bar = work["low"].to_numpy()
    closes = work["close"].to_numpy()
    for i, ts in enumerate(timestamps):
        while hi_ptr < len(highs) and highs[hi_ptr]["confirmed_at"] <= ts:
            active_high = highs[hi_ptr]
            hi_ptr += 1
        while lo_ptr < len(lows) and lows[lo_ptr]["confirmed_at"] <= ts:
            active_low = lows[lo_ptr]
            lo_ptr += 1
        # Bearish sweep: price trades above a confirmed high and closes back below it.
        if (
            active_high
            and active_high["timestamp"] < ts
            and float(highs_by_bar[i]) > float(active_high["price"])
            and float(closes[i]) < float(active_high["price"])
        ):
            events.append(SMCEvent(ts, "LIQUIDITY_SWEEP", "bearish", float(active_high["price"]), active_high["timestamp"], "strong"))
            active_high = None
        # Bullish sweep: price trades below a confirmed low and closes back above it.
        if (
            active_low
            and active_low["timestamp"] < ts
            and float(lows_by_bar[i]) < float(active_low["price"])
            and float(closes[i]) > float(active_low["price"])
        ):
            events.append(SMCEvent(ts, "LIQUIDITY_SWEEP", "bullish", float(active_low["price"]), active_low["timestamp"], "strong"))
            active_low = None
    return events


def events_to_frame(events: list[SMCEvent]) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "timestamp": e.timestamp,
            "event": e.event,
            "direction": e.direction,
            "level": e.level,
            "reference_timestamp": e.reference_timestamp,
            "strength": e.strength,
        }
        for e in events
    ], columns=["timestamp", "event", "direction", "level", "reference_timestamp", "strength"])


def analyze_file(path: Path, output_dir: Path, swings_path: Path | None = None) -> Path:
    df = pd.read_parquet(path)
    fvg = detect_fair_value_gaps(df)
    displacement = detect_displacement(df)
    ob = detect_order_block_candidates(df, displacement)
    sweeps = detect_liquidity_sweeps(df, pd.read_parquet(swings_path) if swings_path and swings_path.exists() else pd.DataFrame())
    events = sorted(fvg + displacement + ob + sweeps, key=lambda e: (e.timestamp, e.event))
    output_dir.mkdir(parents=True, exist_ok=True)
    symbol, timeframe = path.stem.rsplit("_", 1)
    out = output_dir / f"{symbol}_{timeframe}_smc.parquet"
    events_to_frame(events).to_parquet(out, index=False)
    print(f"{timeframe}: SMC_EVENTS={len(events):,} -> {out.resolve()}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Causal SMC feature/event detection.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/smc"))
    parser.add_argument("--swings", type=Path, default=None)
    args = parser.parse_args()
    analyze_file(args.input, args.output_dir, args.swings)


if __name__ == "__main__":
    main()
