from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SUPPLY_DEMAND_ENGINE_VERSION = "12.1"


@dataclass(frozen=True)
class Zone:
    created_at: pd.Timestamp
    zone_type: str
    proximal: float
    distal: float
    origin_timestamp: pd.Timestamp
    strength: str
    evidence_score: float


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


def detect_zones(
    df: pd.DataFrame,
    lookback: int = 20,
    displacement_multiplier: float = 1.5,
    base_bars: int = 4,
) -> list[Zone]:
    if lookback < 5 or base_bars < 2:
        raise ValueError("lookback must be >= 5 and base_bars must be >= 2")
    work = _prep(df)
    ranges = (work.high.astype(float) - work.low.astype(float)).clip(lower=0.0)
    prior_median = ranges.rolling(lookback, min_periods=lookback).median().shift(1)
    vol_median = None
    if "tick_volume" in work.columns:
        vol_median = work["tick_volume"].astype(float).rolling(lookback, min_periods=lookback).median().shift(1)

    candidates: list[Zone] = []
    for i in range(base_bars + 1, len(work)):
        row = work.iloc[i]
        med = prior_median.iloc[i]
        if pd.isna(med) or float(med) <= 0:
            continue
        rng = float(row.high) - float(row.low)
        body = abs(float(row.close) - float(row.open))
        if rng <= 0 or rng < displacement_multiplier * float(med) or body / rng < 0.60:
            continue

        base = work.iloc[i - base_bars : i]
        base_ranges = (base.high.astype(float) - base.low.astype(float)).clip(lower=0.0)
        if float(base_ranges.mean()) > 1.25 * float(med):
            continue

        bullish = float(row.close) > float(row.open)
        bearish = float(row.close) < float(row.open)
        origin = None
        for j in range(i - 1, max(-1, i - base_bars - 1), -1):
            candidate = work.iloc[j]
            candidate_bear = float(candidate.close) < float(candidate.open)
            candidate_bull = float(candidate.close) > float(candidate.open)
            if bullish and candidate_bear:
                origin = candidate
                break
            if bearish and candidate_bull:
                origin = candidate
                break
        if origin is None:
            continue

        proximal = max(float(origin.open), float(origin.close)) if bullish else min(float(origin.open), float(origin.close))
        distal = float(origin.low) if bullish else float(origin.high)
        if proximal == distal:
            proximal = float(origin.high) if bullish else float(origin.low)

        close_loc = (float(row.close) - float(row.low)) / rng if rng else 0.5
        directional_close = close_loc >= 0.70 if bullish else close_loc <= 0.30
        score = 40.0
        if directional_close:
            score += 15.0
        if body / rng >= 0.75:
            score += 10.0
        if vol_median is not None:
            vm = vol_median.iloc[i]
            if not pd.isna(vm) and float(vm) > 0 and float(row.tick_volume) >= 1.5 * float(vm):
                score += 15.0
        # Location is recorded separately; do not turn it into a trade decision here.
        score += 10.0
        score = min(score, 100.0)
        candidates.append(Zone(row.timestamp, "demand" if bullish else "supply", proximal, distal, origin.timestamp, "strong" if score >= 75 else "normal", score))

    # Keep the earliest of heavily overlapping same-type zones so the feature set stays sparse.
    selected: list[Zone] = []
    for z in sorted(candidates, key=lambda x: x.created_at):
        zl, zh = sorted((z.proximal, z.distal))
        duplicate = False
        for p in selected:
            if p.zone_type != z.zone_type:
                continue
            pl, ph = sorted((p.proximal, p.distal))
            overlap = max(0.0, min(zh, ph) - max(zl, pl))
            smaller = min(max(zh - zl, 1e-12), max(ph - pl, 1e-12))
            if overlap / smaller >= 0.80:
                duplicate = True
                break
        if not duplicate:
            selected.append(z)
    return selected


def _next_intersection(
    node: int,
    seg_lo: int,
    seg_hi: int,
    q_lo: int,
    q_hi: int,
    zone_lo: float,
    zone_hi: float,
    max_high: np.ndarray,
    min_low: np.ndarray,
    n: int,
) -> int | None:
    """Find the first candle intersecting [zone_lo, zone_hi] in [q_lo, q_hi]."""
    if seg_hi < q_lo or seg_lo > q_hi or seg_lo >= n:
        return None
    # If the whole segment cannot overlap the zone, prune it.
    if max_high[node] < zone_lo or min_low[node] > zone_hi:
        return None
    if seg_lo == seg_hi:
        hi = min(seg_hi, n - 1)
        if seg_lo > hi:
            return None
        return seg_lo
    mid = (seg_lo + seg_hi) // 2
    left = _next_intersection(node * 2, seg_lo, mid, q_lo, q_hi, zone_lo, zone_hi, max_high, min_low, n)
    if left is not None:
        return left
    return _next_intersection(node * 2 + 1, mid + 1, seg_hi, q_lo, q_hi, zone_lo, zone_hi, max_high, min_low, n)


def _next_condition(
    node: int,
    seg_lo: int,
    seg_hi: int,
    q_lo: int,
    q_hi: int,
    threshold: float,
    find_below: bool,
    min_close: np.ndarray,
    max_close: np.ndarray,
    n: int,
) -> int | None:
    """Find the first close below/above a threshold in [q_lo, q_hi]."""
    if seg_hi < q_lo or seg_lo > q_hi or seg_lo >= n:
        return None
    if find_below:
        if min_close[node] >= threshold:
            return None
    else:
        if max_close[node] <= threshold:
            return None
    if seg_lo == seg_hi:
        return seg_lo if seg_lo < n else None
    mid = (seg_lo + seg_hi) // 2
    left = _next_condition(node * 2, seg_lo, mid, q_lo, q_hi, threshold, find_below, min_close, max_close, n)
    if left is not None:
        return left
    return _next_condition(node * 2 + 1, mid + 1, seg_hi, q_lo, q_hi, threshold, find_below, min_close, max_close, n)


def _build_segment_tree(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    n = len(high)
    size = 1
    while size < n:
        size *= 2
    max_high = np.full(size * 2, -np.inf, dtype=float)
    min_low = np.full(size * 2, np.inf, dtype=float)
    min_close = np.full(size * 2, np.inf, dtype=float)
    max_close = np.full(size * 2, -np.inf, dtype=float)
    max_high[size:size + n] = high
    min_low[size:size + n] = low
    min_close[size:size + n] = close
    max_close[size:size + n] = close
    for i in range(size - 1, 0, -1):
        max_high[i] = max(max_high[i * 2], max_high[i * 2 + 1])
        min_low[i] = min(min_low[i * 2], min_low[i * 2 + 1])
        min_close[i] = min(min_close[i * 2], min_close[i * 2 + 1])
        max_close[i] = max(max_close[i * 2], max_close[i * 2 + 1])
    return max_high, min_low, min_close, max_close, size


def annotate_zones(df: pd.DataFrame, zones: list[Zone]) -> pd.DataFrame:
    work = _prep(df)
    columns = [
        "created_at", "zone_type", "proximal", "distal", "origin_timestamp",
        "strength", "evidence_score", "first_touch", "touch_count", "fresh",
        "active", "last_touch", "range_position_at_creation",
    ]
    if not zones:
        return pd.DataFrame(columns=columns)

    # Build one segment tree so each zone can search for future intersections
    # without scanning the full dataframe row-by-row. This changes M5/M15
    # annotation from quadratic behavior to roughly O(zones * log N).
    highs = work["high"].astype(float).to_numpy()
    lows = work["low"].astype(float).to_numpy()
    closes = work["close"].astype(float).to_numpy()
    max_high, min_low, min_close, max_close, tree_size = _build_segment_tree(highs, lows, closes)
    n = len(work)

    prior_high = work.high.astype(float).rolling(100, min_periods=20).max().shift(1)
    prior_low = work.low.astype(float).rolling(100, min_periods=20).min().shift(1)
    # Use pandas' DatetimeIndex search directly so timezone-aware timestamps
    # remain in the same temporal representation regardless of storage unit.
    time_index = pd.DatetimeIndex(work["timestamp"])
    rows = []

    for z in zones:
        lo, hi = sorted((z.proximal, z.distal))
        created_idx = int(time_index.searchsorted(pd.Timestamp(z.created_at), side="right")) - 1
        search_start = created_idx + 1
        touch_indices: list[int] = []
        invalidated = False
        cursor = search_start

        # Preserve the V9 semantics: inspect future candles until 3 touches
        # are found, then stop lifecycle annotation for that zone.
        while cursor < n and len(touch_indices) < 3:
            idx = _next_intersection(
                1, 0, tree_size - 1, cursor, n - 1, lo, hi,
                max_high, min_low, n,
            )
            if idx is None:
                break
            # A segment can be pruned using aggregate min/max values even when
            # the extrema occur on different rows, so verify the leaf exactly.
            if highs[idx] >= lo and lows[idx] <= hi:
                touch_indices.append(idx)
                if z.zone_type == "demand" and closes[idx] < lo:
                    invalidated = True
                elif z.zone_type == "supply" and closes[idx] > hi:
                    invalidated = True
            cursor = idx + 1

        first_touch = work.iloc[touch_indices[0]].timestamp if touch_indices else None
        last_touch = work.iloc[touch_indices[-1]].timestamp if touch_indices else None
        h = prior_high.iloc[created_idx] if 0 <= created_idx < len(prior_high) else np.nan
        l = prior_low.iloc[created_idx] if 0 <= created_idx < len(prior_low) else np.nan
        pos = np.nan
        if not pd.isna(h) and not pd.isna(l) and float(h) > float(l):
            pos = (z.proximal - float(l)) / (float(h) - float(l))

        rows.append({
            "created_at": z.created_at,
            "zone_type": z.zone_type,
            "proximal": z.proximal,
            "distal": z.distal,
            "origin_timestamp": z.origin_timestamp,
            "strength": z.strength,
            "evidence_score": z.evidence_score,
            "first_touch": first_touch,
            "touch_count": len(touch_indices),
            "fresh": len(touch_indices) == 0,
            "active": not invalidated,
            "last_touch": last_touch,
            "range_position_at_creation": pos,
        })
    return pd.DataFrame(rows, columns=columns)

def analyze_file(path: Path, output_dir: Path) -> Path:
    outdf = annotate_zones(pd.read_parquet(path), detect_zones(pd.read_parquet(path)))
    output_dir.mkdir(parents=True, exist_ok=True)
    symbol, timeframe = path.stem.rsplit("_", 1)
    out = output_dir / f"{symbol}_{timeframe}_supply_demand.parquet"
    outdf.to_parquet(out, index=False)
    print(f"{timeframe}: SUPPLY_DEMAND_ZONES={len(outdf):,} -> {out.resolve()}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Causal supply/demand zone detection and lifecycle annotation.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/supply_demand"))
    args = parser.parse_args()
    analyze_file(args.input, args.output_dir)


if __name__ == "__main__":
    main()
