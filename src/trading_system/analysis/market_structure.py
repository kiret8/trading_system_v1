from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class SwingPoint:
    index: int
    timestamp: pd.Timestamp
    price: float
    kind: str
    confirmed_at: pd.Timestamp
    classification: str | None = None
    strength: int = 0


@dataclass(frozen=True)
class StructureEvent:
    timestamp: pd.Timestamp
    event: str
    direction: str
    level: float
    source_swing_timestamp: pd.Timestamp
    prior_trend: str | None = None
    strength: str = "normal"


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    required = {"timestamp", "high", "low", "close"}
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


def _is_pivot_high(highs: pd.Series, i: int, left: int, right: int) -> bool:
    if i < left or i + right >= len(highs):
        return False
    window = highs.iloc[i - left : i + right + 1]
    return highs.iloc[i] == window.max() and (window == highs.iloc[i]).sum() == 1


def _is_pivot_low(lows: pd.Series, i: int, left: int, right: int) -> bool:
    if i < left or i + right >= len(lows):
        return False
    window = lows.iloc[i - left : i + right + 1]
    return lows.iloc[i] == window.min() and (window == lows.iloc[i]).sum() == 1


def detect_swings(df: pd.DataFrame, left_bars: int = 3, right_bars: int = 3) -> list[SwingPoint]:
    if left_bars < 1 or right_bars < 1:
        raise ValueError("left_bars and right_bars must be >= 1")
    work = _prep(df)
    n = len(work)
    if n < left_bars + right_bars + 1:
        return []

    high = work["high"].astype(float).to_numpy()
    low = work["low"].astype(float).to_numpy()
    from numpy.lib.stride_tricks import sliding_window_view

    width = left_bars + right_bars + 1
    hi_view = sliding_window_view(high, width)
    lo_view = sliding_window_view(low, width)
    hi_center = high[left_bars:n-right_bars]
    lo_center = low[left_bars:n-right_bars]
    hi_mask = (hi_center == hi_view.max(axis=1)) & (
        (hi_view == hi_center[:, None]).sum(axis=1) == 1
    )
    lo_mask = (lo_center == lo_view.min(axis=1)) & (
        (lo_view == lo_center[:, None]).sum(axis=1) == 1
    )

    timestamps = work["timestamp"].tolist()
    strength = max(left_bars, right_bars)
    raw: list[tuple[int, pd.Timestamp, float, str, pd.Timestamp, int]] = []
    for offset, is_pivot in enumerate(hi_mask):
        if is_pivot:
            i = left_bars + offset
            raw.append(
                (i, timestamps[i], float(high[i]), "high", timestamps[i + right_bars], strength)
            )
    for offset, is_pivot in enumerate(lo_mask):
        if is_pivot:
            i = left_bars + offset
            raw.append(
                (i, timestamps[i], float(low[i]), "low", timestamps[i + right_bars], strength)
            )

    raw.sort(key=lambda x: (x[4], x[0], x[3]))
    last_high: SwingPoint | None = None
    last_low: SwingPoint | None = None
    swings: list[SwingPoint] = []
    for idx, ts, price, kind, confirmed_at, strength in raw:
        classification = None
        if kind == "high":
            if last_high is not None:
                classification = "HH" if price > last_high.price else "LH"
            point = SwingPoint(idx, ts, price, kind, confirmed_at, classification, strength)
            last_high = point
        else:
            if last_low is not None:
                classification = "HL" if price > last_low.price else "LL"
            point = SwingPoint(idx, ts, price, kind, confirmed_at, classification, strength)
            last_low = point
        swings.append(point)
    return swings


def _range_for_bar(high: float, low: float) -> float:
    return max(high - low, 0.0)


def detect_structure_events(df: pd.DataFrame, swings: list[SwingPoint]) -> list[StructureEvent]:
    work = _prep(df)
    confirmed_highs = sorted((s for s in swings if s.kind == "high"), key=lambda s: (s.confirmed_at, s.timestamp))
    confirmed_lows = sorted((s for s in swings if s.kind == "low"), key=lambda s: (s.confirmed_at, s.timestamp))
    hi_ptr = lo_ptr = 0
    active_high: SwingPoint | None = None
    active_low: SwingPoint | None = None
    broken_highs: set[pd.Timestamp] = set()
    broken_lows: set[pd.Timestamp] = set()
    trend: str | None = None
    events: list[StructureEvent] = []

    for _, row in work.iterrows():
        ts = row["timestamp"]
        while hi_ptr < len(confirmed_highs) and confirmed_highs[hi_ptr].confirmed_at <= ts:
            active_high = confirmed_highs[hi_ptr]
            hi_ptr += 1
        while lo_ptr < len(confirmed_lows) and confirmed_lows[lo_ptr].confirmed_at <= ts:
            active_low = confirmed_lows[lo_ptr]
            lo_ptr += 1

        close = float(row["close"])
        bar_range = _range_for_bar(float(row["high"]), float(row["low"]))
        close_location_up = (close - float(row["low"])) / bar_range if bar_range else 0.5
        close_location_down = (float(row["high"]) - close) / bar_range if bar_range else 0.5

        if active_high is not None and active_high.confirmed_at <= ts and close > active_high.price and active_high.timestamp not in broken_highs:
            event = "CHoCH" if trend == "bearish" else "BOS"
            strength = "strong" if close_location_up >= 0.65 else "normal"
            events.append(StructureEvent(ts, event, "bullish", active_high.price, active_high.timestamp, trend, strength))
            trend = "bullish"
            broken_highs.add(active_high.timestamp)

        if active_low is not None and active_low.confirmed_at <= ts and close < active_low.price and active_low.timestamp not in broken_lows:
            event = "CHoCH" if trend == "bullish" else "BOS"
            strength = "strong" if close_location_down >= 0.65 else "normal"
            events.append(StructureEvent(ts, event, "bearish", active_low.price, active_low.timestamp, trend, strength))
            trend = "bearish"
            broken_lows.add(active_low.timestamp)

    return events


def _protected_levels(swings: list[SwingPoint], events: list[StructureEvent]) -> dict[pd.Timestamp, tuple[float | None, float | None]]:
    protected_high: float | None = None
    protected_low: float | None = None
    out: dict[pd.Timestamp, tuple[float | None, float | None]] = {}

    # swings is ordered by confirmation time. Keep the latest confirmed
    # high/low incrementally instead of scanning the complete swing list for
    # every structure event (which was quadratic on long windows).
    highs = [s for s in swings if s.kind == "high"]
    lows = [s for s in swings if s.kind == "low"]
    hi_ptr = lo_ptr = 0
    latest_high: SwingPoint | None = None
    latest_low: SwingPoint | None = None

    for e in events:
        while hi_ptr < len(highs) and highs[hi_ptr].confirmed_at <= e.timestamp:
            latest_high = highs[hi_ptr]
            hi_ptr += 1
        while lo_ptr < len(lows) and lows[lo_ptr].confirmed_at <= e.timestamp:
            latest_low = lows[lo_ptr]
            lo_ptr += 1

        if e.direction == "bullish" and latest_low is not None:
            protected_low = latest_low.price
        elif e.direction == "bearish" and latest_high is not None:
            protected_high = latest_high.price

        out[e.timestamp] = (protected_high, protected_low)
    return out


def swings_to_frame(swings: list[SwingPoint]) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "timestamp": s.timestamp,
            "price": s.price,
            "kind": s.kind,
            "confirmed_at": s.confirmed_at,
            "classification": s.classification,
            "strength": s.strength,
        }
        for s in swings
    ], columns=["timestamp", "price", "kind", "confirmed_at", "classification", "strength"])


def events_to_frame(events: list[StructureEvent], swings: list[SwingPoint]) -> pd.DataFrame:
    protected = _protected_levels(swings, events)
    rows = []
    for e in events:
        ph, pl = protected.get(e.timestamp, (None, None))
        rows.append({
            "timestamp": e.timestamp,
            "event": e.event,
            "direction": e.direction,
            "level": e.level,
            "source_swing_timestamp": e.source_swing_timestamp,
            "prior_trend": e.prior_trend,
            "strength": e.strength,
            "protected_high": ph,
            "protected_low": pl,
        })
    return pd.DataFrame(rows, columns=["timestamp", "event", "direction", "level", "source_swing_timestamp", "prior_trend", "strength", "protected_high", "protected_low"])


def analyze_file(path: Path, output_dir: Path, left_bars: int = 3, right_bars: int = 3) -> tuple[Path, Path]:
    df = pd.read_parquet(path)
    swings = detect_swings(df, left_bars, right_bars)
    events = detect_structure_events(df, swings)
    output_dir.mkdir(parents=True, exist_ok=True)
    symbol = path.stem.rsplit("_", 1)[0]
    timeframe = path.stem.rsplit("_", 1)[1]
    swings_path = output_dir / f"{symbol}_{timeframe}_swings.parquet"
    events_path = output_dir / f"{symbol}_{timeframe}_structure.parquet"
    swings_to_frame(swings).to_parquet(swings_path, index=False)
    events_to_frame(events, swings).to_parquet(events_path, index=False)
    print(f"{timeframe}: SWINGS={len(swings):,} -> {swings_path.resolve()}")
    print(f"{timeframe}: STRUCTURE_EVENTS={len(events):,} -> {events_path.resolve()}")
    return swings_path, events_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect confirmed swing points and causal market-structure events.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/structure"))
    parser.add_argument("--left-bars", type=int, default=3)
    parser.add_argument("--right-bars", type=int, default=3)
    args = parser.parse_args()
    analyze_file(args.input, args.output_dir, args.left_bars, args.right_bars)


if __name__ == "__main__":
    main()
