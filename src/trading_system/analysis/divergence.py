from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

_COLUMNS = ["timestamp", "timeframe", "kind", "strength", "confirmed", "price_pivot", "osc_pivot"]


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _strength(p1: float, p2: float, r1: float, r2: float) -> float:
    price_move = abs(p2 - p1) / max(abs(p1), 1e-9)
    osc_move = abs(r2 - r1) / 100.0
    return float(np.clip(55 + 1200 * price_move + 180 * osc_move, 0, 100))


def detect_divergence(df: pd.DataFrame, *, timeframe: str, pivot_window: int = 3, min_swing_distance: int = 3) -> pd.DataFrame:
    if timeframe not in {"M15", "M5"}:
        return pd.DataFrame(columns=_COLUMNS)
    x = df.copy().sort_values("timestamp").reset_index(drop=True)
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
    x["rsi14"] = _rsi(x["close"])
    close = x["close"].to_numpy(float)
    rsi = x["rsi14"].to_numpy(float)
    events: list[dict] = []
    last_low: int | None = None
    last_high: int | None = None
    for i in range(pivot_window, len(x) - pivot_window):
        if not np.isfinite(rsi[i]):
            continue
        is_low = close[i] <= close[i-pivot_window:i].min() and close[i] < close[i+1:i+pivot_window+1].min()
        is_high = close[i] >= close[i-pivot_window:i].max() and close[i] > close[i+1:i+pivot_window+1].max()
        confirm = i + pivot_window
        if is_low and (last_low is None or i - last_low >= min_swing_distance):
            if last_low is not None:
                a, b = last_low, i
                if close[b] < close[a] and rsi[b] > rsi[a]:
                    events.append({"timestamp": x.loc[confirm, "timestamp"], "timeframe": timeframe, "kind": "regular_bullish", "strength": _strength(close[a], close[b], rsi[a], rsi[b]), "confirmed": True, "price_pivot": b, "osc_pivot": b})
                elif close[b] > close[a] and rsi[b] < rsi[a]:
                    events.append({"timestamp": x.loc[confirm, "timestamp"], "timeframe": timeframe, "kind": "hidden_bullish", "strength": _strength(close[a], close[b], rsi[a], rsi[b]), "confirmed": True, "price_pivot": b, "osc_pivot": b})
            last_low = i
        if is_high and (last_high is None or i - last_high >= min_swing_distance):
            if last_high is not None:
                a, b = last_high, i
                if close[b] > close[a] and rsi[b] < rsi[a]:
                    events.append({"timestamp": x.loc[confirm, "timestamp"], "timeframe": timeframe, "kind": "regular_bearish", "strength": _strength(close[a], close[b], rsi[a], rsi[b]), "confirmed": True, "price_pivot": b, "osc_pivot": b})
                elif close[b] < close[a] and rsi[b] > rsi[a]:
                    events.append({"timestamp": x.loc[confirm, "timestamp"], "timeframe": timeframe, "kind": "hidden_bearish", "strength": _strength(close[a], close[b], rsi[a], rsi[b]), "confirmed": True, "price_pivot": b, "osc_pivot": b})
            last_high = i
    out = pd.DataFrame(events, columns=_COLUMNS)
    return out.drop_duplicates(["timestamp", "kind"]).sort_values("timestamp").reset_index(drop=True)


def run(input_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for tf in ("M15", "M5"):
        path = input_dir / f"XAUUSD_{tf}.parquet"
        if not path.exists():
            continue
        out = detect_divergence(pd.read_parquet(path), timeframe=tf)
        dest = output_dir / f"XAUUSD_{tf}_divergence.parquet"
        out.to_parquet(dest, index=False)
        print(f"{tf}: DIVERGENCE_EVENTS={len(out):,} -> {dest.resolve()}")
