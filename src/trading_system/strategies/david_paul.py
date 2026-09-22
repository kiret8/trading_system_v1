from __future__ import annotations

import numpy as np
import pandas as pd

from .common import candidate_frame, prepare_bars


def _stoch(df: pd.DataFrame, k_period: int = 14, smooth_k: int = 3, smooth_d: int = 3) -> pd.Series:
    low = df["low"].rolling(k_period, min_periods=k_period).min()
    high = df["high"].rolling(k_period, min_periods=k_period).max()
    raw = 100.0 * (df["close"] - low) / (high - low).replace(0, np.nan)
    k = raw.rolling(smooth_k, min_periods=smooth_k).mean()
    d = k.rolling(smooth_d, min_periods=smooth_d).mean()
    return d


def detect_david_paul_reverse_divergence(
    bars: pd.DataFrame,
    *,
    timeframe: str,
    trend_period: int = 89,
    k_period: int = 14,
    smooth_k: int = 3,
    smooth_d: int = 3,
    pivot_window: int = 3,
) -> pd.DataFrame:
    """Configurable baseline inspired by published Dr. David Paul reverse-divergence descriptions.

    It is intentionally labeled as a baseline rather than a claim to reproduce a proprietary/full course methodology.
    Long candidates: uptrend by SMA and price lower-high while oscillator makes higher-high.
    Short candidates: downtrend by SMA and price higher-low while oscillator makes lower-low.
    """
    if timeframe not in {"M15", "M5"}:
        return candidate_frame([])
    x = prepare_bars(bars)
    x["sma89"] = x["close"].rolling(trend_period, min_periods=trend_period).mean()
    x["osc"] = _stoch(x, k_period, smooth_k, smooth_d)
    highs, lows = [], []
    for i in range(pivot_window, len(x) - pivot_window):
        hi = float(x.iloc[i]["high"]); lo = float(x.iloc[i]["low"])
        if hi >= float(x.iloc[i-pivot_window:i]["high"].max()) and hi > float(x.iloc[i+1:i+pivot_window+1]["high"].max()):
            highs.append(i)
        if lo <= float(x.iloc[i-pivot_window:i]["low"].min()) and lo < float(x.iloc[i+1:i+pivot_window+1]["low"].min()):
            lows.append(i)
    rows = []
    for a, b in zip(highs, highs[1:]):
        confirm = b + pivot_window
        if confirm >= len(x) or pd.isna(x.iloc[confirm]["sma89"]) or pd.isna(x.iloc[a]["osc"]) or pd.isna(x.iloc[b]["osc"]):
            continue
        if float(x.iloc[b]["close"]) < float(x.iloc[a]["close"]) and float(x.iloc[b]["osc"]) > float(x.iloc[a]["osc"]) and float(x.iloc[b]["close"]) > float(x.iloc[b]["sma89"]):
            rows.append({"timestamp": x.iloc[confirm]["timestamp"], "strategy_id": "david_paul_reverse_divergence", "direction": "long", "candidate": True, "trigger_ready": True, "primary_evidence": "reverse_bearish_price_vs_bullish_momentum", "evidence_strength": 75.0, "notes": "uptrend_89sma"})
    for a, b in zip(lows, lows[1:]):
        confirm = b + pivot_window
        if confirm >= len(x) or pd.isna(x.iloc[confirm]["sma89"]) or pd.isna(x.iloc[a]["osc"]) or pd.isna(x.iloc[b]["osc"]):
            continue
        if float(x.iloc[b]["close"]) > float(x.iloc[a]["close"]) and float(x.iloc[b]["osc"]) < float(x.iloc[a]["osc"]) and float(x.iloc[b]["close"]) < float(x.iloc[b]["sma89"]):
            rows.append({"timestamp": x.iloc[confirm]["timestamp"], "strategy_id": "david_paul_reverse_divergence", "direction": "short", "candidate": True, "trigger_ready": True, "primary_evidence": "reverse_bullish_price_vs_bearish_momentum", "evidence_strength": 75.0, "notes": "downtrend_89sma"})
    return candidate_frame(rows)
