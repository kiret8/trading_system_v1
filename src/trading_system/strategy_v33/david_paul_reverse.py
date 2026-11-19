from __future__ import annotations

import pandas as pd
import numpy as np
from .utils import prep
from .utils import make_setup_id


_TIMEFRAME_PERIODS = {
    "H1": pd.Timedelta(hours=1),
    "H4": pd.Timedelta(hours=4),
    "M15": pd.Timedelta(minutes=15),
    "M5": pd.Timedelta(minutes=5),
}


def _utc_timestamp(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _bar_close_times(timestamps, timeframe: str) -> pd.Series:
    """Return when each open-stamped bar became available after it closed.

    MT5/replay timestamps label bar opens. Use the nominal timeframe close but
    cap it at the next observed bar open, which handles session/weekend gaps.
    The last observed bar uses its nominal close time.
    """
    name = str(timeframe).upper()
    if name not in _TIMEFRAME_PERIODS:
        raise ValueError(f"Unsupported David Paul timeframe: {timeframe}")
    ts = pd.Series(pd.to_datetime(pd.Series(timestamps).reset_index(drop=True), utc=True))
    nominal = ts + _TIMEFRAME_PERIODS[name]
    next_open = ts.shift(-1)
    return nominal.where(next_open.isna() | (nominal <= next_open), next_open)


def stochastic_1433(df):
    x = prep(df)
    hi = x.high.astype(float).rolling(14, min_periods=14).max()
    lo = x.low.astype(float).rolling(14, min_periods=14).min()
    span = (hi - lo).replace(0, np.nan)
    k = 100 * (x.close.astype(float) - lo) / span
    k3 = k.rolling(3, min_periods=3).mean()
    d3 = k3.rolling(3, min_periods=3).mean()
    ema89 = x.close.astype(float).ewm(span=89, adjust=False, min_periods=89).mean()
    out = x[["timestamp", "open", "high", "low", "close"]].copy()
    out["stoch_k"] = k3
    out["stoch_d"] = d3
    out["ema89"] = ema89
    return out


def _pivot_lows(a, left=2, right=2):
    low = a.low.astype(float)
    return [i for i in range(left, len(a) - right) if low.iat[i] <= low.iloc[i-left:i].min() and low.iat[i] <= low.iloc[i+1:i+right+1].min()]


def _pivot_highs(a, left=2, right=2):
    high = a.high.astype(float)
    return [i for i in range(left, len(a) - right) if high.iat[i] >= high.iloc[i-left:i].max() and high.iat[i] >= high.iloc[i+1:i+right+1].max()]


def _pairing(vals, max_gap=24):
    for j in range(1, len(vals)):
        a, b = vals[j-1], vals[j]
        if b - a <= max_gap:
            yield a, b


def _pivot_pair_reference(timeframe, x, a, b, kind):
    """Build a history-window-independent reference from pivot timestamps."""
    ta = pd.Timestamp(x.timestamp.iat[a]).isoformat()
    tb = pd.Timestamp(x.timestamp.iat[b]).isoformat()
    return f"{timeframe}:{tb}:{kind}{ta}-{tb}"


def _trend_ok(row):
    try:
        if row.direction == "bullish":
            return float(row.close) > float(row.ema89) and float(row.ema89) > float(row.prev_ema89)
        return float(row.close) < float(row.ema89) and float(row.ema89) < float(row.prev_ema89)
    except Exception:
        return False


def build_reverse_divergence_setups(base, *, timeframe: str = "H1", max_gap: int = 24, diagnostics=None):
    """David Paul-style reverse divergence origins on H1/H4.

    Bullish: higher price low + lower oscillator low inside rising 89 EMA trend.
    Bearish: lower price high + higher oscillator high inside falling 89 EMA trend.
    """
    x = prep(base)
    osc = stochastic_1433(x)
    x = x.copy()
    for col in ("stoch_k", "stoch_d", "ema89"):
        x[col] = osc[col]
    x["prev_ema89"] = x["ema89"].shift(3)
    rows = []

    timeframe = str(timeframe).upper()
    if timeframe not in {"H1", "H4"}:
        raise ValueError("David Paul divergence origins must use H1 or H4 bars")
    pivot_right_bars = 2
    source_bar_closes = _bar_close_times(x["timestamp"], timeframe)

    lows = _pivot_lows(x, right=pivot_right_bars)
    highs = _pivot_highs(x, right=pivot_right_bars)

    scan = {
        "stage": "origin_scan_summary",
        "timeframe": timeframe,
        "bars": int(len(x)),
        "pivot_lows": int(len(lows)),
        "pivot_highs": int(len(highs)),
        "low_pairs_within_max_gap": 0,
        "high_pairs_within_max_gap": 0,
        "low_pairs_with_finite_stochastic": 0,
        "high_pairs_with_finite_stochastic": 0,
        "bullish_divergence_candidates": 0,
        "bearish_divergence_candidates": 0,
        "ema89_accepted": 0,
        "ema89_rejected": 0,
    }
    for a, b in _pairing(lows, max_gap=max_gap):
        scan["low_pairs_within_max_gap"] += 1
        p1, p2 = float(x.low.iat[a]), float(x.low.iat[b])
        k1, k2 = x.stoch_k.iat[a], x.stoch_k.iat[b]
        if not np.isfinite(k1) or not np.isfinite(k2):
            continue
        scan["low_pairs_with_finite_stochastic"] += 1
        if p2 > p1 and k2 < k1:
            scan["bullish_divergence_candidates"] += 1
            r = x.iloc[b].copy()
            r["direction"] = "bullish"
            pivot_confirmation_time = pd.Timestamp(source_bar_closes.iat[b + pivot_right_bars])
            reference = _pivot_pair_reference(timeframe, x, a, b, "HL")
            candidate = {
                "setup_id": make_setup_id("david_paul_reverse_divergence", "bullish", r.timestamp, reference),
                "strategy": "david_paul_reverse_divergence",
                "direction": "bullish",
                "source_timeframe": timeframe,
                "origin_time": r.timestamp,
                "pivot_confirmation_time": pivot_confirmation_time,
                "stage": "candidate",
                "status": "candidate",
                "reason": "higher_price_low_lower_stochastic_low",
                "origin_reference": reference,
                "price_extreme": p2,
                "previous_extreme": p1,
                "oscillator_previous": float(k1),
                "oscillator_current": float(k2),
                "ma_value": float(r.ema89),
            }
            if diagnostics is not None:
                diagnostics.append(candidate)
            if _trend_ok(r):
                scan["ema89_accepted"] += 1
                rows.append({
                    "timestamp": r.timestamp,
                    "pivot_confirmation_time": pivot_confirmation_time,
                    "direction": "bullish",
                    "event": "david_paul_reverse_bullish",
                    "reference": reference,
                    "setup_tf": timeframe,
                    "price_extreme": p2,
                    "previous_extreme": p1,
                    "oscillator_previous": float(k1),
                    "oscillator_current": float(k2),
                    "ma_value": float(r.ema89),
                })
                if diagnostics is not None:
                    diagnostics.append({**candidate, "stage": "valid_origin", "status": "accepted", "reason": "ema89_trend_filter_passed"})
            else:
                scan["ema89_rejected"] += 1
                if diagnostics is not None:
                    diagnostics.append({**candidate, "stage": "valid_origin", "status": "rejected", "reason": "ema89_trend_filter_failed"})
    for a, b in _pairing(highs, max_gap=max_gap):
        scan["high_pairs_within_max_gap"] += 1
        p1, p2 = float(x.high.iat[a]), float(x.high.iat[b])
        k1, k2 = x.stoch_k.iat[a], x.stoch_k.iat[b]
        if not np.isfinite(k1) or not np.isfinite(k2):
            continue
        scan["high_pairs_with_finite_stochastic"] += 1
        if p2 < p1 and k2 > k1:
            scan["bearish_divergence_candidates"] += 1
            r = x.iloc[b].copy()
            r["direction"] = "bearish"
            pivot_confirmation_time = pd.Timestamp(source_bar_closes.iat[b + pivot_right_bars])
            reference = _pivot_pair_reference(timeframe, x, a, b, "LH")
            candidate = {
                "setup_id": make_setup_id("david_paul_reverse_divergence", "bearish", r.timestamp, reference),
                "strategy": "david_paul_reverse_divergence",
                "direction": "bearish",
                "source_timeframe": timeframe,
                "origin_time": r.timestamp,
                "pivot_confirmation_time": pivot_confirmation_time,
                "stage": "candidate",
                "status": "candidate",
                "reason": "lower_price_high_higher_stochastic_high",
                "origin_reference": reference,
                "price_extreme": p2,
                "previous_extreme": p1,
                "oscillator_previous": float(k1),
                "oscillator_current": float(k2),
                "ma_value": float(r.ema89),
            }
            if diagnostics is not None:
                diagnostics.append(candidate)
            if _trend_ok(r):
                scan["ema89_accepted"] += 1
                rows.append({
                    "timestamp": r.timestamp,
                    "pivot_confirmation_time": pivot_confirmation_time,
                    "direction": "bearish",
                    "event": "david_paul_reverse_bearish",
                    "reference": reference,
                    "setup_tf": timeframe,
                    "price_extreme": p2,
                    "previous_extreme": p1,
                    "oscillator_previous": float(k1),
                    "oscillator_current": float(k2),
                    "ma_value": float(r.ema89),
                })
                if diagnostics is not None:
                    diagnostics.append({**candidate, "stage": "valid_origin", "status": "accepted", "reason": "ema89_trend_filter_passed"})
            else:
                scan["ema89_rejected"] += 1
                if diagnostics is not None:
                    diagnostics.append({**candidate, "stage": "valid_origin", "status": "rejected", "reason": "ema89_trend_filter_failed"})
    if diagnostics is not None:
        diagnostics.append(scan)

    if not rows:
        return pd.DataFrame(columns=[
            "timestamp", "pivot_confirmation_time", "direction", "event",
            "reference", "setup_tf", "price_extreme", "previous_extreme",
            "oscillator_previous", "oscillator_current", "ma_value",
        ])
    return pd.DataFrame(rows).drop_duplicates(["timestamp", "direction", "setup_tf"], keep="first").sort_values("timestamp").reset_index(drop=True)


def _short_term_break(x, idx, direction, lookback=3):
    if idx < lookback:
        return False
    prior = x.iloc[idx-lookback:idx]
    if direction == "bullish":
        return float(x.close.iat[idx]) > float(prior.high.max())
    return float(x.close.iat[idx]) < float(prior.low.min())


def _four_bar_fractal_reversal(x, idx, direction):
    # Conservative causal approximation: a 4-bar reversal around a local extreme,
    # confirmed by a directional close through the immediately preceding bar.
    if idx < 4:
        return False
    pivot = idx - 2
    if direction == "bullish":
        is_pivot = float(x.low.iat[pivot]) < min(float(x.low.iat[pivot-2]), float(x.low.iat[pivot-1]), float(x.low.iat[pivot+1]), float(x.low.iat[idx]))
        return is_pivot and float(x.close.iat[idx]) > float(x.high.iat[idx-1])
    is_pivot = float(x.high.iat[pivot]) > max(float(x.high.iat[pivot-2]), float(x.high.iat[pivot-1]), float(x.high.iat[pivot+1]), float(x.high.iat[idx]))
    return is_pivot and float(x.close.iat[idx]) < float(x.low.iat[idx-1])


def _next_candle(x, idx, setup_ts):
    return idx == 1 and x.timestamp.iat[idx] > pd.Timestamp(setup_ts)


def _bars_closing_after(base: pd.DataFrame, available_after, timeframe: str, max_bars: int) -> pd.DataFrame:
    """Select only complete bars whose close is strictly after a prior stage."""
    x = base.copy()
    if x.empty or int(max_bars) <= 0:
        return x.iloc[0:0].reset_index(drop=True)
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
    if "is_complete" in x.columns:
        x = x[x["is_complete"].fillna(False)]
    x = x.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
    close_times = _bar_close_times(x["timestamp"], timeframe)
    threshold = _utc_timestamp(available_after)
    eligible = close_times > threshold
    return x.loc[eligible].head(int(max_bars)).reset_index(drop=True)


def find_confirmation(base_m15, setup_ts, direction, max_bars=16, allow_next_candle=False, prepared=None):
    """Find an M15 confirmation only after the H1/H4 pivot is knowable.

    ``setup_ts`` is the pivot's availability/confirmation time (the close of
    the second right-hand pivot bar), not the pivot candle's open timestamp.
    Candidate M15 candles are themselves considered only after their close.
    """
    x = stochastic_1433(base_m15) if prepared is None else prepared
    x = x.copy()
    x = _bars_closing_after(x, setup_ts, "M15", max_bars)
    if x.empty:
        return None, "no_m15_confirmation"
    for i, r in x.iterrows():
        if np.isfinite(r.stoch_k) and np.isfinite(r.stoch_d):
            if direction == "bullish" and float(r.stoch_k) > float(r.stoch_d):
                return r, "m15_stochastic_confirmation"
            if direction == "bearish" and float(r.stoch_k) < float(r.stoch_d):
                return r, "m15_stochastic_confirmation"
        if _short_term_break(x, i, direction, 3):
            return r, "m15_short_term_swing_break"
        if _four_bar_fractal_reversal(x, i, direction):
            return r, "m15_four_bar_fractal_reversal"
        if allow_next_candle and _next_candle(x, i, setup_ts):
            return r, "m15_next_candle_confirmation"
    return None, "no_m15_confirmation"


def find_execution_trigger(base_m5, start_ts, direction, max_bars=24, allow_next_candle=False, prepared=None):
    """Find an M5 trigger only after the M15 confirmation candle has closed.

    ``start_ts`` is the M15 confirmation availability time, not its open label.
    An M5 trigger candle is eligible only once that M5 candle has also closed.
    """
    x = prep(base_m5) if prepared is None else prepared
    x = x.copy()
    x = _bars_closing_after(x, start_ts, "M5", max_bars)
    if x.empty:
        return None, "no_m5_david_paul_trigger"
    for i, r in x.iterrows():
        if _short_term_break(x, i, direction, 3):
            return r, "m5_short_term_swing_break"
        if _four_bar_fractal_reversal(x, i, direction):
            return r, "m5_four_bar_fractal_reversal"
        if allow_next_candle and _next_candle(x, i, start_ts):
            return r, "m5_next_candle"
    return None, "no_m5_david_paul_trigger"


# Backward-compatible alias used by earlier V33 iterations.
def confirmation_after_m15(base, setup_ts, direction, max_bars=12):
    row, _ = find_confirmation(base, setup_ts, direction, max_bars=max_bars)
    return row
