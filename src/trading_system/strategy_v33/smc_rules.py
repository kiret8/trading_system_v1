from __future__ import annotations

from dataclasses import dataclass, replace
from bisect import bisect_right
from zoneinfo import ZoneInfo
import pandas as pd

from .utils import prep, as_bool, make_setup_id
from .context import (
    candle_availability_times,
    infer_direction,
    latest_at_or_before,
)

SKOPJE = ZoneInfo("Europe/Skopje")
DEFAULT_XAUUSD_SL_BUFFER = 0.25
DEFAULT_TP1_MIN_R = 1.0
SSL_KINDS = frozenset({"PDL", "PWL", "EQL", "M15_EQL"})
BSL_KINDS = frozenset({"PDH", "PWH", "EQH", "M15_EQH"})


def _as_ns_ints(ts_values):
    import numpy as np
    arr = np.asarray(ts_values, dtype=np.int64)
    if arr.size == 0:
        return arr
    magnitude = int(np.abs(arr).max())
    if magnitude >= 10**17:
        return arr
    if magnitude >= 10**14:
        return arr * 1_000
    if magnitude >= 10**11:
        return arr * 1_000_000
    if magnitude >= 10**8:
        return arr * 1_000_000_000
    return arr


def _htf_bias_aligned(d1_direction, h4_direction):
    return bool(d1_direction and h4_direction and d1_direction == h4_direction)


def _setup_liquidity_kinds(direction: str):
    return SSL_KINDS if direction == "bullish" else BSL_KINDS


def _target_liquidity_kinds(direction: str):
    return BSL_KINDS if direction == "bullish" else SSL_KINDS


def _htf_context_state(d1_direction, h4_direction):
    """Classify H4 relative to the primary D1 context without hard-gating it."""
    if not d1_direction:
        return None
    if h4_direction == d1_direction:
        return "aligned"
    if h4_direction is None:
        return "neutral"
    return "retracement"


def _prior_range_median(values, window: int = 20):
    return pd.Series(values).rolling(window, min_periods=window).median().shift(1).to_numpy()


@dataclass(frozen=True)
class SMCSetup:
    setup_id: str
    direction: str
    setup_time: pd.Timestamp
    sweep_time: pd.Timestamp
    shift_time: pd.Timestamp
    entry_level: float
    entry_type: str
    fvg_low: float | None
    fvg_high: float | None
    ob_low: float | None
    ob_high: float | None
    sweep_level: float
    sweep_extreme: float
    tp1: float | None
    tp2: float | None
    tp3: float | None
    tp1_r: float | None
    tp2_r: float | None
    tp3_r: float | None
    metadata: dict


def _time_in_killzone(ts: pd.Timestamp) -> bool:
    local = pd.Timestamp(ts).tz_convert(SKOPJE)
    hm = local.hour * 60 + local.minute
    return (8 * 60 <= hm < 11 * 60) or (14 * 60 <= hm < 17 * 60)


def _confirmed_pivots(
    frame: pd.DataFrame,
    *,
    timeframe: str,
    left: int = 2,
    right: int = 2,
):
    """Return causally confirmed pivots as (available_at, pivot_at, price)."""
    x = prep(frame)
    availability_times = candle_availability_times(x["timestamp"], timeframe)
    highs: list[tuple[pd.Timestamp, pd.Timestamp, float]] = []
    lows: list[tuple[pd.Timestamp, pd.Timestamp, float]] = []
    for i in range(left, len(x) - right):
        hi = float(x.high.iat[i]); lo = float(x.low.iat[i])
        if hi >= float(x.high.iloc[i-left:i].max()) and hi >= float(x.high.iloc[i+1:i+right+1].max()):
            highs.append((availability_times[i + right], x.timestamp.iat[i], hi))
        if lo <= float(x.low.iloc[i-left:i].min()) and lo <= float(x.low.iloc[i+1:i+right+1].min()):
            lows.append((availability_times[i + right], x.timestamp.iat[i], lo))
    return highs, lows


def _eq_pools(pivots, kind: str, tolerance: float, source: str):
    rows: list[dict] = []
    last = None
    for available_at, pivot_at, level in pivots:
        if last is not None and abs(last[2] - level) <= tolerance:
            rows.append({
                "available_at": available_at,
                "kind": kind,
                "level": float((last[2] + level) / 2.0),
                "source": source,
                "pivot_at": pivot_at,
            })
        last = (available_at, pivot_at, level)
    return rows


def build_liquidity_pools(d1: pd.DataFrame, h1: pd.DataFrame, m15: pd.DataFrame, *, eq_tolerance: float = 0.50) -> pd.DataFrame:
    """Causal BSL/SSL pools from PDH/PDL, PWH/PWL and H1/M15 EQH/EQL."""
    d = prep(d1); h = prep(h1); m = prep(m15)
    rows: list[dict] = []
    for i in range(1, len(d)):
        rows.append({"available_at": d.timestamp.iat[i], "kind": "PDH", "level": float(d.high.iat[i-1]), "source": "previous_day"})
        rows.append({"available_at": d.timestamp.iat[i], "kind": "PDL", "level": float(d.low.iat[i-1]), "source": "previous_day"})
    week = d.set_index("timestamp").resample("W-MON", label="left", closed="left").agg({"high": "max", "low": "min"}).dropna()
    for i in range(1, len(week)):
        ts = pd.Timestamp(week.index[i], tz="UTC") if pd.Timestamp(week.index[i]).tzinfo is None else pd.Timestamp(week.index[i])
        rows.append({"available_at": ts, "kind": "PWH", "level": float(week.high.iat[i-1]), "source": "previous_week"})
        rows.append({"available_at": ts, "kind": "PWL", "level": float(week.low.iat[i-1]), "source": "previous_week"})
    h_highs, h_lows = _confirmed_pivots(h, timeframe="H1")
    m_highs, m_lows = _confirmed_pivots(m, timeframe="M15")
    rows.extend(_eq_pools(h_highs, "EQH", eq_tolerance, "h1_equal_highs"))
    rows.extend(_eq_pools(h_lows, "EQL", eq_tolerance, "h1_equal_lows"))
    rows.extend(_eq_pools(m_highs, "M15_EQH", eq_tolerance, "m15_equal_highs"))
    rows.extend(_eq_pools(m_lows, "M15_EQL", eq_tolerance, "m15_equal_lows"))
    if not rows:
        return pd.DataFrame(columns=["available_at", "kind", "level", "source"])
    out = pd.DataFrame(rows)
    out["available_at"] = pd.to_datetime(out["available_at"], utc=True)
    return out.sort_values(["available_at", "kind", "level"]).drop_duplicates(["available_at", "kind", "level"]).reset_index(drop=True)


def _structure_bias_from_pivots(ts, highs, lows) -> str | None:
    t = pd.Timestamp(ts)
    ht = [r[0] for r in highs]; lt = [r[0] for r in lows]
    hi = bisect_right(ht, t); li = bisect_right(lt, t)
    if hi >= 2 and li >= 2:
        hh = highs[hi-1][2] > highs[hi-2][2]
        hl = lows[li-1][2] > lows[li-2][2]
        lh = highs[hi-1][2] < highs[hi-2][2]
        ll = lows[li-1][2] < lows[li-2][2]
        if hh and hl: return "bullish"
        if lh and ll: return "bearish"
    return None


def _latest_htf_bias(ts, d1, h4, h1, pivots, d1_feature=None, h4_feature=None, h1_feature=None):
    vals = {}
    for tf, raw, feat in (("D1", d1, d1_feature), ("H4", h4, h4_feature), ("H1", h1, h1_feature)):
        d = None
        if feat is not None and not feat.empty:
            d = infer_direction(latest_at_or_before(feat, ts, timeframe=tf))
        if not d:
            d = _structure_bias_from_pivots(ts, *pivots[tf])
        vals[tf] = d
    return vals


def _swing_range_at(ts, h4, d1, *, h4_pivots=None):
    highs, lows = (
        h4_pivots
        if h4_pivots is not None
        else _confirmed_pivots(h4, timeframe="H4")
    )
    t = pd.Timestamp(ts)
    ht = [r[0] for r in highs]; lt = [r[0] for r in lows]
    hi = bisect_right(ht, t); li = bisect_right(lt, t)
    if hi >= 1 and li >= 1:
        return float(highs[hi-1][2]), float(lows[li-1][2]), "H4_confirmed_pivots"
    prior = d1[d1.timestamp <= t]
    if len(prior) >= 20:
        return float(prior.high.tail(20).max()), float(prior.low.tail(20).min()), "D1_20bar_fallback"
    return None, None, None


def _premium_discount(price: float, swing_high: float | None, swing_low: float | None):
    if swing_high is None or swing_low is None or swing_high <= swing_low:
        return None
    return (float(price) - float(swing_low)) / (float(swing_high) - float(swing_low))


def _wick_sweep(row, level: float, direction: str, min_wick_body_ratio: float = 1.0):
    o, h, l, c = map(float, (row.open, row.high, row.low, row.close))
    body = abs(c - o)
    if direction == "bullish":
        wick = min(o, c) - l
        return l < level and c > level and wick >= body * min_wick_body_ratio, l
    wick = h - max(o, c)
    return h > level and c < level and wick >= body * min_wick_body_ratio, h


def _fvg_at(x: pd.DataFrame, i: int, direction: str):
    if i < 2: return None
    a = x.iloc[i - 2]; c = x.iloc[i]
    if direction == "bullish" and float(c.low) > float(a.high): return (float(a.high), float(c.low))
    if direction == "bearish" and float(c.high) < float(a.low): return (float(c.high), float(a.low))
    return None


def _displacement(x: pd.DataFrame, i: int, direction: str):
    if i < 20: return False
    r = x.iloc[i]
    rng = float(r.high) - float(r.low); body = abs(float(r.close) - float(r.open))
    if rng <= 0 or body / rng < 0.60: return False
    med = float((x.high - x.low).iloc[i-20:i].median())
    if med <= 0 or rng < med * 1.20: return False
    return float(r.close) > float(r.open) if direction == "bullish" else float(r.close) < float(r.open)


def _find_order_block(x: pd.DataFrame, shift_i: int, direction: str, lookback: int = 4):
    start = max(0, shift_i - lookback)
    for i in range(shift_i - 1, start - 1, -1):
        r = x.iloc[i]; o, h, l, c = map(float, (r.open, r.high, r.low, r.close))
        if direction == "bullish" and c < o: return l, h, i
        if direction == "bearish" and c > o: return l, h, i
    return None


def _sweep_stop(sweep_extreme: float, direction: str, buffer_price: float = DEFAULT_XAUUSD_SL_BUFFER) -> float:
    """Structural SMC stop: beyond the M5 sweep extreme with a price buffer."""
    if buffer_price < 0:
        raise ValueError("buffer_price must be non-negative")
    return (
        float(sweep_extreme) - float(buffer_price)
        if direction == "bullish"
        else float(sweep_extreme) + float(buffer_price)
    )


def _fvg_entry_price(fvg, direction: str, fraction: float) -> float:
    """Map 0..1 across an FVG from proximal retracement edge to distal edge."""
    f = float(fraction)
    if not 0.0 <= f <= 1.0:
        raise ValueError("fvg entry fraction must be between 0 and 1")
    zone_low, zone_high = map(float, fvg)
    width = zone_high - zone_low
    # A bullish retracement enters the gap from above; a bearish retracement
    # enters it from below. Thus 0% is always the first/proximal edge touched.
    if direction == "bullish":
        return zone_high - width * f
    return zone_low + width * f


def _entry_candidates(fvg, order_block, direction: str):
    """Return deterministic entry candidates known at the displacement bar."""
    candidates = {
        "fvg_origin": _fvg_entry_price(fvg, direction, 0.0),
        "fvg_ce": _fvg_entry_price(fvg, direction, 0.50),
    }
    if order_block is not None:
        ob_low, ob_high, _ = order_block
        candidates["order_block"] = (ob_low + ob_high) * 0.50
    return candidates

def _latest_prior_structure_levels(pivots, ts, direction, entry):
    t = pd.Timestamp(ts)
    vals = [r[2] for r in pivots[:bisect_right([r[0] for r in pivots], t)]]
    if direction == "bullish":
        vals = sorted(v for v in vals if v > entry)
        return vals[0] if vals else None
    vals = sorted((v for v in vals if v < entry), reverse=True)
    return vals[0] if vals else None


def _next_major_liquidity(pools: pd.DataFrame, ts, direction, entry):
    t = pd.Timestamp(ts); sub = pools[pools.available_at <= t]
    if direction == "bullish":
        vals = [float(r.level) for r in sub.itertuples() if r.kind in {"PDH","PWH","EQH","M15_EQH"} and float(r.level) > entry]
        return min(vals) if vals else None
    vals = [float(r.level) for r in sub.itertuples() if r.kind in {"PDL","PWL","EQL","M15_EQL"} and float(r.level) < entry]
    return max(vals) if vals else None


def _m5_limit_fill(m5: pd.DataFrame, start_ts, entry: float, max_bars: int):
    # The order exists after the FVG bar closes, so that bar cannot fill it.
    pos = int(m5.timestamp.searchsorted(pd.Timestamp(start_ts), side="right"))
    end = min(len(m5), pos + int(max_bars))
    for i in range(pos, end):
        r = m5.iloc[i]
        if float(r.low) <= entry <= float(r.high): return r.timestamp
    return None


def _last_valid_swings_after(ts, pivots):
    """Return most recent causally confirmed opposite-side pivots after timestamp."""
    t = pd.Timestamp(ts)
    highs, lows = pivots
    h = [r for r in highs if r[0] <= t and r[1] >= ts]
    l = [r for r in lows if r[0] <= t and r[1] >= ts]
    return h[-1] if h else None, l[-1] if l else None


def _m5_mss_after_sweep(m5: pd.DataFrame, sweep_i: int, direction: str, pivots, max_bars: int = 12):
    """Causal MSS/CHoCH: after sweep, break the latest valid post-sweep swing."""
    m5 = prep(m5)
    highs, lows = pivots
    ht = [r[0] for r in highs]; lt = [r[0] for r in lows]
    start = sweep_i + 1
    end = min(len(m5), start + int(max_bars))
    for j in range(start, end):
        t = m5.timestamp.iat[j]
        if direction == "bullish":
            available_highs = [r for r in highs if r[0] <= t and r[1] > m5.timestamp.iat[sweep_i]]
            if not available_highs: continue
            pivot = available_highs[-1]
            if float(m5.close.iat[j]) > float(pivot[2]):
                return j, pivot
        else:
            available_lows = [r for r in lows if r[0] <= t and r[1] > m5.timestamp.iat[sweep_i]]
            if not available_lows: continue
            pivot = available_lows[-1]
            if float(m5.close.iat[j]) < float(pivot[2]):
                return j, pivot
    return None, None




class _PivotCache:
    """Compact causal pivot index used by the SMC hot path.

    Rows are ordered by confirmation/availability time.  Prefix maxima over
    pivot timestamps let the MSS query retrieve the most recently formed pivot
    visible by a bar without assuming that ``pivot_ns`` itself is sorted.
    """
    __slots__ = ("available_ns", "pivot_ns", "prices", "prefix_max_pivot_ns", "prefix_max_idx")

    def __init__(self, pivots):
        import numpy as np
        if not pivots:
            self.available_ns = pd.Series([], dtype="datetime64[ns, UTC]").array.asi8
            self.pivot_ns = pd.Series([], dtype="datetime64[ns, UTC]").array.asi8
            self.prices = np.empty(0, dtype=float)
            self.prefix_max_pivot_ns = np.empty(0, dtype=np.int64)
            self.prefix_max_idx = np.empty(0, dtype=np.int64)
            return
        rows = sorted(((pd.Timestamp(r[0]).value, pd.Timestamp(r[1]).value, float(r[2])) for r in pivots), key=lambda z: (z[0], z[1]))
        self.available_ns = np.fromiter((r[0] for r in rows), dtype=np.int64, count=len(rows))
        self.pivot_ns = np.fromiter((r[1] for r in rows), dtype=np.int64, count=len(rows))
        self.prices = np.fromiter((r[2] for r in rows), dtype=float, count=len(rows))
        # Prefix maximum by pivot formation time.  This is deliberately not
        # based on row position because a cache is sorted by confirmation time.
        self.prefix_max_pivot_ns = np.empty(len(rows), dtype=np.int64)
        self.prefix_max_idx = np.empty(len(rows), dtype=np.int64)
        best_idx = 0
        best_pivot = int(self.pivot_ns[0])
        for i in range(len(rows)):
            cur = int(self.pivot_ns[i])
            if i == 0 or cur > best_pivot:
                best_idx = i
                best_pivot = cur
            self.prefix_max_pivot_ns[i] = best_pivot
            self.prefix_max_idx[i] = best_idx


def _direction_arrays_at_times(times, raw, feature, pivot_cache, *, timeframe=None):
    """Return causal direction arrays, feature-first with pivot fallback."""
    import numpy as np

    times = _as_ns_ints(times)
    out = np.empty(len(times), dtype=object)
    out[:] = None
    def apply_source(source):
        if source is None or source.empty or "timestamp" not in source.columns:
            return
        x = source.copy()
        x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
        x = x.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
        source_times = (
            candle_availability_times(x["timestamp"], timeframe)
            if timeframe is not None
            else x["timestamp"]
        )
        src_ns = _as_ns_ints(source_times.asi8)
        pos = np.searchsorted(src_ns, times, side="right") - 1
        valid = pos >= 0
        for idx in np.flatnonzero(valid):
            if out[idx] is not None:
                continue
            d = infer_direction(x.iloc[int(pos[idx])])
            if d:
                out[idx] = d
    apply_source(feature)
    apply_source(raw)

    if pivot_cache is not None and len(pivot_cache.available_ns):
        pos = np.searchsorted(pivot_cache.available_ns, times, side="right") - 1
        valid = (pos >= 1)
        for idx in np.flatnonzero(valid):
            if out[idx] is not None:
                continue
            j = int(pos[idx])
            if pivot_cache.prices[j] > pivot_cache.prices[j-1]:
                out[idx] = "bullish"
            elif pivot_cache.prices[j] < pivot_cache.prices[j-1]:
                out[idx] = "bearish"
    return out


def _liquidity_sweep_flags_at_times(times, raw, feature, *, timeframe=None):
    import numpy as np
    times = _as_ns_ints(times)
    out = np.zeros(len(times), dtype=bool)
    for source in (feature, raw):
        if source is None or source.empty or "timestamp" not in source.columns:
            continue
        x = source.copy()
        x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
        x = x.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
        source_times = (
            candle_availability_times(x["timestamp"], timeframe)
            if timeframe is not None
            else x["timestamp"]
        )
        src_ns = _as_ns_ints(source_times.asi8)
        pos = np.searchsorted(src_ns, times, side="right") - 1
        for idx in np.flatnonzero(pos >= 0):
            row = x.iloc[int(pos[idx])]
            out[idx] = out[idx] or any(
                ("SWEEP" in str(column).upper() or "LIQUIDITY" in str(column).upper())
                and as_bool(value)
                for column, value in row.items()
            )
    return out


def _latest_two_available(cache: _PivotCache, ts_ns: int):
    import numpy as np
    if cache is None or len(cache.available_ns) < 2:
        return None, None
    j = int(np.searchsorted(cache.available_ns, ts_ns, side="right") - 1)
    if j < 1:
        return None, None
    return j, j - 1


def _swing_range_fast(ts_ns: int, h4_cache: _PivotCache, d1_cache: _PivotCache, d1: pd.DataFrame):
    import numpy as np
    if h4_cache is not None and len(h4_cache.available_ns):
        hi = int(np.searchsorted(h4_cache.available_ns, ts_ns, side="right") - 1)
        if hi >= 0:
            li = int(np.searchsorted(h4_cache.available_ns, ts_ns, side="right") - 1)
            if li >= 0:
                return float(h4_cache.prices[hi]), float(h4_cache.prices[li]), "H4_confirmed_pivots"
    # Conservative causal fallback, evaluated only for rare candidates.
    t = pd.Timestamp(ts_ns, tz="UTC")
    prior = d1[d1.timestamp <= t]
    if len(prior) >= 20:
        return float(prior.high.tail(20).max()), float(prior.low.tail(20).min()), "D1_20bar_fallback"
    return None, None, None


def _m5_mss_after_sweep_fast(m5_ts_ns, m5_close, sweep_i: int, direction: str, pivots: _PivotCache, max_bars: int = 12):
    """Deterministic causal MSS lookup after an M5 liquidity sweep.

    A pivot is eligible when its confirmation timestamp is at or before the bar and
    its formation time is strictly after the sweep.  Because availability and
    formation times are not guaranteed to be monotonic together, we evaluate each
    cached pivot directly instead of relying on a prefix-max shortcut.
    """
    import numpy as np
    if pivots is None or len(pivots.available_ns) == 0:
        return None, None
    ts = _as_ns_ints(m5_ts_ns)
    close = np.asarray(m5_close, dtype=float)
    start = int(sweep_i) + 1
    end = min(len(ts), start + int(max_bars))
    if start >= end:
        return None, None
    sweep_ns = int(ts[int(sweep_i)])

    for j in range(start, end):
        bar_ns = int(ts[j])
        chosen_idx = None
        chosen_pivot_ns = None
        for idx in range(len(pivots.available_ns)):
            available_ns = int(pivots.available_ns[idx])
            pivot_ns = int(pivots.pivot_ns[idx])
            if available_ns > bar_ns or pivot_ns <= sweep_ns:
                continue
            if chosen_pivot_ns is None or pivot_ns > chosen_pivot_ns:
                chosen_idx = idx
                chosen_pivot_ns = pivot_ns
        if chosen_idx is None:
            continue
        price = float(pivots.prices[chosen_idx])
        if direction == "bullish" and close[j] > price:
            return j, chosen_idx
        if direction == "bearish" and close[j] < price:
            return j, chosen_idx
    return None, None


def _latest_prior_structure_fast(cache: _PivotCache, ts_ns: int, direction: str, entry: float):
    import numpy as np
    if cache is None or len(cache.available_ns) == 0:
        return None
    end = int(np.searchsorted(cache.available_ns, ts_ns, side="right"))
    vals = cache.prices[:end]
    if direction == "bullish":
        x = vals[vals > entry]
        return float(x.min()) if len(x) else None
    x = vals[vals < entry]
    return float(x.max()) if len(x) else None


def _nearest_structure_fast(caches, ts_ns: int, direction: str, entry: float, *, minimum=None):
    candidates = []
    for cache in caches:
        level = _latest_prior_structure_fast(cache, ts_ns, direction, entry)
        if level is None:
            continue
        if minimum is not None:
            if direction == "bullish" and level <= minimum:
                continue
            if direction == "bearish" and level >= minimum:
                continue
        candidates.append(level)
    if not candidates:
        return None
    return min(candidates) if direction == "bullish" else max(candidates)


def _validate_targets(direction: str, entry: float, risk: float, tp1, tp2, tp3, *, min_tp1_r: float = DEFAULT_TP1_MIN_R):
    """Validate SMC targets: TP1 required; TP2/TP3 optional; TP3 requires TP2."""
    if risk <= 0:
        return None, None, None, "zero_or_invalid_risk"
    if min_tp1_r < 0:
        return None, None, None, "invalid_min_tp1_r"
    if tp1 is None:
        return None, None, None, "tp1_missing"
    if direction == "bullish":
        r = lambda target: (target - entry) / risk
        ahead = lambda left, right: left > right
    else:
        r = lambda target: (entry - target) / risk
        ahead = lambda left, right: left < right
    tp1_r = r(tp1)
    tp2_r = r(tp2) if tp2 is not None else None
    tp3_r = r(tp3) if tp3 is not None else None
    if not ahead(tp1, entry):
        return tp1_r, tp2_r, tp3_r, "tp1_behind_entry"
    if tp1_r < min_tp1_r:
        return tp1_r, tp2_r, tp3_r, "tp1_below_min_r"
    if tp2 is not None:
        if not ahead(tp2, entry):
            return tp1_r, tp2_r, tp3_r, "tp2_behind_entry"
        if not ahead(tp2, tp1):
            return tp1_r, tp2_r, tp3_r, "tp2_le_tp1" if direction == "bullish" else "tp2_ge_tp1"
    if tp3 is not None:
        if tp2 is None:
            return tp1_r, tp2_r, tp3_r, "tp3_requires_tp2"
        if not ahead(tp3, entry):
            return tp1_r, tp2_r, tp3_r, "tp3_behind_entry"
        if not ahead(tp3, tp2):
            return tp1_r, tp2_r, tp3_r, "tp3_le_tp2" if direction == "bullish" else "tp3_ge_tp2"
    return tp1_r, tp2_r, tp3_r, None


def _evaluate_optional_targets(direction: str, entry: float, risk: float, tp1, tp2, tp3, *, min_tp1_r: float = DEFAULT_TP1_MIN_R):
    """Evaluate fixed, entry-independent SMC targets against a specific entry.

    TP1 is mandatory and must be reward-side with TP1_R >= ``min_tp1_r``.
    TP2 and TP3 are optional. TP2, when supplied, must be beyond TP1. TP3, when
    supplied, requires TP2 and must be beyond TP2. TP3_R is descriptive only; it
    is never an execution gate.
    """
    def reward_ok(target):
        if target is None:
            return False
        return target > entry if direction == "bullish" else target < entry

    def r_multiple(target):
        return (target - entry) / risk if direction == "bullish" else (entry - target) / risk

    if risk <= 0:
        return {
            "tp1": None, "tp1_r": None, "tp1_available": False,
            "tp2": None, "tp2_r": None, "tp2_available": False,
            "tp3": None, "tp3_r": None, "tp3_available": False, "tp3_ge_3r": False,
            "rejection_reason": "zero_or_invalid_risk",
        }
    if min_tp1_r < 0:
        return {
            "tp1": None, "tp1_r": None, "tp1_available": False,
            "tp2": None, "tp2_r": None, "tp2_available": False,
            "tp3": None, "tp3_r": None, "tp3_available": False, "tp3_ge_3r": False,
            "rejection_reason": "invalid_min_tp1_r",
        }

    tp1_exists = tp1 is not None
    tp1_reward_side = bool(reward_ok(tp1))
    tp1_r = r_multiple(tp1) if tp1_reward_side else None
    tp1_available = bool(tp1_exists and tp1_reward_side and tp1_r is not None and tp1_r >= min_tp1_r)

    tp2_exists = tp2 is not None
    tp2_reward_side = bool(reward_ok(tp2))
    tp2_beyond_tp1 = bool(tp2_exists and tp1_available and (
        (direction == "bullish" and tp2 > tp1) or (direction == "bearish" and tp2 < tp1)
    ))
    tp2_available = bool(tp2_exists and tp2_reward_side and tp2_beyond_tp1)
    tp2_r = r_multiple(tp2) if tp2_available else None

    tp3_exists = tp3 is not None
    tp3_reward_side = bool(reward_ok(tp3))
    tp3_reference = tp2
    tp3_beyond_reference = bool(tp3_exists and tp2_exists and (
        (direction == "bullish" and tp3 > tp3_reference) or (direction == "bearish" and tp3 < tp3_reference)
    ))
    tp3_available = bool(tp3_exists and tp2_exists and tp3_reward_side and tp3_beyond_reference and tp1_available)
    tp3_r = r_multiple(tp3) if tp3_available else None
    tp3_ge_3r = bool(tp3_available and tp3_r >= 3.0)

    reason = None
    if not tp1_exists:
        reason = "tp1_missing"
    elif not tp1_reward_side:
        reason = "tp1_behind_entry"
    elif tp1_r is None or tp1_r < min_tp1_r:
        reason = "tp1_below_min_r"
    elif tp2_exists and not tp2_reward_side:
        reason = "tp2_behind_entry"
    elif tp2_exists and not tp2_beyond_tp1:
        reason = "tp2_not_beyond_tp1"
    elif tp3_exists and not tp2_exists:
        reason = "tp3_requires_tp2"
    elif tp3_exists and not tp3_reward_side:
        reason = "tp3_behind_entry"
    elif tp3_exists and not tp3_beyond_reference:
        reason = "tp3_not_beyond_tp2"

    return {
        "tp1": tp1 if tp1_available else None, "tp1_r": tp1_r, "tp1_available": tp1_available,
        "tp2": tp2 if tp2_available else None, "tp2_r": tp2_r, "tp2_available": tp2_available,
        "tp3": tp3 if tp3_available else None, "tp3_r": tp3_r, "tp3_available": tp3_available, "tp3_ge_3r": tp3_ge_3r,
        "rejection_reason": reason,
    }


def _entry_independent_targets(pools, direction: str, decision_ns: int, sweep_extreme: float,
                               m5_cache: _PivotCache, m15_cache: _PivotCache,
                               h1_cache: _PivotCache):
    """Legacy/canonical target materialization helper kept for historical diagnostics."""
    tp1 = _nearest_structure_fast((m5_cache, m15_cache), decision_ns, direction, sweep_extreme)
    tp2 = _nearest_structure_fast((m15_cache, h1_cache), decision_ns, direction,
                                  sweep_extreme, minimum=tp1)
    tp3 = None if tp2 is None else _next_major_liquidity_fast(
        pools, decision_ns, direction, sweep_extreme, minimum=tp2,
    )
    return tp1, tp2, tp3


def _select_smc_targets(pools, direction: str, decision_ns: int, entry: float,
                        m5_cache: _PivotCache, m15_cache: _PivotCache,
                        h1_cache: _PivotCache, *, fvg_low: float | None = None,
                        fvg_high: float | None = None, risk: float | None = None,
                        min_tp1_r: float = DEFAULT_TP1_MIN_R):
    """Select causal SMC targets from meaningful opposing structure.

    TP1 is the first confirmed opposing M5/M15 swing that is: (1) outside the
    entry FVG, (2) on the reward side, and (3) at or beyond the configured
    minimum TP1 R multiple when ``risk`` is supplied. This makes TP1 the first
    *viable* opposing swing rather than selecting a micro-swing that is then
    rejected for having insufficient R/R. TP2 uses the next larger H1 structure
    beyond TP1 and TP3 uses the next causal HTF liquidity beyond TP2 (or TP1 if
    TP2 is absent). No post-entry data is used.
    """
    if direction == "bullish":
        boundary = max(float(entry), float(fvg_high)) if fvg_high is not None else float(entry)
        if risk is not None and risk > 0 and min_tp1_r >= 0:
            boundary = max(boundary, float(entry) + float(risk) * float(min_tp1_r))
    else:
        boundary = min(float(entry), float(fvg_low)) if fvg_low is not None else float(entry)
        if risk is not None and risk > 0 and min_tp1_r >= 0:
            boundary = min(boundary, float(entry) - float(risk) * float(min_tp1_r))
    tp1 = _nearest_structure_fast((m5_cache, m15_cache), decision_ns, direction, boundary)
    tp2 = None if tp1 is None else _nearest_structure_fast(
        (h1_cache,), decision_ns, direction, entry, minimum=tp1,
    )
    tp3 = None if tp2 is None else _next_major_liquidity_fast(
        pools, decision_ns, direction, entry, minimum=tp2,
    )
    return tp1, tp2, tp3


def _next_major_liquidity_fast(pools: pd.DataFrame, ts_ns: int, direction: str, entry: float, *, minimum=None):
    import numpy as np
    if pools.empty:
        return None
    avail_ns = _as_ns_ints(pools["available_at"].array.asi8)
    end = int(np.searchsorted(avail_ns, ts_ns, side="right"))
    sub = pools.iloc[:end]
    if direction == "bullish":
        floor = entry if minimum is None else minimum
        mask = sub["kind"].isin(_target_liquidity_kinds(direction)) & (sub["level"].astype(float) > floor)
        vals = sub.loc[mask, "level"].astype(float).to_numpy()
        return float(vals.min()) if len(vals) else None
    ceiling = entry if minimum is None else minimum
    mask = sub["kind"].isin(_target_liquidity_kinds(direction)) & (sub["level"].astype(float) < ceiling)
    vals = sub.loc[mask, "level"].astype(float).to_numpy()
    return float(vals.max()) if len(vals) else None


SMC_LIQUIDITY_PRIORITY = {
    "PWH": 4, "PWL": 4,
    "PDH": 3, "PDL": 3,
    "EQH": 2, "EQL": 2,
    "M15_EQH": 1, "M15_EQL": 1,
}


def _smc_execution_event_key(setup: SMCSetup):
    """Return the execution-event identity used to prevent same-event risk stacking."""
    fill_ts = setup.metadata.get("m5_fill_time")
    if fill_ts is None:
        return None
    try:
        fill_ts = pd.Timestamp(fill_ts)
        entry = round(float(setup.entry_level), 6)
    except (TypeError, ValueError):
        return None
    return (fill_ts, str(setup.direction), entry)


def _smc_arbiter_rank(setup: SMCSetup):
    """Deterministic candidate ordering for one execution event.

    Primary criterion is the already-validated TP1_R because all candidates in an
    overlap share the same direction, execution event and entry price. Liquidity
    hierarchy, then sweep depth, are tie-breakers; setup_id makes exact ties stable.
    """
    kind = str(setup.metadata.get("liquidity_kind", ""))
    liquidity_rank = SMC_LIQUIDITY_PRIORITY.get(kind, 0)
    tp1_r = -float("inf") if setup.tp1_r is None else float(setup.tp1_r)
    sweep_depth = abs(float(setup.entry_level) - float(setup.sweep_extreme))
    return (tp1_r, liquidity_rank, sweep_depth, str(setup.setup_id))


def _resolve_smc_execution_overlaps(setups: list[SMCSetup], *, diagnostics: dict | None = None) -> list[SMCSetup]:
    """Keep one SMC setup per exact execution event and record discarded candidates."""
    groups: dict[tuple, list[SMCSetup]] = {}
    passthrough: list[SMCSetup] = []
    for setup in setups:
        key = _smc_execution_event_key(setup)
        if key is None:
            passthrough.append(setup)
        else:
            groups.setdefault(key, []).append(setup)

    selected: list[SMCSetup] = list(passthrough)
    overlap_events = 0
    discarded = 0
    rejections: list[dict] = []

    for key, candidates in groups.items():
        winner = max(candidates, key=_smc_arbiter_rank)
        selected.append(replace(
            winner,
            metadata={
                **winner.metadata,
                "execution_event_key": f"{key[0].isoformat()}|{key[1]}|{key[2]:.6f}",
                "arbiter_selected": True,
                "arbiter_rule": "max_tp1_r|liquidity_priority_tiebreak|sweep_depth_tiebreak|setup_id",
                "arbiter_liquidity_priority": SMC_LIQUIDITY_PRIORITY.get(str(winner.metadata.get("liquidity_kind", "")), 0),
            },
        ))
        if len(candidates) <= 1:
            continue
        overlap_events += 1
        discarded += len(candidates) - 1
        for loser in candidates:
            if loser.setup_id == winner.setup_id:
                continue
            rejections.append({
                "execution_event_key": f"{key[0].isoformat()}|{key[1]}|{key[2]:.6f}",
                "selected_setup_id": winner.setup_id,
                "discarded_setup_id": loser.setup_id,
                "selected_liquidity_kind": winner.metadata.get("liquidity_kind"),
                "discarded_liquidity_kind": loser.metadata.get("liquidity_kind"),
                "selected_tp1_r": winner.tp1_r,
                "discarded_tp1_r": loser.tp1_r,
            })

    if diagnostics is not None:
        diagnostics["arbiter_execution_events"] = len(groups)
        diagnostics["arbiter_overlapping_events"] = overlap_events
        diagnostics["arbiter_discarded_setups"] = discarded
        diagnostics["arbiter_rejections"] = rejections

    return selected



def generate_smc_setups(
    *, d1, h4, h1, m15, m5,
    d1_feature=None, h4_feature=None, h1_feature=None,
    smc_h4=None, smc_h1=None, smc_m15=None, smc_m5=None,
    structure_h4=None, structure_h1=None, structure_m15=None, structure_m5=None,
    eq_tolerance: float = 0.50,
    fvg_entry_fraction: float = 0.0,
    entry_model: str = "fvg_origin",
    stop_buffer_price: float = DEFAULT_XAUUSD_SL_BUFFER,
    min_tp1_r: float = DEFAULT_TP1_MIN_R,
    max_setup_m15_bars: int = 8,
    max_m5_confirmation_bars: int = 24,
    max_execution_m5_bars: int = 36,
    killzones_only: bool = False,
    diagnostics: dict | None = None,
    pre_entry_candidates: list[dict] | None = None,
    stop_after_pre_entry: bool = False,
) -> list[SMCSetup]:
    """Full causal SMC chain with a vectorized/indexed hot path.

    D1/H4 = bias; H1/M15 = liquidity/location; M5 = sweep -> MSS/CHoCH ->
    displacement+FVG -> 0% FVG origin limit fill by default.

    V33.20 keeps the causal chain and applies:
    FVG-origin entry at the proximal 0% boundary, structural sweep SL + XAUUSD
    price buffer, TP1-required target selection from causal M5/M15 opposing
    structure, optional TP2, and TP3 only when TP2 exists.

    V33.13 performance work removes repeated full-dataframe scans:
    pivot/bias arrays, M5 killzone flags, M5 timestamp lookup and 20-bar range
    medians are precomputed once. This is an execution-performance change only.
    """
    import numpy as np
    if entry_model not in {"fvg_origin", "fvg_ce", "order_block"}:
        raise ValueError("entry_model must be one of: fvg_origin, fvg_ce, order_block")
    if stop_buffer_price < 0:
        raise ValueError("stop_buffer_price must be non-negative")
    if min_tp1_r < 0:
        raise ValueError("min_tp1_r must be non-negative")
    D1, H4, H1, M15, M5 = map(prep, (d1, h4, h1, m15, m5))
    pools = build_liquidity_pools(D1, H1, M15, eq_tolerance=eq_tolerance)
    diag = {k: 0 for k in (
        "liquidity_candidate_m15", "htf_bias_candidates", "d1_context_valid", "h4_context_valid",
        "htf_alignment", "htf_retracement", "htf_liquidity_sweep", "m15_location",
        "m5_killzone", "m5_sweep", "mss_choch", "fvg_displacement", "premium_discount",
        "entry_valid", "tp1_valid", "tp2_available", "tp3_available", "tp3_ge_3r",
        "m5_fill", "m5_fill_misses", "seen_sweep_skips", "seen_pool_skips",
        "m5_killzone_no_sweep", "mss_no_shift", "fvg_no_displacement",
        "fvg_no_displacement_bar", "fvg_displacement_without_gap",
        "entry_model_missing", "swing_range_invalid", "premium_discount_invalid",
        "premium_discount_rejected", "stop_invalid", "zero_risk", "target_rejections",
        "setup_id_collisions", "final_setups"
    )}
    diag["rr_rejections"] = []
    diag["funnel_rejections"] = []
    if pools.empty:
        if diagnostics is not None:
            diagnostics.update(diag)
        return []

    d1_highs, d1_lows = _confirmed_pivots(D1, timeframe="D1")
    h4_highs, h4_lows = _confirmed_pivots(H4, timeframe="H4")
    h1_highs, h1_lows = _confirmed_pivots(H1, timeframe="H1")
    m15_highs, m15_lows = _confirmed_pivots(M15, timeframe="M15")
    m5_highs, m5_lows = _confirmed_pivots(M5, timeframe="M5")

    d1_high_cache, d1_low_cache = _PivotCache(d1_highs), _PivotCache(d1_lows)
    h4_high_cache, h4_low_cache = _PivotCache(h4_highs), _PivotCache(h4_lows)
    h1_high_cache, h1_low_cache = _PivotCache(h1_highs), _PivotCache(h1_lows)
    m15_high_cache, m15_low_cache = _PivotCache(m15_highs), _PivotCache(m15_lows)
    m5_high_cache, m5_low_cache = _PivotCache(m5_highs), _PivotCache(m5_lows)

    # Use a single latest-pivot cache for directional structure fallback.
    def bias_from_pair(high_cache, low_cache, ts_ns):
        if len(high_cache.available_ns) < 2 or len(low_cache.available_ns) < 2:
            return None
        ih = int(np.searchsorted(high_cache.available_ns, ts_ns, side="right") - 1)
        il = int(np.searchsorted(low_cache.available_ns, ts_ns, side="right") - 1)
        if ih < 1 or il < 1:
            return None
        hh = high_cache.prices[ih] > high_cache.prices[ih - 1]
        hl = low_cache.prices[il] > low_cache.prices[il - 1]
        lh = high_cache.prices[ih] < high_cache.prices[ih - 1]
        ll = low_cache.prices[il] < low_cache.prices[il - 1]
        if hh and hl:
            return "bullish"
        if lh and ll:
            return "bearish"
        return None

    m15_ts_ns = _as_ns_ints(M15["timestamp"].array.asi8)
    m5_ts_ns = _as_ns_ints(M5["timestamp"].array.asi8)
    m15_low = M15["low"].astype(float).to_numpy()
    m15_high = M15["high"].astype(float).to_numpy()
    m5_open = M5["open"].astype(float).to_numpy()
    m5_high = M5["high"].astype(float).to_numpy()
    m5_low = M5["low"].astype(float).to_numpy()
    m5_close = M5["close"].astype(float).to_numpy()
    m5_range = m5_high - m5_low
    m5_body = np.abs(m5_close - m5_open)
    range_median20 = _prior_range_median(m5_range)
    if killzones_only:
        local = pd.to_datetime(M5["timestamp"], utc=True).dt.tz_convert(SKOPJE)
        mins = local.dt.hour.to_numpy(dtype=int) * 60 + local.dt.minute.to_numpy(dtype=int)
        m5_kz = ((mins >= 8 * 60) & (mins < 11 * 60)) | ((mins >= 14 * 60) & (mins < 17 * 60))
    else:
        m5_kz = np.ones(len(M5), dtype=bool)

    # Feature-first D1/H4 bias is resolved once for all M15 bars.
    d1_dir = _direction_arrays_at_times(
        m15_ts_ns, D1, d1_feature, _PivotCache(d1_highs + []), timeframe="D1"
    )
    h4_dir = _direction_arrays_at_times(
        m15_ts_ns, H4, h4_feature, _PivotCache(h4_highs + []), timeframe="H4"
    )
    h4_sweep = _liquidity_sweep_flags_at_times(
        m15_ts_ns, H4, h4_feature, timeframe="H4"
    )
    # Replace generic pivot fallback from a single-side cache with true swing-pair fallback.
    for arr, high_cache, low_cache in ((d1_dir, d1_high_cache, d1_low_cache), (h4_dir, h4_high_cache, h4_low_cache)):
        for idx in np.flatnonzero(pd.isna(arr)):
            arr[idx] = bias_from_pair(high_cache, low_cache, int(m15_ts_ns[idx]))

    pool_ts_ns = _as_ns_ints(pools["available_at"].array.asi8)
    pool_levels = pools["level"].astype(float).to_numpy()
    pool_kinds = pools["kind"].astype(str).to_numpy()
    pool_sources = pools["source"].astype(str).to_numpy()
    pool_dirs = np.where(np.isin(pool_kinds, list(SSL_KINDS)), "bullish", "bearish")

    out = []
    seen_sweeps: set[tuple[pd.Timestamp, str, str, float]] = set()
    seen_pools: set[tuple[str, str, float]] = set()

    for i in range(2, len(M15) - 1):
        loc_ts_ns = int(m15_ts_ns[i])
        pool_end = int(np.searchsorted(pool_ts_ns, loc_ts_ns, side="right"))
        pool_start = max(0, pool_end - 40)
        if pool_end <= pool_start:
            continue
        diag["liquidity_candidate_m15"] += pool_end - pool_start
        sl = slice(pool_start, pool_end)
        level_vec = pool_levels[sl]
        overlap = (m15_low[i] <= level_vec) & (m15_high[i] >= level_vec)
        d1_context = d1_dir[i]
        h4_context = h4_dir[i]
        if not d1_context:
            continue
        diag["htf_bias_candidates"] += 1
        diag["d1_context_valid"] += 1
        h4_state = _htf_context_state(d1_context, h4_context)
        diag["h4_context_valid"] += 1
        if h4_sweep[i]:
            diag["htf_liquidity_sweep"] += 1
        if h4_state == "aligned":
            diag["htf_alignment"] += 1
        elif h4_state == "retracement":
            diag["htf_retracement"] += 1
        bias_dir = d1_context
        expected_kinds = _setup_liquidity_kinds(d1_context)
        match = overlap & np.isin(pool_kinds[sl], list(expected_kinds))
        n_match = int(match.sum())
        diag["m15_location"] += n_match
        if n_match == 0:
            continue

        local_indices = np.flatnonzero(match) + pool_start
        for pidx in local_indices:
            kind = str(pool_kinds[pidx])
            direction = str(pool_dirs[pidx])
            level = float(pool_levels[pidx])
            source = str(pool_sources[pidx])
            level_key = (source, kind, round(level, 4))
            if level_key in seen_pools:
                diag["seen_pool_skips"] += 1
                continue

            start = int(np.searchsorted(m5_ts_ns, loc_ts_ns, side="left"))
            end = min(len(M5), start + max(1, int(max_setup_m15_bars) * 3 + int(max_m5_confirmation_bars)))
            if end <= start:
                continue
            lows = m5_low[start:end]
            highs = m5_high[start:end]
            closes = m5_close[start:end]
            opens = m5_open[start:end]
            bodies = m5_body[start:end]
            if direction == "bullish":
                wick = np.minimum(opens, closes) - lows
                mask = m5_kz[start:end] & (lows < level) & (closes > level) & (wick >= bodies)
            else:
                wick = highs - np.maximum(opens, closes)
                mask = m5_kz[start:end] & (highs > level) & (closes < level) & (wick >= bodies)
            hits = np.flatnonzero(mask)
            if len(hits) == 0:
                diag["m5_killzone_no_sweep"] += 1
                continue
            diag["m5_killzone"] += 1
            sweep_i = start + int(hits[0])
            sweep_ts = pd.Timestamp(M5["timestamp"].iat[sweep_i])
            sweep_extreme = float(m5_low[sweep_i] if direction == "bullish" else m5_high[sweep_i])
            sweep_key = (sweep_ts, direction, kind, round(level, 4))
            if sweep_key in seen_sweeps:
                diag["seen_sweep_skips"] += 1
                continue
            seen_sweeps.add(sweep_key)
            diag["m5_sweep"] += 1

            shift_i, broken_pivot_idx = _m5_mss_after_sweep_fast(m5_ts_ns, m5_close, sweep_i, direction,
                                                                  m5_high_cache if direction == "bullish" else m5_low_cache,
                                                                  max_m5_confirmation_bars)
            if shift_i is None:
                diag["mss_no_shift"] += 1
                diag["funnel_rejections"].append({
                    "stage": "mss",
                    "reason": "no_mss_shift",
                    "setup_timestamp": pd.Timestamp(M15["timestamp"].iat[i]),
                    "direction": direction,
                    "liquidity_kind": kind,
                    "liquidity_level": level,
                    "liquidity_source": source,
                    "sweep_time": sweep_ts,
                    "sweep_extreme": sweep_extreme,
                })
                continue
            shift_ts = pd.Timestamp(M5["timestamp"].iat[shift_i])
            diag["mss_choch"] += 1
            broken_pivot_price = float((m5_high_cache if direction == "bullish" else m5_low_cache).prices[broken_pivot_idx])
            broken_pivot_time = pd.Timestamp((m5_high_cache if direction == "bullish" else m5_low_cache).pivot_ns[broken_pivot_idx], tz="UTC")

            fvg_i = None
            fvg = None
            displacement_found = False
            fvg_probe = []
            j_end = min(len(M5), shift_i + 3)
            for j in range(shift_i, j_end):
                probe = {
                    "bar_time": pd.Timestamp(M5["timestamp"].iat[j]),
                    "body_ratio": None,
                    "range_ratio": None,
                    "directional": False,
                    "displacement": False,
                    "gap_overlap": None,
                }
                if j < 2 or not np.isfinite(range_median20[j]) or m5_range[j] <= 0:
                    fvg_probe.append(probe)
                    continue
                body_ratio = float(m5_body[j] / m5_range[j])
                range_ratio = float(m5_range[j] / range_median20[j])
                directional = bool(m5_close[j] > m5_open[j] if direction == "bullish" else m5_close[j] < m5_open[j])
                displacement = bool(body_ratio >= 0.60 and range_ratio >= 1.20 and directional)
                probe["body_ratio"] = body_ratio
                probe["range_ratio"] = range_ratio
                probe["directional"] = directional
                probe["displacement"] = displacement
                a = j - 2
                if direction == "bullish":
                    probe["gap_overlap"] = float(max(0.0, m5_high[a] - m5_low[j]))
                else:
                    probe["gap_overlap"] = float(max(0.0, m5_high[j] - m5_low[a]))
                fvg_probe.append(probe)
                if not displacement:
                    continue
                displacement_found = True
                if direction == "bullish" and m5_low[j] > m5_high[a]:
                    fvg = (float(m5_high[a]), float(m5_low[j]))
                elif direction == "bearish" and m5_high[j] < m5_low[a]:
                    fvg = (float(m5_high[j]), float(m5_low[a]))
                else:
                    fvg = None
                if fvg is not None:
                    fvg_i = j
                    break
            if fvg is None:
                diag["fvg_no_displacement"] += 1
                directional_probes = [p for p in fvg_probe if p["directional"] and p["body_ratio"] is not None and p["range_ratio"] is not None]
                displacement_probes = [p for p in fvg_probe if p["displacement"]]
                best_near_displacement = None
                best_displacement_score = None
                if directional_probes:
                    best_near_displacement = max(
                        directional_probes,
                        key=lambda p: min(p["body_ratio"] / 0.60, p["range_ratio"] / 1.20)
                    )
                    best_displacement_score = float(
                        min(best_near_displacement["body_ratio"] / 0.60, best_near_displacement["range_ratio"] / 1.20)
                    )
                best_gap_probe = min(displacement_probes, key=lambda p: p["gap_overlap"]) if displacement_probes else None
                diag["funnel_rejections"].append({
                    "stage": "fvg",
                    "reason": "displacement_without_fvg" if displacement_found else "no_displacement",
                    "setup_timestamp": pd.Timestamp(M15["timestamp"].iat[i]),
                    "direction": direction,
                    "liquidity_kind": kind,
                    "liquidity_level": level,
                    "liquidity_source": source,
                    "sweep_time": sweep_ts,
                    "sweep_extreme": sweep_extreme,
                    "mss_time": shift_ts,
                    "fvg_probe_bars": len(fvg_probe),
                    "best_near_displacement_time": None if best_near_displacement is None else best_near_displacement["bar_time"],
                    "best_near_displacement_body_ratio": None if best_near_displacement is None else best_near_displacement["body_ratio"],
                    "best_near_displacement_range_ratio": None if best_near_displacement is None else best_near_displacement["range_ratio"],
                    "best_near_displacement_score": best_displacement_score,
                    "displacement_bar_time": None if best_gap_probe is None else best_gap_probe["bar_time"],
                    "displacement_body_ratio": None if best_gap_probe is None else best_gap_probe["body_ratio"],
                    "displacement_range_ratio": None if best_gap_probe is None else best_gap_probe["range_ratio"],
                    "fvg_gap_overlap": None if best_gap_probe is None else best_gap_probe["gap_overlap"],
                })
                if displacement_found:
                    diag["fvg_displacement_without_gap"] += 1
                else:
                    diag["fvg_no_displacement_bar"] += 1
                continue
            diag["fvg_displacement"] += 1

            ob = _find_order_block(M5, fvg_i, direction)
            entry_candidates = _entry_candidates(fvg, ob, direction)
            if entry_model == "fvg_ce" and fvg_entry_fraction != 0.50:
                entry_candidates["fvg_ce"] = (
                    fvg[0] + (fvg[1] - fvg[0]) * fvg_entry_fraction
                    if direction == "bullish"
                    else fvg[1] - (fvg[1] - fvg[0]) * fvg_entry_fraction
                )
            entry = entry_candidates.get(entry_model)
            if entry is None:
                diag["entry_model_missing"] += 1
                continue
            diag["entry_valid"] += 1

            # Use latest confirmed H4 swing range causally; high/low caches are separate series,
            # so take the latest available high and low at the same timestamp.
            h4_hi_i = int(np.searchsorted(h4_high_cache.available_ns, int(sweep_ts.value), side="right") - 1)
            h4_lo_i = int(np.searchsorted(h4_low_cache.available_ns, int(sweep_ts.value), side="right") - 1)
            if h4_hi_i < 0 or h4_lo_i < 0:
                sh = slv = None
                range_source = None
            else:
                sh = float(h4_high_cache.prices[h4_hi_i])
                slv = float(h4_low_cache.prices[h4_lo_i])
                range_source = "H4_confirmed_pivots"
            if sh is None or slv is None or sh <= slv:
                prior = D1[D1.timestamp <= sweep_ts]
                if len(prior) >= 20:
                    sh = float(prior.high.tail(20).max()); slv = float(prior.low.tail(20).min()); range_source = "D1_20bar_fallback"
                else:
                    diag["swing_range_invalid"] += 1
                    continue
            pdv = _premium_discount(entry, sh, slv)
            if pdv is None:
                diag["premium_discount_invalid"] += 1
                continue
            if (direction == "bullish" and pdv > 0.50) or (direction == "bearish" and pdv < 0.50):
                diag["premium_discount_rejected"] += 1
                diag["funnel_rejections"].append({
                    "stage": "premium_discount",
                    "reason": "wrong_half_of_h4_range",
                    "setup_timestamp": pd.Timestamp(M15["timestamp"].iat[i]),
                    "direction": direction,
                    "liquidity_kind": kind,
                    "liquidity_level": level,
                    "liquidity_source": source,
                    "sweep_time": sweep_ts,
                    "sweep_extreme": sweep_extreme,
                    "mss_time": shift_ts,
                    "fvg_time": pd.Timestamp(M5["timestamp"].iat[fvg_i]),
                    "entry": float(entry),
                    "premium_discount": float(pdv),
                    "swing_high": float(sh),
                    "swing_low": float(slv),
                    "swing_range_width": float(sh - slv),
                    "entry_outside_swing_range": bool(float(entry) < float(slv) or float(entry) > float(sh)),
                    "h4_swing_high_pivot_time": None if range_source != "H4_confirmed_pivots" or h4_hi_i < 0 else pd.Timestamp(h4_high_cache.pivot_ns[h4_hi_i], tz="UTC"),
                    "h4_swing_low_pivot_time": None if range_source != "H4_confirmed_pivots" or h4_lo_i < 0 else pd.Timestamp(h4_low_cache.pivot_ns[h4_lo_i], tz="UTC"),
                })
                continue
            diag["premium_discount"] += 1

            if pre_entry_candidates is not None:
                canonical_entry = float(entry_candidates.get("fvg_origin"))
                target_decision_ns = int(M5["timestamp"].iat[fvg_i].value)
                independent_tp1, independent_tp2, independent_tp3 = _select_smc_targets(
                    pools,
                    direction,
                    target_decision_ns,
                    canonical_entry,
                    m5_high_cache if direction == "bullish" else m5_low_cache,
                    m15_high_cache if direction == "bullish" else m15_low_cache,
                    h1_high_cache if direction == "bullish" else h1_low_cache,
                    fvg_low=fvg[0], fvg_high=fvg[1],
                )
                pre_entry_candidates.append({
                    "candidate_index": len(pre_entry_candidates),
                    "setup_timestamp": pd.Timestamp(M15["timestamp"].iat[i]),
                    "direction": direction,
                    "d1_context": d1_context,
                    "h4_context": h4_context,
                    "h4_context_state": h4_state,
                    "m15_location_time": pd.Timestamp(M15["timestamp"].iat[i]),
                    "entry_liquidity": kind,
                    "entry_liquidity_level": level,
                    "entry_liquidity_source": source,
                    "liquidity_sweep_side": "SSL" if direction == "bullish" else "BSL",
                    "target_liquidity_side": "BSL" if direction == "bullish" else "SSL",
                    "sweep_timestamp": sweep_ts,
                    "sweep_extreme": sweep_extreme,
                    "fvg_timestamp": pd.Timestamp(M5["timestamp"].iat[fvg_i]),
                    "fvg_high": fvg[1],
                    "fvg_low": fvg[0],
                    "ob_low": None if ob is None else ob[0],
                    "ob_high": None if ob is None else ob[1],
                    "fvg_origin_entry": entry_candidates.get("fvg_origin"),
                    "fvg_ce_entry": entry_candidates.get("fvg_ce"),
                    "order_block_entry": entry_candidates.get("order_block"),
                    "tp1": independent_tp1,
                    "tp2": independent_tp2,
                    "tp3": independent_tp3,
                })
                if stop_after_pre_entry and len(pre_entry_candidates) >= 132:
                    if diagnostics is not None:
                        diagnostics.update(diag)
                    return []

            stop = _sweep_stop(sweep_extreme, direction, stop_buffer_price)
            if (direction == "bullish" and stop >= entry) or (direction == "bearish" and stop <= entry):
                diag["stop_invalid"] += 1
                diag["funnel_rejections"].append({
                    "stage": "stop",
                    "reason": "stop_wrong_side_or_sweep_reclaimed_before_entry",
                    "setup_timestamp": pd.Timestamp(M15["timestamp"].iat[i]),
                    "direction": direction,
                    "liquidity_kind": kind,
                    "liquidity_level": level,
                    "liquidity_source": source,
                    "sweep_time": sweep_ts,
                    "sweep_extreme": sweep_extreme,
                    "mss_time": shift_ts,
                    "fvg_time": pd.Timestamp(M5["timestamp"].iat[fvg_i]),
                    "entry": float(entry),
                    "stop": float(stop),
                    "risk": float(abs(entry - stop)),
                })
                diag["rr_rejections"].append({
                    "direction": direction, "entry_model": entry_model, "entry": float(entry),
                    "SL": float(stop), "risk": float(abs(entry - stop)), "TP1": None, "TP1_R": None,
                    "TP2": None, "TP2_R": None, "TP3": None, "TP3_R": None,
                    "rejection_reason": "stop_wrong_side_or_sweep_reclaimed_before_entry",
                })
                continue
            risk = abs(entry - stop)
            if risk <= 0:
                diag["zero_risk"] += 1
                diag["rr_rejections"].append({
                    "direction": direction, "entry_model": entry_model, "entry": float(entry),
                    "SL": float(stop), "risk": float(risk), "TP1": None, "TP1_R": None,
                    "TP2": None, "TP2_R": None, "TP3": None, "TP3_R": None,
                    "rejection_reason": "zero_or_invalid_risk",
                })
                continue
            decision_ns = int(M5["timestamp"].iat[fvg_i].value)
            # Targets are selected from structure/liquidity visible at FVG creation
            # against the actual chosen entry. No data after this decision point is used.
            tp1, tp2, tp3 = _select_smc_targets(
                pools, direction, decision_ns, float(entry),
                m5_high_cache if direction == "bullish" else m5_low_cache,
                m15_high_cache if direction == "bullish" else m15_low_cache,
                h1_high_cache if direction == "bullish" else h1_low_cache,
                fvg_low=fvg[0], fvg_high=fvg[1], risk=risk, min_tp1_r=min_tp1_r,
            )
            evaluation = _evaluate_optional_targets(direction, entry, risk, tp1, tp2, tp3, min_tp1_r=min_tp1_r)
            if evaluation["tp1_available"]:
                diag["tp1_valid"] += 1
            if evaluation["tp2_available"]:
                diag["tp2_available"] += 1
            if evaluation["tp3_available"]:
                diag["tp3_available"] += 1
            if evaluation["tp3_ge_3r"]:
                diag["tp3_ge_3r"] += 1
            if evaluation["rejection_reason"] is not None:
                diag["target_rejections"] += 1
                def _raw_r(target):
                    if target is None:
                        return None
                    return ((float(target) - float(entry)) / float(risk) if direction == "bullish"
                            else (float(entry) - float(target)) / float(risk))
                diag["rr_rejections"].append({
                    "direction": direction, "entry_model": entry_model, "entry": float(entry),
                    "SL": float(stop), "risk": float(risk),
                    "TP1": None if tp1 is None else float(tp1), "TP1_R": _raw_r(tp1),
                    "TP2": None if tp2 is None else float(tp2), "TP2_R": _raw_r(tp2),
                    "TP3": None if tp3 is None else float(tp3), "TP3_R": _raw_r(tp3),
                    "rejection_reason": evaluation["rejection_reason"],
                })
                continue
            tp1, tp1_r = evaluation["tp1"], evaluation["tp1_r"]
            tp2, tp2_r = evaluation["tp2"], evaluation["tp2_r"]
            tp3, tp3_r = evaluation["tp3"], evaluation["tp3_r"]

            fill_ts = _m5_limit_fill(M5, pd.Timestamp(M5["timestamp"].iat[fvg_i]), entry, max_execution_m5_bars)
            if fill_ts is None:
                diag["m5_fill_misses"] += 1
                diag["funnel_rejections"].append({
                    "stage": "m5_fill",
                    "reason": "limit_not_filled_within_max_execution_window",
                    "setup_timestamp": pd.Timestamp(M15["timestamp"].iat[i]),
                    "direction": direction,
                    "liquidity_kind": kind,
                    "liquidity_level": level,
                    "liquidity_source": source,
                    "sweep_time": sweep_ts,
                    "sweep_extreme": sweep_extreme,
                    "mss_time": shift_ts,
                    "fvg_time": pd.Timestamp(M5["timestamp"].iat[fvg_i]),
                    "entry": float(entry),
                    "risk": float(risk),
                })
                continue
            diag["m5_fill"] += 1
            seen_pools.add(level_key)

            ref = (f"{kind}|sweep={sweep_ts.isoformat()}|mss={shift_ts.isoformat()}|"
                 f"fvg={M5['timestamp'].iat[fvg_i].isoformat()}|entry={entry_model}")
            sid = make_setup_id("smc", direction, sweep_ts, ref)
            # H1 direction is metadata/context only; do not make it a universal hard gate.
            h1_bias = _direction_arrays_at_times(np.array([int(sweep_ts.value)], dtype=np.int64), H1, h1_feature, _PivotCache(h1_highs + []))[0]
            if h1_bias is None:
                h1_bias = bias_from_pair(h1_high_cache, h1_low_cache, int(sweep_ts.value))
            meta = {
                "smc_spec": "D1_context|H4_context|H1_M15_liquidity|M5_killzone|M5_liquidity_sweep|M5_MSS_CHoCH|M5_displacement_FVG|entry_model_fvg_origin_default|M5_fill|SL_sweep_extreme_plus_buffer|TP1_required_minR|TP2_optional|TP3_optional_requires_TP2|execution_event_arbiter",
                "liquidity_kind": kind, "liquidity_level": level, "liquidity_source": source,
                "m15_location_time": pd.Timestamp(M15["timestamp"].iat[i]), "sweep_time": sweep_ts, "sweep_extreme": sweep_extreme,
                "mss_time": shift_ts, "mss_broken_pivot": broken_pivot_price, "mss_broken_pivot_time": broken_pivot_time,
                "pattern_time": pd.Timestamp(M5["timestamp"].iat[fvg_i]), "fvg_low": fvg[0], "fvg_high": fvg[1],
                "target_selection_time": pd.Timestamp(M5["timestamp"].iat[fvg_i]),
                "target_selection_anchor": float(entry),
                "target1_basis": "nearest_confirmed_opposing_M5_M15_swing_outside_fvg",
                "target2_basis": "next_confirmed_H1_structure",
                "target3_basis": "next_causal_HTF_liquidity",
                "ob_low": None if ob is None else ob[0], "ob_high": None if ob is None else ob[1],
                "entry_type": entry_model, "entry_model": entry_model,
                "fvg_origin_semantics": "0pct_proximal_retracement_edge",
                "entry_fraction": fvg_entry_fraction, "entry_candidates": entry_candidates,
                "swing_range_source": range_source, "swing_high": sh, "swing_low": slv, "premium_discount": pdv,
                "D1_bias": str(d1_context), "H4_bias": h4_context, "d1_context": d1_context,
                "h4_context": h4_context, "h4_context_state": h4_state, "H1_bias": h1_bias,
                "stop": stop, "stop_buffer_price": float(stop_buffer_price), "tp1": tp1, "tp2": tp2, "tp3": tp3,
                "tp1_r": tp1_r, "tp2_r": tp2_r, "tp3_r": tp3_r,
                "tp1_available": evaluation["tp1_available"], "tp2_available": evaluation["tp2_available"], "tp3_available": evaluation["tp3_available"],
                "liquidity_sweep_side": "SSL" if direction == "bullish" else "BSL",
                "entry_liquidity": kind, "target_liquidity": sorted(_target_liquidity_kinds(direction)),
                "killzone_local": str(sweep_ts.tz_convert(SKOPJE).strftime("%Y-%m-%d %H:%M:%S %Z")),
                "m5_fill_time": fill_ts,
            }
            out.append(SMCSetup(
                sid, direction, pd.Timestamp(M15["timestamp"].iat[i]), sweep_ts, shift_ts,
                entry, entry_model, fvg[0], fvg[1],
                None if ob is None else ob[0], None if ob is None else ob[1],
                level, sweep_extreme, tp1, tp2, tp3, tp1_r, tp2_r, tp3_r, meta
            ))

    # Keep the historical setup-id dedup behavior unchanged, but measure how
    # many successful fills collapse into the same ID before the execution arbiter.
    # This is diagnostic-only instrumentation; it does not change selection behavior.
    unique_out = {}
    for x in out:
        if x.setup_id in unique_out:
            diag["setup_id_collisions"] += 1
            diag["funnel_rejections"].append({
                "stage": "pre_arbiter_dedup",
                "reason": "duplicate_setup_id",
                "setup_id": x.setup_id,
                "direction": x.direction,
                "sweep_time": x.sweep_time,
                "m5_fill_time": x.metadata.get("m5_fill_time"),
                "entry": float(x.entry_level),
                "liquidity_kind": x.metadata.get("liquidity_kind"),
                "liquidity_level": x.metadata.get("liquidity_level"),
                "liquidity_source": x.metadata.get("liquidity_source"),
            })
        else:
            unique_out[x.setup_id] = x
    out = list(unique_out.values())
    diag["pre_arbiter_setups"] = len(out)
    out = _resolve_smc_execution_overlaps(out, diagnostics=diag)
    diag["final_setups"] = len(out)

    if diagnostics is not None:
        diagnostics.update(diag)
    return out