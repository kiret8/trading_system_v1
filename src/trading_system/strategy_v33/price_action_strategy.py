from __future__ import annotations

import math
import pandas as pd
import numpy as np
from .utils import as_bool, make_setup_id

PATTERN_TOKENS = ("ENGULF", "REJECTION", "PINBAR", "OUTSIDE", "INSIDE_BREAK", "BREAK_RETEST")


def _frame(df):
    if df is None or df.empty or "timestamp" not in df.columns:
        return pd.DataFrame()
    # Most callers already provide normalized, sorted UTC frames. Reuse them
    # read-only instead of copying/sorting on every causal cycle.
    if (
        pd.api.types.is_datetime64tz_dtype(df["timestamp"].dtype)
        and str(df["timestamp"].dt.tz) == "UTC"
        and df["timestamp"].is_monotonic_increasing
        and not df["timestamp"].duplicated().any()
    ):
        return df
    x = df.copy()
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
    return x.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)


def _atr(x: pd.DataFrame, period: int = 14) -> pd.Series:
    high = x["high"].astype(float)
    low = x["low"].astype(float)
    close = x["close"].astype(float)
    prev = close.shift(1)
    tr = pd.concat([(high-low), (high-prev).abs(), (low-prev).abs()], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def _boolish(row, names) -> bool:
    for n in names:
        if n in row.index and as_bool(row[n], False):
            return True
    return False


def _pattern_from_ohlc(prev: pd.Series | None, row: pd.Series) -> list[str]:
    try:
        o, h, l, c = map(float, (row["open"], row["high"], row["low"], row["close"]))
        rng = h-l
        body = abs(c-o)
        if rng <= 0:
            return []
        upper = h-max(o,c)
        lower = min(o,c)-l
        close_pos = (c-l)/rng
        out: list[str] = []
        # Pin/rejection bars: small body, one dominant wick, close near the rejection end.
        if body/rng <= 0.40 and lower >= max(2.0*body, 0.50*rng) and close_pos >= 0.65 and upper <= max(body, 0.20*rng):
            out.append("PINBAR")
        if body/rng <= 0.40 and upper >= max(2.0*body, 0.50*rng) and close_pos <= 0.35 and lower <= max(body, 0.20*rng):
            out.append("PINBAR")
        if prev is not None:
            po, pc = float(prev["open"]), float(prev["close"])
            ph, pl = float(prev["high"]), float(prev["low"])
            # Body engulfing: current real body fully covers previous real body and changes direction.
            if pc < po and c > o and o <= pc and c >= po:
                out.append("ENGULF")
            if pc > po and c < o and o >= pc and c <= po:
                out.append("ENGULF")
            # Inside-bar breakout: previous bar is inside its mother bar and current closes through it.
            if ph < float(row.get("mother_high", np.nan)) and False:
                pass
            # Use the available previous bar as inside candidate only when there is a prior-previous bar.
            # This branch is populated by _detect_raw_patterns below.
        return out
    except Exception:
        return []


def _detect_raw_patterns(x: pd.DataFrame) -> list[tuple[pd.Timestamp, str, str]]:
    """Detect raw OHLC patterns while preserving the original event semantics."""
    if x.empty:
        return []

    open_ = x["open"].astype(float).to_numpy()
    high = x["high"].astype(float).to_numpy()
    low = x["low"].astype(float).to_numpy()
    close = x["close"].astype(float).to_numpy()
    timestamps = x["timestamp"].to_numpy()
    n = len(x)

    rng = high - low
    body = np.abs(close - open_)
    with np.errstate(divide="ignore", invalid="ignore"):
        body_ratio = np.divide(body, rng, out=np.zeros_like(body), where=rng != 0)
    upper = high - np.maximum(open_, close)
    lower = np.minimum(open_, close) - low
    close_pos = np.divide(
        close - low,
        rng,
        out=np.full_like(close, 0.5),
        where=rng != 0,
    )

    pin_bull = (
        (rng > 0)
        & (body_ratio <= 0.40)
        & (lower >= np.maximum(2.0 * body, 0.50 * rng))
        & (close_pos >= 0.65)
        & (upper <= np.maximum(body, 0.20 * rng))
    )
    pin_bear = (
        (rng > 0)
        & (body_ratio <= 0.40)
        & (upper >= np.maximum(2.0 * body, 0.50 * rng))
        & (close_pos <= 0.35)
        & (lower <= np.maximum(body, 0.20 * rng))
    )

    engulf_bull = np.zeros(n, dtype=bool)
    engulf_bear = np.zeros(n, dtype=bool)
    if n > 1:
        prev_open = open_[:-1]
        prev_close = close[:-1]
        engulf_bull[1:] = (rng[1:] > 0) & (prev_close < prev_open) & (close[1:] > open_[1:]) & (open_[1:] <= prev_close) & (close[1:] >= prev_open)
        engulf_bear[1:] = (rng[1:] > 0) & (prev_close > prev_open) & (close[1:] < open_[1:]) & (open_[1:] >= prev_close) & (close[1:] <= prev_open)

    inside_bull = np.zeros(n, dtype=bool)
    inside_bear = np.zeros(n, dtype=bool)
    if n > 2:
        inside_bull[2:] = (high[1:-1] <= high[:-2]) & (low[1:-1] >= low[:-2]) & (close[2:] > high[:-2])
        inside_bear[2:] = (high[1:-1] <= high[:-2]) & (low[1:-1] >= low[:-2]) & (close[2:] < low[:-2])

    # Original BREAK_RETEST scans rows [i-22, i-1), i.e. at most 21
    # completed candles ending at i-2. Rolling(21) at i-2 reproduces that window.
    rolling_hi = pd.Series(high, index=x.index).rolling(21, min_periods=1).max().to_numpy()
    rolling_lo = pd.Series(low, index=x.index).rolling(21, min_periods=1).min().to_numpy()
    break_bull = np.zeros(n, dtype=bool)
    break_bear = np.zeros(n, dtype=bool)
    if n > 2:
        hi = rolling_hi[:-1]
        lo = rolling_lo[:-1]
        break_bull[2:] = (close[1:-1] > hi[:-1]) & (low[2:] <= hi[:-1]) & (close[2:] > hi[:-1])
        break_bear[2:] = (close[1:-1] < lo[:-1]) & (high[2:] >= lo[:-1]) & (close[2:] < lo[:-1])

    out: list[tuple[pd.Timestamp, str, str]] = []
    for i in range(n):
        if pin_bull[i]:
            out.append((timestamps[i], "PINBAR", "bullish"))
        if pin_bear[i]:
            out.append((timestamps[i], "PINBAR", "bearish"))
        if engulf_bull[i]:
            out.append((timestamps[i], "ENGULF", "bullish"))
        if engulf_bear[i]:
            out.append((timestamps[i], "ENGULF", "bearish"))
        if inside_bull[i]:
            out.append((timestamps[i], "INSIDE_BREAK", "bullish"))
        elif inside_bear[i]:
            out.append((timestamps[i], "INSIDE_BREAK", "bearish"))
        if break_bull[i]:
            out.append((timestamps[i], "BREAK_RETEST", "bullish"))
        elif break_bear[i]:
            out.append((timestamps[i], "BREAK_RETEST", "bearish"))
    return out
def _feature_patterns(row: pd.Series) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    ev = str(row.get("event", "")).upper()
    for token in PATTERN_TOKENS:
        if token in ev:
            d = str(row.get("direction", row.get("signal_direction", ""))).lower()
            if d in {"bullish", "bearish"}:
                found.append((token, d))
    for col in row.index:
        cs = str(col).upper()
        if not any(tok in cs for tok in PATTERN_TOKENS):
            continue
        if not as_bool(row[col], False):
            continue
        d = "bullish" if "BULLISH" in cs else "bearish" if "BEARISH" in cs else str(row.get("direction", "")).lower()
        if d in {"bullish", "bearish"}:
            token = next(tok for tok in PATTERN_TOKENS if tok in cs)
            found.append((token, d))
    return found


def _direction(row):
    for n in ("direction", "signal_direction"):
        if n in row.index:
            s = str(row[n]).lower().strip()
            if s in {"bullish", "bearish"}:
                return s
    fp = _feature_patterns(row)
    if fp:
        return fp[0][1]
    return None


def _has_pattern(row):
    return bool(_feature_patterns(row)) or any(tok in str(row.get("event", "")).upper() for tok in PATTERN_TOKENS)


def _quality(row):
    """Require a meaningful pattern and, when supplied, a strong/rejection-quality flag."""
    if not _has_pattern(row):
        return False
    if "pattern_strength" in row.index:
        s = str(row["pattern_strength"]).lower().strip()
        if s in {"weak", "low"}:
            return False
    if "strength" in row.index:
        s = row["strength"]
        try:
            if float(s) < 50:
                return False
        except Exception:
            pass
    # A real named pattern is enough; there is deliberately no `or True` bypass.
    return True


def _column_values(frame, name):
    return frame[name].tolist() if name in frame.columns else None


def _trend_row_levels(t):
    """Per-row trendline level, or None when the row yields no level."""
    line_values = _column_values(t, "line_value")
    touches = _column_values(t, "touches")
    kinds = _column_values(t, "trendline_kind")
    out = []
    for i in range(len(t)):
        try:
            lv = float(line_values[i])
            if int(float(touches[i])) >= 3:
                out.append((lv, f"H1_trendline_{str(kinds[i]).lower()}"))
                continue
        except Exception:
            pass
        out.append(None)
    return out


def _zone_row_levels(z):
    """Per-row [proximal, distal] levels, keeping partial rows like the original loop."""
    proximal = _column_values(z, "proximal")
    distal = _column_values(z, "distal")
    zone_types = _column_values(z, "zone_type")
    out = []
    for i in range(len(z)):
        row_levels = []
        try:
            zone_type = zone_types[i] if zone_types is not None else ""
            row_levels.append((float(proximal[i]), f"H1_zone_{str(zone_type).lower()}"))
            row_levels.append((float(distal[i]), f"H1_zone_{str(zone_type).lower()}"))
        except Exception:
            pass
        out.append(row_levels)
    return out


def _prepare_level_context(*, d1=None, h4=None, h1=None, trend_h1=None, zones_h1=None):
    """Precompute causal level lookups once for a batch of PA origins."""
    context = {"frames": {}, "trend": None, "zones": None}

    for tf, frame, lb in (("D1", d1, 20), ("H4", h4, 30), ("H1", h1, 50)):
        x = _frame(frame)
        if x.empty:
            continue
        # Rolling lookup reproduces the historical last-lb-rows semantics
        # without slicing a DataFrame for every candidate timestamp.
        context["frames"][tf] = {
            "ts": x["timestamp"].astype("datetime64[ns, UTC]").array.asi8,
            "high_max": x["high"].astype(float).rolling(lb, min_periods=1).max().to_numpy(),
            "low_min": x["low"].astype(float).rolling(lb, min_periods=1).min().to_numpy(),
        }

    if trend_h1 is not None and not trend_h1.empty:
        t = _frame(trend_h1)
        if not t.empty:
            context["trend"] = {
                "ts": t["timestamp"].astype("datetime64[ns, UTC]").array.asi8,
                "levels": _trend_row_levels(t),
            }

    if zones_h1 is not None and not zones_h1.empty:
        z = zones_h1
        time_col = next(
            (c for c in ("timestamp", "created_at", "origin_timestamp") if c in z.columns),
            None,
        )
        if time_col is not None:
            z = z.copy()
            z[time_col] = pd.to_datetime(z[time_col], utc=True, errors="raise")
            if not z[time_col].is_monotonic_increasing:
                z = z.sort_values(time_col)
            context["zones"] = {
                "ts": z[time_col].astype("datetime64[ns, UTC]").array.asi8,
                "levels": _zone_row_levels(z),
            }

    return context


def _levels_at(ts, *, d1=None, h4=None, h1=None, trend_h1=None, zones_h1=None, prepared=None):
    """Collect causal nearby levels from higher timeframes and existing level engines."""
    levels: list[tuple[float, str]] = []
    target_ns = pd.Timestamp(ts).value

    if prepared is None:
        prepared = _prepare_level_context(
            d1=d1, h4=h4, h1=h1, trend_h1=trend_h1, zones_h1=zones_h1
        )

    for tf in ("D1", "H4", "H1"):
        item = prepared["frames"].get(tf)
        if item is None or len(item["ts"]) == 0:
            continue
        pos = int(np.searchsorted(item["ts"], target_ns, side="right"))
        if pos <= 0:
            continue
        idx = pos - 1
        hi = item["high_max"][idx]
        lo = item["low_min"][idx]
        if np.isfinite(hi):
            levels.append((float(hi), f"{tf}_swing_high"))
        if np.isfinite(lo):
            levels.append((float(lo), f"{tf}_swing_low"))

    trend = prepared.get("trend")
    if trend is not None:
        pos = int(np.searchsorted(trend["ts"], target_ns, side="right"))
        if pos > 0:
            level = trend["levels"][pos - 1]
            if level is not None:
                levels.append(level)

    zones = prepared.get("zones")
    if zones is not None:
        pos = int(np.searchsorted(zones["ts"], target_ns, side="right"))
        if pos > 0:
            for row_levels in zones["levels"][max(0, pos - 10):pos]:
                levels.extend(row_levels)

    return levels

def _near_key_level(row: pd.Series, *, levels: list[tuple[float, str]], atr_value: float | None, direction: str) -> tuple[bool, str]:
    try:
        atr = atr_value if atr_value and math.isfinite(atr_value) else 0.0
        tol = max(0.25*atr, 0.50*max(abs(float(row.high)-float(row.low)), 0.01))
        if tol <= 0:
            return False, "no_level_tolerance"
        anchor = float(row.low) if direction == "bullish" else float(row.high)
        preferred = []
        for lvl, label in levels:
            lab = label.lower()
            if direction == "bullish" and any(k in lab for k in ("support", "swing_low", "demand")):
                preferred.append((abs(anchor-lvl), label))
            elif direction == "bearish" and any(k in lab for k in ("resistance", "swing_high", "supply")):
                preferred.append((abs(anchor-lvl), label))
        distances = preferred or [(abs(anchor-lvl), label) for lvl, label in levels]
        if not distances:
            return False, "no_key_level"
        d, label = min(distances, key=lambda z: z[0])
        return bool(d <= tol), label
    except Exception:
        return False, "level_check_error"


def _cooldown_dedup(rows: list[dict], bars: int = 6) -> list[dict]:
    if not rows:
        return rows
    ordered = sorted(rows, key=lambda r: (r["timestamp"], r["direction"], r.get("pattern", "")))
    kept: list[dict] = []
    last_ts: dict[tuple[str, str], pd.Timestamp] = {}
    for r in ordered:
        key = (str(r["direction"]), str(r.get("pattern", "")))
        ts = pd.Timestamp(r["timestamp"])
        prev = last_ts.get(key)
        if prev is not None and (ts-prev).total_seconds() < bars*3600:
            continue
        kept.append(r)
        last_ts[key] = ts
    return kept


def build_pa_origins(pa_h1=None, pa_m15=None, *, d1=None, h4=None, h1=None, trend_h1=None, zones_h1=None, diagnostics=None):
    """Build strict H1 price-action setup origins.

    Rules encoded:
      D1/H4 -> trend/structure context and major levels
      H1 -> pullback/location plus named PA pattern
      M15 -> later confirmation
    """
    rows: list[dict] = []
    x = _frame(h1) if h1 is not None else _frame(pa_h1)
    feature_h1 = _frame(pa_h1)
    raw_events = _detect_raw_patterns(x) if not x.empty else []
    raw_by_ts = {}
    for ts, pat, d in raw_events:
        raw_by_ts.setdefault(ts, []).append((pat, d))

    candidate_ts = sorted(set(raw_by_ts) | (set(feature_h1.timestamp) if not feature_h1.empty else set()))
    if candidate_ts:
        atr = _atr(x) if not x.empty else pd.Series(dtype=float)
        level_context = _prepare_level_context(d1=d1, h4=h4, h1=h1, trend_h1=trend_h1, zones_h1=zones_h1)
        atr_map = dict(zip(x.timestamp, atr)) if not x.empty else {}
        feat_map = feature_h1.set_index("timestamp", drop=False) if not feature_h1.empty else None
        row_map = x.set_index("timestamp", drop=False) if not x.empty else None
        for ts in candidate_ts:
            raw_pats = list(raw_by_ts.get(ts, []))
            fr = feat_map.loc[ts] if feat_map is not None and ts in feat_map.index else None
            feature_pats = _feature_patterns(fr) if fr is not None and _quality(fr) else []
            # Prefer the upstream PA feature layer when it has an explicit named pattern.
            # Raw OHLC detection is the fallback, not a second independent source of duplicate signals.
            pats = feature_pats or raw_pats
            if not pats:
                continue
            row = row_map.loc[ts] if row_map is not None and ts in row_map.index else None
            for pat, direction in pats:
                reference = f"H1:{ts.isoformat()}:{pat}"
                if diagnostics is not None:
                    diagnostics.append({
                        "setup_id": make_setup_id("price_action", direction, ts, reference),
                        "strategy": "price_action",
                        "direction": direction,
                        "source_timeframe": "H1",
                        "origin_time": ts,
                        "stage": "candidate",
                        "status": "candidate",
                        "reason": "named_price_action_pattern",
                        "pattern": pat,
                        "origin_reference": reference,
                    })
            if row is None:
                if diagnostics is not None:
                    for pat, direction in pats:
                        reference = f"H1:{ts.isoformat()}:{pat}"
                        diagnostics.append({
                            "setup_id": make_setup_id("price_action", direction, ts, reference),
                            "strategy": "price_action",
                            "direction": direction,
                            "source_timeframe": "H1",
                            "origin_time": ts,
                            "stage": "valid_origin",
                            "status": "rejected",
                            "reason": "origin_candle_unavailable",
                            "pattern": pat,
                            "origin_reference": reference,
                        })
                continue
            levels = _levels_at(ts, d1=d1, h4=h4, h1=h1, trend_h1=trend_h1, zones_h1=zones_h1, prepared=level_context)
            seen = set()
            for pat, direction in pats:
                near, level = _near_key_level(row, levels=levels, atr_value=atr_map.get(ts), direction=direction)
                reference = f"H1:{ts.isoformat()}:{pat}"
                setup_id = make_setup_id("price_action", direction, ts, reference)
                # During the warm-up section, insufficient history is treated as unavailable;
                # a mature H1/D1/H4 dataset must always have an actual key-level test.
                if not near:
                    if diagnostics is not None:
                        diagnostics.append({
                            "setup_id": setup_id,
                            "strategy": "price_action",
                            "direction": direction,
                            "source_timeframe": "H1",
                            "origin_time": ts,
                            "stage": "valid_origin",
                            "status": "rejected",
                            "reason": "not_near_key_level",
                            "pattern": pat,
                            "key_level": level,
                            "origin_reference": reference,
                        })
                    continue
                key = (pat, direction)
                if key in seen:
                    if diagnostics is not None:
                        diagnostics.append({
                            "setup_id": setup_id,
                            "strategy": "price_action",
                            "direction": direction,
                            "source_timeframe": "H1",
                            "origin_time": ts,
                            "stage": "valid_origin",
                            "status": "rejected",
                            "reason": "duplicate_pattern_direction",
                            "pattern": pat,
                            "key_level": level,
                            "origin_reference": reference,
                        })
                    continue
                seen.add(key)
                rows.append({
                    "timestamp": ts,
                    "timeframe": "H1",
                    "direction": direction,
                    "event": f"price_action_{pat.lower()}",
                    "pattern": pat,
                    "reference": reference,
                    "level_type": level,
                })
    # Backward-compatible helper behavior: direct M15 feature calls can still produce candidates
    # for isolated unit tests/legacy callers. The production orchestrator passes H1 context, so
    # only H1 origins are used there.
    if not rows and h1 is None and not feature_h1.empty:
        for i, r in feature_h1.iterrows():
            if not _quality(r):
                continue
            for pat, direction in _feature_patterns(r):
                rows.append({
                    "timestamp": r.timestamp, "timeframe": "H1", "direction": direction,
                    "event": f"price_action_{pat.lower()}", "pattern": pat,
                    "reference": f"H1:{r.timestamp.isoformat()}:{pat}:{i}", "level_type": "legacy_feature"
                })
    if not rows:
        # Legacy direct-M15 mode only.
        y=_frame(pa_m15)
        if h1 is None and feature_h1.empty and not y.empty:
            for i, r in y.iterrows():
                if not _quality(r):
                    continue
                for pat, direction in _feature_patterns(r):
                    rows.append({
                        "timestamp": r.timestamp, "timeframe": "M15", "direction": direction,
                        "event": f"price_action_{pat.lower()}", "pattern": pat,
                        "reference": f"M15:{r.timestamp.isoformat()}:{pat}:{i}", "level_type": "legacy_feature"
                    })
    pre_cooldown = rows
    rows = _cooldown_dedup(rows, bars=6)
    if diagnostics is not None:
        kept = {
            (str(row["timestamp"]), str(row["direction"]), str(row.get("pattern", "")))
            for row in rows
        }
        for row in pre_cooldown:
            is_kept = (
                str(row["timestamp"]),
                str(row["direction"]),
                str(row.get("pattern", "")),
            ) in kept
            diagnostics.append({
                "setup_id": make_setup_id(
                    "price_action", row["direction"], row["timestamp"], row["reference"]
                ),
                "strategy": "price_action",
                "direction": row["direction"],
                "source_timeframe": row["timeframe"],
                "origin_time": row["timestamp"],
                "stage": "valid_origin",
                "status": "accepted" if is_kept else "rejected",
                "reason": "near_key_level" if is_kept else "six_hour_pattern_cooldown",
                "pattern": row.get("pattern"),
                "key_level": row.get("level_type"),
                "origin_reference": row["reference"],
            })
    if not rows:
        return pd.DataFrame(columns=["timestamp", "timeframe", "direction", "event", "pattern", "reference", "level_type"])
    out = pd.DataFrame(rows).sort_values(["timestamp", "pattern", "direction"])
    return out.drop_duplicates(["timestamp", "pattern", "direction"], keep="first").reset_index(drop=True)
