from __future__ import annotations

import math
import pandas as pd
import numpy as np
from .utils import as_bool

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
    """Detect the same raw PA patterns without per-row DataFrame iloc work."""
    out: list[tuple[pd.Timestamp, str, str]] = []
    if x.empty:
        return out

    o = x["open"].astype(float).to_numpy()
    h = x["high"].astype(float).to_numpy()
    l = x["low"].astype(float).to_numpy()
    c = x["close"].astype(float).to_numpy()
    ts = x["timestamp"].to_numpy()

    rng = h - l
    body = np.abs(c - o)
    upper = h - np.maximum(o, c)
    lower = np.minimum(o, c) - l
    valid = rng > 0
    close_pos = np.divide(
        c - l,
        rng,
        out=np.zeros_like(rng, dtype=float),
        where=valid,
    )

    pin_bull = (
        valid
        & (body / np.where(valid, rng, 1.0) <= 0.40)
        & (lower >= np.maximum(2.0 * body, 0.50 * rng))
        & (close_pos >= 0.65)
        & (upper <= np.maximum(body, 0.20 * rng))
    )
    pin_bear = (
        valid
        & (body / np.where(valid, rng, 1.0) <= 0.40)
        & (upper >= np.maximum(2.0 * body, 0.50 * rng))
        & (close_pos <= 0.35)
        & (lower <= np.maximum(body, 0.20 * rng))
    )

    engulf_bull = np.zeros(len(x), dtype=bool)
    engulf_bear = np.zeros(len(x), dtype=bool)
    if len(x) > 1:
        po, pc = o[:-1], c[:-1]
        engulf_bull[1:] = (
            (pc < po)
            & (c[1:] > o[1:])
            & (o[1:] <= pc)
            & (c[1:] >= po)
        )
        engulf_bear[1:] = (
            (pc > po)
            & (c[1:] < o[1:])
            & (o[1:] >= pc)
            & (c[1:] <= po)
        )

    inside_bull = np.zeros(len(x), dtype=bool)
    inside_bear = np.zeros(len(x), dtype=bool)
    if len(x) > 2:
        mother_h, mother_l = h[:-2], l[:-2]
        inside_h, inside_l = h[1:-1], l[1:-1]
        inside_bull[2:] = (
            (inside_h <= mother_h)
            & (inside_l >= mother_l)
            & (c[2:] > mother_h)
        )
        inside_bear[2:] = (
            (inside_h <= mother_h)
            & (inside_l >= mother_l)
            & (c[2:] < mother_l)
        )

    break_bull = np.zeros(len(x), dtype=bool)
    break_bear = np.zeros(len(x), dtype=bool)
    if len(x) > 2:
        # Old code used x.iloc[max(0, i-22):i-1], i.e. at most
        # 21 rows ending at i-2. shift(2) reproduces that exact window.
        prior_hi = pd.Series(h, index=x.index).rolling(21, min_periods=1).max().shift(2).to_numpy()
        prior_lo = pd.Series(l, index=x.index).rolling(21, min_periods=1).min().shift(2).to_numpy()
        break_bull[2:] = (
            (c[1:-1] > prior_hi[2:-1])
            & (l[2:] <= prior_hi[2:])
            & (c[2:] > prior_hi[2:])
        )
        break_bear[2:] = (
            (c[1:-1] < prior_lo[2:-1])
            & (h[2:] >= prior_lo[2:])
            & (c[2:] < prior_lo[2:])
        )

    candidate = (
        pin_bull
        | pin_bear
        | engulf_bull
        | engulf_bear
        | inside_bull
        | inside_bear
        | break_bull
        | break_bear
    )
    indices = np.flatnonzero(candidate)

    for i in indices:
        if pin_bull[i]:
            out.append((pd.Timestamp(ts[i]), "PINBAR", "bullish"))
        if pin_bear[i]:
            out.append((pd.Timestamp(ts[i]), "PINBAR", "bearish"))
        if engulf_bull[i]:
            out.append((pd.Timestamp(ts[i]), "ENGULF", "bullish"))
        if engulf_bear[i]:
            out.append((pd.Timestamp(ts[i]), "ENGULF", "bearish"))
        if inside_bull[i]:
            out.append((pd.Timestamp(ts[i]), "INSIDE_BREAK", "bullish"))
        elif inside_bear[i]:
            out.append((pd.Timestamp(ts[i]), "INSIDE_BREAK", "bearish"))
        if break_bull[i]:
            out.append((pd.Timestamp(ts[i]), "BREAK_RETEST", "bullish"))
        elif break_bear[i]:
            out.append((pd.Timestamp(ts[i]), "BREAK_RETEST", "bearish"))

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
            "ts": x["timestamp"].array.asi8,
            "high_max": x["high"].astype(float).rolling(lb, min_periods=1).max().to_numpy(),
            "low_min": x["low"].astype(float).rolling(lb, min_periods=1).min().to_numpy(),
        }

    if trend_h1 is not None and not trend_h1.empty:
        t = _frame(trend_h1)
        if not t.empty:
            context["trend"] = {
                "ts": t["timestamp"].array.asi8,
                "frame": t,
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
                "ts": z[time_col].array.asi8,
                "frame": z,
                "time_col": time_col,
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
            row = trend["frame"].iloc[pos - 1]
            try:
                lv = float(row.line_value)
                if int(float(row.touches)) >= 3:
                    levels.append((lv, f"H1_trendline_{str(row.trendline_kind).lower()}"))
            except Exception:
                pass

    zones = prepared.get("zones")
    if zones is not None:
        pos = int(np.searchsorted(zones["ts"], target_ns, side="right"))
        if pos > 0:
            z = zones["frame"]
            for _, r in z.iloc[max(0, pos - 10):pos].iterrows():
                try:
                    levels.append((float(r["proximal"]), f"H1_zone_{str(r.get('zone_type','')).lower()}"))
                    levels.append((float(r["distal"]), f"H1_zone_{str(r.get('zone_type','')).lower()}"))
                except Exception:
                    continue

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


def build_pa_origins(pa_h1=None, pa_m15=None, *, d1=None, h4=None, h1=None, trend_h1=None, zones_h1=None):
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
        feat_map = {r.timestamp: r for r in feature_h1.itertuples(index=False)} if not feature_h1.empty else {}
        for ts in candidate_ts:
            raw_pats = list(raw_by_ts.get(ts, []))
            fr = feature_h1[feature_h1.timestamp == ts]
            feature_pats = _feature_patterns(fr.iloc[0]) if (not fr.empty and _quality(fr.iloc[0])) else []
            # Prefer the upstream PA feature layer when it has an explicit named pattern.
            # Raw OHLC detection is the fallback, not a second independent source of duplicate signals.
            pats = feature_pats or raw_pats
            if not pats:
                continue
            row = x[x.timestamp == ts].iloc[0] if not x.empty and (x.timestamp == ts).any() else None
            if row is None:
                continue
            levels = _levels_at(ts, d1=d1, h4=h4, h1=h1, trend_h1=trend_h1, zones_h1=zones_h1, prepared=level_context)
            seen = set()
            for pat, direction in pats:
                near, level = _near_key_level(row, levels=levels, atr_value=atr_map.get(ts), direction=direction)
                # During the warm-up section, insufficient history is treated as unavailable;
                # a mature H1/D1/H4 dataset must always have an actual key-level test.
                if not near:
                    continue
                key = (pat, direction)
                if key in seen:
                    continue
                seen.add(key)
                rows.append({
                    "timestamp": ts,
                    "timeframe": "H1",
                    "direction": direction,
                    "event": f"price_action_{pat.lower()}",
                    "pattern": pat,
                    "reference": f"H1:{ts.isoformat()}:{pat}",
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
    rows = _cooldown_dedup(rows, bars=6)
    if not rows:
        return pd.DataFrame(columns=["timestamp", "timeframe", "direction", "event", "pattern", "reference", "level_type"])
    out = pd.DataFrame(rows).sort_values(["timestamp", "pattern", "direction"])
    return out.drop_duplicates(["timestamp", "pattern", "direction"], keep="first").reset_index(drop=True)
