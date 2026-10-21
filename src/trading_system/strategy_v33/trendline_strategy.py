from __future__ import annotations

import pandas as pd
import numpy as np
from .utils import prep, as_bool, make_setup_id

BREAK_TOKENS = {"BREAK", "BREAKOUT", "BROKE", "VIOLATION", "CROSS"}


def _event_frame(df):
    if df is None or df.empty or "timestamp" not in df.columns:
        return pd.DataFrame()
    if (
        pd.api.types.is_datetime64tz_dtype(df["timestamp"].dtype)
        and str(df["timestamp"].dt.tz) == "UTC"
        and df["timestamp"].is_monotonic_increasing
    ):
        return df
    x = df.copy()
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
    return x.sort_values("timestamp").reset_index(drop=True)


def _num(row, names):
    for n in names:
        if n in row.index:
            try:
                v = float(row[n])
                if pd.notna(v):
                    return v
            except Exception:
                pass
    return None


def _direction(row):
    for n in ("break_direction", "direction", "trend_direction", "signal_direction"):
        if n in row.index:
            s = str(row[n]).lower().strip()
            if s in {"bullish", "bearish"}:
                return s
    ev = str(row.get("event", "")).lower()
    if "bull" in ev or "up" in ev:
        return "bullish"
    if "bear" in ev or "down" in ev:
        return "bearish"
    kind = str(row.get("trendline_kind", "")).lower()
    if kind == "resistance":
        return "bullish"
    if kind == "support":
        return "bearish"
    return None


def is_break(row):
    for n in ("is_break", "breakout", "broken", "trendline_break", "break_detected"):
        if n in row.index and as_bool(row[n], False):
            return True
    ev = str(row.get("event", "")).upper()
    return any(tok in ev for tok in BREAK_TOKENS)


def touches(row):
    return _num(row, ("touch_count", "touches", "n_touches", "num_touches", "confirmed_touches"))


def _geometric_breaks(
    trend_df: pd.DataFrame,
    base_df: pd.DataFrame,
    tf: str,
    *,
    min_timestamp=None,
    diagnostics=None,
) -> list[dict]:
    t = _event_frame(trend_df)
    b = prep(base_df) if base_df is not None and not base_df.empty else pd.DataFrame()
    if t.empty or b.empty or "line_value" not in t.columns or "trendline_kind" not in t.columns:
        return []
    close = b.set_index("timestamp")["close"].astype(float)
    tr = t.copy()
    tr["line_start"] = tr["line_start"].astype(str) if "line_start" in tr.columns else ""
    tr["line_end"] = tr["line_end"].astype(str) if "line_end" in tr.columns else ""
    key_cols = ["trendline_kind", "line_start", "line_end"]
    rows: list[dict] = []
    for _, g in tr.groupby(key_cols, dropna=False, sort=False):
        g = g.sort_values("timestamp").copy()
        c = close.reindex(g.timestamp).to_numpy(dtype=float)
        lv = pd.to_numeric(g["line_value"], errors="coerce").to_numpy(dtype=float)
        ts = g.timestamp.to_numpy()
        if len(g) < 2:
            continue
        start_i = 1
        if min_timestamp is not None:
            cutoff = pd.Timestamp(min_timestamp)
            g_ts = pd.to_datetime(g["timestamp"], utc=True, errors="raise")
            start_i = max(
                1,
                int(g_ts.searchsorted(cutoff, side="left")),
            )
        for i in range(start_i, len(g)):
            if not np.isfinite(c[i-1]) or not np.isfinite(c[i]) or not np.isfinite(lv[i-1]) or not np.isfinite(lv[i]):
                continue
            touch = _num(g.iloc[i], ("touches", "touch_count", "n_touches"))
            kind = str(g.iloc[i]["trendline_kind"]).lower()
            prev_close, cur_close = c[i-1], c[i]
            prev_line, cur_line = lv[i-1], lv[i]
            crossed = (kind == "resistance" and prev_close <= prev_line and cur_close > cur_line) or (kind == "support" and prev_close >= prev_line and cur_close < cur_line)
            if not crossed:
                continue
            reference = f"{tf}:{pd.Timestamp(ts[i]).isoformat()}:{kind}:{g.iloc[i].get('line_start','')}:{g.iloc[i].get('line_end','')}"
            direction = "bullish" if kind == "resistance" else "bearish"
            candidate = {
                "timestamp": pd.Timestamp(ts[i]),
                "timeframe": tf,
                "direction": direction,
                "event": "trendline_break",
                "reference": reference,
                "touches": int(touch) if touch is not None else 3,
                "trendline_kind": kind,
                "line_value": float(cur_line),
                "break_distance": float(abs(cur_close-cur_line)),
                "break_source": "geometric_close_cross",
                "line_start": g.iloc[i].get("line_start"),
                "line_end": g.iloc[i].get("line_end"),
                "slope_per_bar": g.iloc[i].get("slope_per_bar"),
                "strength": g.iloc[i].get("strength"),
                "break_open": float(b.loc[b["timestamp"].eq(ts[i]), "open"].iloc[0]) if "open" in b.columns and b["timestamp"].eq(ts[i]).any() else None,
                "break_high": float(b.loc[b["timestamp"].eq(ts[i]), "high"].iloc[0]) if "high" in b.columns and b["timestamp"].eq(ts[i]).any() else None,
                "break_low": float(b.loc[b["timestamp"].eq(ts[i]), "low"].iloc[0]) if "low" in b.columns and b["timestamp"].eq(ts[i]).any() else None,
                "break_close": float(cur_close),
                "previous_close": float(prev_close),
                "previous_line_value": float(prev_line),
            }
            if diagnostics is not None:
                diagnostics.append({
                    **candidate,
                    "setup_id": make_setup_id("trendline_break", direction, candidate["timestamp"], reference),
                    "strategy": "trendline_break",
                    "source_timeframe": tf,
                    "origin_time": candidate["timestamp"],
                    "stage": "candidate",
                    "status": "candidate",
                    "reason": "geometric_close_cross",
                })
            if touch is not None and touch < 3:
                if diagnostics is not None:
                    diagnostics.append({
                        **candidate,
                        "setup_id": make_setup_id("trendline_break", direction, candidate["timestamp"], reference),
                        "strategy": "trendline_break",
                        "source_timeframe": tf,
                        "origin_time": candidate["timestamp"],
                        "stage": "valid_origin",
                        "status": "rejected",
                        "reason": "fewer_than_three_touches",
                    })
                continue
            rows.append({
                "timestamp": candidate["timestamp"],
                "timeframe": tf,
                "direction": direction,
                "event": "trendline_break",
                "reference": reference,
                "touches": candidate["touches"],
                "trendline_kind": kind,
                "line_value": float(cur_line),
                "break_distance": float(abs(cur_close-cur_line)),
                "break_source": "geometric_close_cross",
            })
    return rows


def build_trendline_origins(trend_h1=None, trend_m15=None, *, base_h1=None, base_m15=None, min_timestamp=None, diagnostics=None):
    rows: list[dict] = []
    for tf, df, base in (("H1", trend_h1, base_h1), ("M15", trend_m15, base_m15)):
        x = _event_frame(df)
        if x.empty:
            continue
        # First consume explicit events if the upstream layer ever provides them.
        for idx, r in x.iterrows():
            if min_timestamp is not None and pd.Timestamp(r.timestamp) < pd.Timestamp(min_timestamp):
                continue
            if not is_break(r):
                continue
            t = touches(r)
            direction = _direction(r)
            reference = f"{tf}:{r.timestamp.isoformat()}:{idx}"
            candidate = {
                "setup_id": make_setup_id("trendline_break", direction or "", r.timestamp, reference),
                "strategy": "trendline_break",
                "direction": direction,
                "source_timeframe": tf,
                "origin_time": r.timestamp,
                "stage": "candidate",
                "status": "candidate",
                "reason": "explicit_break_event",
                "trendline_kind": str(r.get("trendline_kind", "")).lower(),
                "touches": t,
                "line_value": _num(r, ("line_value",)),
                "break_distance": _num(r, ("break_distance", "distance_to_line")),
                "break_source": "explicit_event",
                "line_start": r.get("line_start"),
                "line_end": r.get("line_end"),
                "slope_per_bar": _num(r, ("slope_per_bar",)),
                "strength": _num(r, ("strength",)),
                "origin_reference": reference,
            }
            if diagnostics is not None:
                diagnostics.append(candidate)
            if t is not None and t < 3:
                if diagnostics is not None:
                    diagnostics.append({**candidate, "stage": "valid_origin", "status": "rejected", "reason": "fewer_than_three_touches"})
                continue
            if not direction:
                if diagnostics is not None:
                    diagnostics.append({**candidate, "stage": "valid_origin", "status": "rejected", "reason": "missing_break_direction"})
                continue
            if diagnostics is not None:
                diagnostics.append({**candidate, "stage": "valid_origin", "status": "accepted", "reason": "valid_explicit_break"})
            rows.append({
                "timestamp": r.timestamp,
                "timeframe": tf,
                "direction": direction,
                "event": "trendline_break",
                "reference": reference,
                "touches": int(t) if t is not None else 3,
                "trendline_kind": str(r.get("trendline_kind", "")).lower(),
                "line_value": _num(r, ("line_value",)),
                "break_source": "explicit_event",
            })
        # V16 files have no event column: reconstruct the break causally from line geometry + OHLC.
        rows.extend(_geometric_breaks(x, base, tf, min_timestamp=min_timestamp, diagnostics=diagnostics))
    if not rows:
        return pd.DataFrame(columns=["timestamp", "timeframe", "direction", "event", "reference", "touches", "trendline_kind", "line_value", "break_source"])
    out = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    out = out.drop_duplicates(["timestamp", "timeframe", "direction", "reference"], keep="first")
    if diagnostics is not None:
        for row in out.to_dict("records"):
            reference = str(row["reference"])
            diagnostics.append({
                "setup_id": make_setup_id("trendline_break", row["direction"], row["timestamp"], reference),
                "strategy": "trendline_break",
                "direction": row["direction"],
                "source_timeframe": row["timeframe"],
                "origin_time": row["timestamp"],
                "stage": "valid_origin",
                "status": "accepted",
                "reason": "valid_trendline_break",
                "trendline_kind": row.get("trendline_kind"),
                "touches": row.get("touches"),
                "line_value": row.get("line_value"),
                "break_distance": row.get("break_distance"),
                "break_source": row.get("break_source"),
                "origin_reference": reference,
            })
    return out
