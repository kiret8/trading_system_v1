from __future__ import annotations

from typing import Any
import math
import pandas as pd

from .utils import prep

DIRECTION_COLUMNS = (
    "structure_direction",
    "trend_direction",
    "trend_state",
    "bias",
    "direction",
    "signal_direction",
    "market_direction",
    "htf_bias",
    "context_bias",
)
STATE_COLUMNS = ("state", "context_state", "market_state", "trend_state")
SCORE_COLUMNS = ("score", "mean_score", "htf_mean_score", "agreement", "htf_agreement")


def _norm_direction(value: Any) -> str | None:
    if value is None or value is pd.NA:
        return None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    s = str(value).strip().lower()
    if any(k in s for k in ("bull", "uptrend", "up", "long", "positive")):
        return "bullish"
    if any(k in s for k in ("bear", "downtrend", "down", "short", "negative")):
        return "bearish"
    return None


def latest_at_or_before(df: pd.DataFrame | None, ts) -> pd.Series | None:
    if df is None or df.empty or "timestamp" not in df.columns:
        return None
    x = df
    if not pd.api.types.is_datetime64_any_dtype(x["timestamp"]):
        x = x.copy()
        x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
        x = x.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
    t = pd.Timestamp(ts)
    pos = x["timestamp"].searchsorted(t, side="right") - 1
    if pos < 0 or pos >= len(x):
        return None
    return x.iloc[int(pos)]


def infer_direction(row: pd.Series | None) -> str | None:
    if row is None:
        return None
    for col in DIRECTION_COLUMNS:
        if col in row.index:
            d = _norm_direction(row[col])
            if d:
                return d
    return None


def _scalar(value: Any) -> Any:
    if value is None or value is pd.NA:
        return None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return None if not math.isfinite(value) else float(value)
    try:
        v = float(value)
        return None if not math.isfinite(v) else v
    except Exception:
        return str(value)


def summarize_row(tf: str, row: pd.Series | None) -> dict[str, Any]:
    if row is None:
        return {"available": False, "direction": None}
    out = {
        "available": True,
        "direction": infer_direction(row),
    }
    for col in STATE_COLUMNS:
        if col in row.index:
            v = _scalar(row[col])
            if v is not None:
                out["state"] = str(v)
                break
    for col in SCORE_COLUMNS:
        if col in row.index:
            v = _scalar(row[col])
            if v is not None:
                out[col] = v
    return out


def context_snapshot(
    ts,
    *,
    d1: pd.DataFrame | None,
    h4: pd.DataFrame | None,
    h1: pd.DataFrame | None,
    d1_feature: pd.DataFrame | None = None,
    h4_feature: pd.DataFrame | None = None,
    h1_feature: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Causal D1/H4/H1 snapshot. Never forward-fills future rows."""
    sources = {
        "D1": (d1_feature, d1),
        "H4": (h4_feature, h4),
        "H1": (h1_feature, h1),
    }
    snapshot = {}
    for tf, (feature, raw) in sources.items():
        feature_row = latest_at_or_before(feature, ts) if feature is not None and not feature.empty else None
        raw_row = latest_at_or_before(raw, ts) if raw is not None and not raw.empty else None
        primary = summarize_row(tf, feature_row) if feature_row is not None else {"available": False, "direction": None}
        fallback = summarize_row(tf, raw_row) if raw_row is not None else {"available": False, "direction": None}
        if not primary.get("direction") and fallback.get("direction"):
            primary["direction"] = fallback["direction"]
        primary["raw_available"] = bool(fallback.get("available"))
        snapshot[tf] = primary
    directions = [snapshot[tf]["direction"] for tf in ("D1", "H4", "H1") if snapshot[tf]["direction"]]
    snapshot["alignment"] = "unknown"
    if directions:
        unique = set(directions)
        snapshot["alignment"] = directions[0] if len(unique) == 1 else "mixed"
    return snapshot


def context_compatibility(snapshot: dict[str, Any], direction: str) -> str:
    directions = [snapshot.get(tf, {}).get("direction") for tf in ("D1", "H4", "H1")]
    known = [d for d in directions if d]
    if not known:
        return "unknown"
    opposites = [d for d in known if d != direction]
    if len(opposites) == 0:
        return "aligned"
    if len(opposites) == len(known):
        return "opposing"
    return "mixed"
