from __future__ import annotations

import pandas as pd

from .common import candidate_frame, prepare_bars, empty_candidates


def detect_trendline_breaks(bars: pd.DataFrame, lines: pd.DataFrame, min_touches: int = 3) -> pd.DataFrame:
    """Detect break candidates from validated support/resistance lines.

    Requires a signed `line_value` column when available. Older line datasets only
    expose distance, so they are not treated as break signals.
    """
    if lines.empty or "line_value" not in lines.columns:
        return empty_candidates()
    x = prepare_bars(bars)
    l = lines.copy()
    l["timestamp"] = pd.to_datetime(l["timestamp"], utc=True, errors="raise")
    l = l.sort_values("timestamp")
    merged = pd.merge_asof(x, l[["timestamp", "trendline_kind", "touches", "strength", "line_value"]].sort_values("timestamp"), on="timestamp", direction="backward")
    merged["prev_close"] = merged["close"].shift(1)
    merged["prev_line"] = merged["line_value"].shift(1)
    rows: list[dict] = []
    valid = merged["touches"].fillna(0).astype(float) >= min_touches
    for i, r in merged.loc[valid].iterrows():
        prev_close = r.get("prev_close")
        prev_line = r.get("prev_line")
        if pd.isna(prev_close) or pd.isna(prev_line) or pd.isna(r["line_value"]):
            continue
        kind = str(r["trendline_kind"])
        line_now = float(r["line_value"])
        close_now = float(r["close"])
        if kind == "resistance" and float(prev_close) <= float(prev_line) and close_now > line_now:
            rows.append({"timestamp": r["timestamp"], "strategy_id": "trendline_break", "direction": "long", "candidate": True, "trigger_ready": True, "primary_evidence": "resistance_break", "evidence_strength": float(r["strength"]), "notes": "validated_resistance_break"})
        elif kind == "support" and float(prev_close) >= float(prev_line) and close_now < line_now:
            rows.append({"timestamp": r["timestamp"], "strategy_id": "trendline_break", "direction": "short", "candidate": True, "trigger_ready": True, "primary_evidence": "support_break", "evidence_strength": float(r["strength"]), "notes": "validated_support_break"})
    return candidate_frame(rows)
