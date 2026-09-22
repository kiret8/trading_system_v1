from __future__ import annotations

import pandas as pd

from .common import candidate_frame, empty_candidates


def detect_regular_divergence_reversals(events: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return empty_candidates()
    x = events.copy()
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
    rows=[]
    for _, r in x.sort_values("timestamp").iterrows():
        kind=str(r.get("kind", ""))
        if kind not in {"regular_bullish", "regular_bearish"} or not bool(r.get("confirmed", True)):
            continue
        rows.append({"timestamp":r["timestamp"],"strategy_id":"regular_divergence_reversal","direction":"long" if kind.endswith("bullish") else "short","candidate":True,"trigger_ready":True,"primary_evidence":kind,"evidence_strength":float(r.get("strength",0.0)),"notes":"location_and_structure_required_later"})
    return candidate_frame(rows)
