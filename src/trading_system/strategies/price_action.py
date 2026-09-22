from __future__ import annotations

import pandas as pd

from .common import candidate_frame, prepare_bars


def detect_price_action_candidates(bars: pd.DataFrame) -> pd.DataFrame:
    x = prepare_bars(bars)
    # Standalone PA baseline: rejection or engulfing plus a directional close.
    rows = []
    for _, r in x.iterrows():
        bull = bool(r.get("bullish_rejection", False)) or bool(r.get("engulfing_bullish", False))
        bear = bool(r.get("bearish_rejection", False)) or bool(r.get("engulfing_bearish", False))
        if bull and not bear:
            rows.append({"timestamp": r["timestamp"], "strategy_id": "price_action", "direction": "long", "candidate": True, "trigger_ready": True, "primary_evidence": "bullish_rejection_or_engulfing", "evidence_strength": float(r.get("body_ratio", 0.0) * 100.0), "notes": "standalone_pa_candidate"})
        elif bear and not bull:
            rows.append({"timestamp": r["timestamp"], "strategy_id": "price_action", "direction": "short", "candidate": True, "trigger_ready": True, "primary_evidence": "bearish_rejection_or_engulfing", "evidence_strength": float(r.get("body_ratio", 0.0) * 100.0), "notes": "standalone_pa_candidate"})
    return candidate_frame(rows)
