from __future__ import annotations

import pandas as pd

from .common import candidate_frame, empty_candidates


def detect_smc_candidates(events: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return empty_candidates()
    x = events.copy()
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
    x["event"] = x["event"].astype(str).str.upper()
    x["direction"] = x.get("direction", "unknown").fillna("unknown").astype(str).str.lower()
    # Standalone SMC candidate events: liquidity sweep is a trigger; displacement and FVG are continuation evidence.
    rows = []
    priority = {"LIQUIDITY_SWEEP": 3, "ORDER_BLOCK_CANDIDATE": 2, "FVG": 2, "DISPLACEMENT": 1}
    for _, r in x.sort_values(["timestamp", "event"]).iterrows():
        event = str(r["event"])
        if event not in priority or r["direction"] not in {"bullish", "bearish"}:
            continue
        rows.append({"timestamp": r["timestamp"], "strategy_id": "smc_continuation", "direction": "long" if r["direction"] == "bullish" else "short", "candidate": True, "trigger_ready": event == "LIQUIDITY_SWEEP", "primary_evidence": event.lower(), "evidence_strength": float(priority[event] * 25), "notes": "independent_smc_candidate"})
    return candidate_frame(rows)
