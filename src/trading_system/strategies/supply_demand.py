from __future__ import annotations

import pandas as pd

from .common import candidate_frame, empty_candidates


def detect_supply_demand_retests(retests: pd.DataFrame) -> pd.DataFrame:
    if retests.empty:
        return empty_candidates()
    x = retests.copy()
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
    x["zone_type"] = x["zone_type"].astype(str).str.lower()
    x["rejection_after_touch"] = x.get("rejection_after_touch", False).fillna(False).astype(bool)
    rows = []
    for _, r in x.sort_values("timestamp").iterrows():
        z = r["zone_type"]
        if z not in {"demand", "supply"} or not bool(r["rejection_after_touch"]):
            continue
        rows.append({
            "timestamp": r["timestamp"], "strategy_id": "supply_demand_retest",
            "direction": "long" if z == "demand" else "short", "candidate": True,
            "trigger_ready": True, "primary_evidence": f"{z}_retest_rejection",
            "evidence_strength": float(r.get("zone_evidence_score", 0.0) or 0.0),
            "notes": f"retest_number={int(r.get('retest_number', 1))};fresh={bool(r.get('zone_fresh_before_retest', False))}",
        })
    return candidate_frame(rows)
