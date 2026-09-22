from __future__ import annotations

from pathlib import Path
import argparse
import pandas as pd
import numpy as np

READY_STRATEGIES = {
    "trendline_break",
    "price_action",
    "supply_demand_retest",
}

CONFIRMATION_STRATEGIES = {
    "smc_continuation",
    "regular_divergence_reversal",
    "david_paul_reverse_divergence",
}


def _load(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    x = pd.read_parquet(path).copy()
    if "timestamp" in x.columns:
        x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
        x = x.sort_values("timestamp")
    return x.reset_index(drop=True)


def _merge_latest(candidates: pd.DataFrame, evaluation: pd.DataFrame) -> pd.DataFrame:
    if candidates.empty:
        return candidates.copy()
    x = candidates.copy()
    if evaluation.empty:
        return x
    keep = [c for c in [
        "timestamp", "strategy_state", "strategy_ready", "strategy_rejection_reason",
        "confluence_score_for_strategy", "location_confirmed", "structure_confirmed",
        "zone_retest_confirmed", "mtf_context_state", "mtf_conflict", "is_complete"
    ] if c in evaluation.columns]
    if keep:
        right = evaluation[keep].sort_values("timestamp").drop_duplicates("timestamp", keep="last")
        x = pd.merge_asof(x.sort_values("timestamp"), right, on="timestamp", direction="backward")
    return x


def build_strategy_entries(candidates: pd.DataFrame, evaluation: pd.DataFrame | None = None) -> pd.DataFrame:
    if candidates.empty:
        return pd.DataFrame(columns=[
            "timestamp", "strategy_id", "direction", "candidate", "entry_state",
            "trigger_type", "entry_ready", "confirmation_required", "reasons"
        ])
    x = candidates.copy()
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
    x = _merge_latest(x, evaluation if evaluation is not None else pd.DataFrame())
    x["candidate"] = x.get("candidate", True).fillna(False).astype(bool)
    x["trigger_ready"] = x.get("trigger_ready", False).fillna(False).astype(bool)
    x["strategy_id"] = x["strategy_id"].astype(str)

    rows = []
    for _, r in x.sort_values(["timestamp", "strategy_id"]).iterrows():
        sid = str(r["strategy_id"])
        direction = str(r.get("direction", "unknown"))
        reasons: list[str] = []
        trigger = str(r.get("primary_evidence", "strategy_trigger"))
        confirmation_required = sid in CONFIRMATION_STRATEGIES
        ready = bool(r["candidate"])

        if not ready:
            reasons.append("candidate_false")
            ready = False
        elif sid in READY_STRATEGIES:
            if not bool(r["trigger_ready"]):
                reasons.append("trigger_not_ready")
                ready = False
        elif sid == "smc_continuation":
            # An SMC candidate can be identified before a final trigger; keep it in review.
            if not bool(r["trigger_ready"]):
                reasons.append("smc_trigger_confirmation_pending")
                ready = False
        elif sid in {"regular_divergence_reversal", "david_paul_reverse_divergence"}:
            # Reversal strategies are intentionally never treated as automatic entries.
            reasons.append("reversal_requires_context_confirmation")
            if bool(r.get("structure_confirmed", False)) and bool(r.get("location_confirmed", False)) and bool(r["trigger_ready"]):
                ready = True
            else:
                ready = False
                if not bool(r.get("location_confirmed", False)):
                    reasons.append("location_confirmation_pending")
                if not bool(r.get("structure_confirmed", False)):
                    reasons.append("structure_confirmation_pending")
        else:
            reasons.append("strategy_confirmation_pending")
            ready = False

        state = "ENTRY_READY_REVIEW" if ready else "WAIT_CONFIRMATION"
        rows.append({
            "timestamp": r["timestamp"],
            "strategy_id": sid,
            "direction": direction,
            "candidate": bool(r["candidate"]),
            "entry_state": state,
            "trigger_type": trigger,
            "entry_ready": bool(ready),
            "confirmation_required": bool(confirmation_required),
            "reasons": "|".join(dict.fromkeys(reasons)),
        })
    return pd.DataFrame(rows)


def run(processed_dir: Path, output_dir: Path, tf: str) -> Path:
    candidates = _load(processed_dir / "strategies" / f"XAUUSD_{tf}_strategy_candidates.parquet")
    evaluation = _load(processed_dir / "strategy_evaluation" / f"XAUUSD_{tf}_strategy_evaluation.parquet")
    out = build_strategy_entries(candidates, evaluation)
    output_dir.mkdir(parents=True, exist_ok=True)
    dest = output_dir / f"XAUUSD_{tf}_strategy_entry.parquet"
    out.to_parquet(dest, index=False)
    return dest


def main() -> None:
    p = argparse.ArgumentParser(description="Strategy-specific entry readiness; research-only, no order execution.")
    p.add_argument("--input-dir", type=Path, default=Path("data/processed"))
    p.add_argument("--output-dir", type=Path, default=Path("data/processed/strategy_entry"))
    args = p.parse_args()
    for tf in ("M15", "M5"):
        dest = run(args.input_dir, args.output_dir, tf)
        x = pd.read_parquet(dest)
        print(f"{tf}: STRATEGY_ENTRY_ROWS={len(x):,} STATES={x['entry_state'].value_counts().to_dict()} -> {dest.resolve()}")


if __name__ == "__main__":
    main()
