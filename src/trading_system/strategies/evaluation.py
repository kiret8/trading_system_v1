from __future__ import annotations

from pathlib import Path
import argparse
import pandas as pd
import numpy as np

from .contracts import CONTRACTS


def _load(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    x = pd.read_parquet(path).copy()
    if "timestamp" in x.columns:
        x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
    return x.sort_values("timestamp").reset_index(drop=True)


def _asof_flag(base: pd.DataFrame, extra: pd.DataFrame, col: str, default=False) -> pd.Series:
    if extra.empty or col not in extra.columns:
        return pd.Series(default, index=base.index, dtype=bool)
    right = extra[["timestamp", col]].dropna(subset=["timestamp"]).sort_values("timestamp").drop_duplicates("timestamp", keep="last")
    merged = pd.merge_asof(base[["timestamp"]].sort_values("timestamp"), right, on="timestamp", direction="backward")
    return merged[col].fillna(default).astype(bool).set_axis(base.index)


def _evaluate_frame(candidates: pd.DataFrame, *, scoring: pd.DataFrame, mtf: pd.DataFrame, retests: pd.DataFrame, divergence: pd.DataFrame) -> pd.DataFrame:
    if candidates.empty:
        return candidates.copy()
    x = candidates.copy()
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
    for col in ("candidate", "trigger_ready"):
        if col in x.columns:
            x[col] = x[col].fillna(False).astype(bool)
    x["evidence_strength"] = pd.to_numeric(x.get("evidence_strength", 0), errors="coerce").fillna(0.0)

    score_cols = [c for c in ["confluence_score", "location_near_zone", "structure_direction", "price_action_bullish", "price_action_bearish", "mtf_context_state", "macro_conflict", "news_lock", "is_complete"] if c in scoring.columns]
    if score_cols:
        right = scoring[["timestamp", *score_cols]].drop_duplicates("timestamp", keep="last").sort_values("timestamp")
        x = pd.merge_asof(x.sort_values("timestamp"), right, on="timestamp", direction="backward")
    if not mtf.empty:
        cols = [c for c in ["mtf_context_state", "higher_timeframe_agreement", "mtf_conflict"] if c in mtf.columns and c not in x.columns]
        if cols:
            x = pd.merge_asof(x.sort_values("timestamp"), mtf[["timestamp", *cols]].sort_values("timestamp"), on="timestamp", direction="backward")

    x["location_confirmed"] = False
    x["structure_confirmed"] = False
    x["zone_retest_confirmed"] = False
    if "location_near_zone" in x.columns:
        x["location_confirmed"] = x["location_near_zone"].fillna(False).astype(bool)
    if "structure_direction" in x.columns:
        x["structure_confirmed"] = x["structure_direction"].fillna("unknown").astype(str).isin(["bullish", "bearish"])
    if not retests.empty and "retest_number" in retests.columns:
        rr = retests[["timestamp", "retest_number"]].copy().sort_values("timestamp").drop_duplicates("timestamp", keep="last")
        x = pd.merge_asof(x.sort_values("timestamp"), rr, on="timestamp", direction="backward")
        x["zone_retest_confirmed"] = pd.to_numeric(x["retest_number"], errors="coerce").fillna(0).gt(0)

    x["strategy_ready"] = False
    x["strategy_rejection_reason"] = ""
    base_score = x["confluence_score"] if "confluence_score" in x.columns else pd.Series(0.0, index=x.index)
    x["confluence_score_for_strategy"] = pd.to_numeric(base_score, errors="coerce").fillna(0.0)

    reasons = []
    readiness = []
    for _, r in x.iterrows():
        sid = str(r.get("strategy_id", ""))
        c = CONTRACTS.get(sid)
        rs: list[str] = []
        ready = bool(r.get("candidate", True))
        if c is None:
            rs.append("unknown_strategy")
            ready = False
        else:
            if float(r.get("evidence_strength", 0.0)) < c.min_evidence_strength:
                rs.append("weak_primary_evidence")
                ready = False
            if c.needs_trigger and not bool(r.get("trigger_ready", False)):
                rs.append("trigger_not_ready")
                ready = False
            if c.needs_location and not bool(r.get("location_confirmed", False)):
                rs.append("location_missing")
                ready = False
            if c.needs_structure and not bool(r.get("structure_confirmed", False)):
                rs.append("structure_missing")
                ready = False
            if c.needs_zone_retest and not bool(r.get("zone_retest_confirmed", False)):
                rs.append("zone_retest_missing")
                ready = False
            if sid in {"regular_divergence_reversal", "david_paul_reverse_divergence"} and str(r.get("direction", "")) not in {"long", "short"}:
                rs.append("direction_missing")
                ready = False
        reasons.append("|".join(rs))
        readiness.append(ready)

    x["strategy_ready"] = readiness
    x["strategy_rejection_reason"] = reasons
    x["strategy_state"] = np.where(x["strategy_ready"], "STRATEGY_READY", "NEEDS_CONFIRMATION")
    return x


def run(processed_dir: Path, output_dir: Path, tf: str) -> Path:
    candidates = _load(processed_dir / "strategies" / f"XAUUSD_{tf}_strategy_candidates.parquet")
    if candidates.empty:
        return output_dir / f"XAUUSD_{tf}_strategy_evaluation.parquet"
    scoring = _load(processed_dir / "scoring" / f"XAUUSD_{tf}_scoring.parquet")
    mtf = _load(processed_dir / "mtf_context" / f"XAUUSD_{tf}_mtf_context.parquet")
    retests = _load(processed_dir / "zone_retests" / f"XAUUSD_{tf}_retest.parquet")
    divergence = _load(processed_dir / "divergence" / f"XAUUSD_{tf}_divergence.parquet")
    out = _evaluate_frame(candidates, scoring=scoring, mtf=mtf, retests=retests, divergence=divergence)
    output_dir.mkdir(parents=True, exist_ok=True)
    dest = output_dir / f"XAUUSD_{tf}_strategy_evaluation.parquet"
    out.to_parquet(dest, index=False)
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate independent strategy candidates with strategy-specific prerequisites.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/strategy_evaluation"))
    args = parser.parse_args()
    for tf in ("M15", "M5"):
        dest = run(args.input_dir, args.output_dir, tf)
        if dest.exists():
            x = pd.read_parquet(dest)
            counts = x["strategy_state"].value_counts().to_dict() if not x.empty else {}
            print(f"{tf}: EVALUATION_ROWS={len(x):,} STATES={counts} -> {dest.resolve()}")
        else:
            print(f"{tf}: SKIP (missing candidates)")


if __name__ == "__main__":
    main()
