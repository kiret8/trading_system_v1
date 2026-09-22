from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .smc_rules import _sweep_stop, _select_smc_targets, generate_smc_setups
from .utils import prep

ENTRY_MODELS = ("fvg_origin", "fvg_ce", "order_block")


def materialize_smc_pre_entry_candidates(*, frames: dict[str, pd.DataFrame], features: dict[str, pd.DataFrame] | None = None,
                                          output_path: str | Path = "data/processed/v33_smc_diagnostics/smc_pre_entry_candidates.parquet",
                                          eq_tolerance: float = 0.50) -> pd.DataFrame:
    """Run SMC discovery once and persist the exact 132 pre-entry candidates."""
    features = features or {}
    candidates: list[dict] = []
    diagnostics: dict = {}
    generate_smc_setups(
        d1=frames["D1"], h4=frames["H4"], h1=frames["H1"],
        m15=frames["M15"], m5=frames["M5"],
        d1_feature=features.get("mtf_context_D1"),
        h4_feature=features.get("mtf_context_H4"),
        h1_feature=features.get("mtf_context_H1"),
        smc_h4=features.get("smc_H4"), smc_h1=features.get("smc_H1"),
        smc_m15=features.get("smc_M15"), smc_m5=features.get("smc_M5"),
        structure_h4=features.get("structure_H4"), structure_h1=features.get("structure_H1"),
        structure_m15=features.get("structure_M15"), structure_m5=features.get("structure_M5"),
        eq_tolerance=eq_tolerance,
        entry_model="fvg_ce",
        pre_entry_candidates=candidates,
        stop_after_pre_entry=True,
        diagnostics=diagnostics,
    )
    result = pd.DataFrame(candidates)
    if len(result) != 132:
        raise RuntimeError(f"Expected 132 pre-entry candidates, got {len(result)}")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(path, index=False)
    return result


def compare_materialized_entry_models(candidates: pd.DataFrame, m5: pd.DataFrame, *, max_execution_m5_bars: int = 36,
                                       stop_buffer_price: float = 0.25, min_tp1_r: float = 1.0,
                                       output_path: str | Path | None = None) -> pd.DataFrame:
    """Compare entry prices against the canonical V33.17 target materialization.

    Candidate TP levels were selected at FVG creation against the default FVG-origin
    entry. The comparison varies execution-entry geometry without using post-entry data.
    """
    required = {"candidate_index", "direction", "fvg_timestamp", "sweep_extreme", "tp1", "tp2", "tp3"}
    missing = required - set(candidates.columns)
    if missing:
        raise ValueError(f"Missing candidate columns: {sorted(missing)}")
    if len(candidates) != 132:
        raise ValueError(f"Expected 132 candidates, got {len(candidates)}")
    x = prep(m5)
    rows: list[dict] = []
    for candidate in candidates.sort_values("candidate_index").to_dict("records"):
        entries = {
            "fvg_origin": candidate.get("fvg_origin_entry"),
            "fvg_ce": candidate.get("fvg_ce_entry"),
            "order_block": candidate.get("order_block_entry"),
        }
        direction = str(candidate["direction"])
        for model in ENTRY_MODELS:
            entry = entries[model]
            sl = _sweep_stop(float(candidate["sweep_extreme"]), direction, stop_buffer_price)
            risk = None if entry is None or pd.isna(entry) else abs(float(entry) - sl)
            stop_side_ok = risk is not None and risk > 0 and ((direction == "bullish" and sl < float(entry)) or (direction == "bearish" and sl > float(entry)))
            entry_ok = entry is not None and not pd.isna(entry) and stop_side_ok
            # Target identity (tp1/tp2/tp3 price) is fixed per candidate and must never be
            # reselected here. Only per-entry-model *validity* is evaluated below.
            tp1 = candidate["tp1"]
            tp2 = candidate["tp2"]
            tp3 = candidate["tp3"]
            def on_reward_side(target):
                if target is None or pd.isna(target) or not entry_ok:
                    return False
                return float(target) > float(entry) if direction == "bullish" else float(target) < float(entry)

            def r_multiple(target):
                if target is None or pd.isna(target) or not entry_ok:
                    return None
                return ((float(target) - float(entry)) / risk if direction == "bullish"
                        else (float(entry) - float(target)) / risk)

            tp1_exists = tp1 is not None and not pd.isna(tp1)
            tp2_exists = tp2 is not None and not pd.isna(tp2)
            tp3_exists = tp3 is not None and not pd.isna(tp3)
            tp1_wrong_side = tp1_exists and entry_ok and not on_reward_side(tp1)
            tp2_wrong_side = tp2_exists and entry_ok and not on_reward_side(tp2)
            tp3_wrong_side = tp3_exists and entry_ok and not on_reward_side(tp3)

            # V33.16: TP1 is mandatory and must meet min_tp1_r; TP2/TP3 are optional.
            tp1_valid = entry_ok and tp1_exists and on_reward_side(tp1) and r_multiple(tp1) is not None and r_multiple(tp1) >= min_tp1_r
            tp2_beyond_tp1 = tp1_valid and tp2_exists and (
                (direction == "bullish" and tp2 > tp1) or (direction == "bearish" and tp2 < tp1)
            )
            tp2_valid = entry_ok and tp2_exists and on_reward_side(tp2) and tp2_beyond_tp1
            tp3_reference = tp2 if tp2_exists else tp1
            tp3_beyond_reference = tp3_exists and tp3_reference is not None and (
                (direction == "bullish" and tp3 > tp3_reference) or (direction == "bearish" and tp3 < tp3_reference)
            )
            tp3_valid = entry_ok and tp1_valid and tp3_exists and on_reward_side(tp3) and tp3_beyond_reference

            tp1_r = r_multiple(tp1) if tp1_exists else None
            tp2_r = r_multiple(tp2) if tp2_exists else None
            tp3_r = r_multiple(tp3) if tp3_exists else None
            tp3_ge_3r = bool(tp3_valid and tp3_r is not None and tp3_r >= 3.0)

            fill = None if not entry_ok else _fill_after(x, candidate["fvg_timestamp"], float(entry), max_execution_m5_bars)
            reason = None
            if not entry_ok:
                reason = "entry_or_stop_invalid"
            elif not tp1_exists:
                reason = "tp1_missing"
            elif not on_reward_side(tp1):
                reason = "tp1_behind_entry"
            elif tp1_r is None or tp1_r < min_tp1_r:
                reason = "tp1_below_min_r"
            elif tp2_exists and not on_reward_side(tp2):
                reason = "tp2_behind_entry"
            elif tp2_exists and not tp2_beyond_tp1:
                reason = "tp2_not_beyond_tp1"
            elif tp3_exists and not tp2_exists:
                reason = "tp3_requires_tp2"
            elif tp3_exists and not on_reward_side(tp3):
                reason = "tp3_behind_entry"
            elif tp3_exists and not tp3_beyond_reference:
                reason = "tp3_not_beyond_tp2"


            rows.append({**candidate, "entry_model": model, "entry": entry, "sl": sl, "risk": risk,
                         "tp1_r": tp1_r, "tp2_r": tp2_r, "tp3_r": tp3_r,
                         "tp1_valid": bool(tp1_valid), "tp2_valid": bool(tp2_valid), "tp3_valid": bool(tp3_valid),
                         "tp1_behind_entry": bool(tp1_wrong_side), "tp2_behind_entry": bool(tp2_wrong_side),
                         "tp3_behind_entry": bool(tp3_wrong_side),
                         "tp3_ge_3r": tp3_ge_3r, "stop_buffer_price": float(stop_buffer_price),
                         "stop_side_valid": bool(stop_side_ok),
                         "m5_fill": fill is not None, "fill_timestamp": fill,
                         "rejection_reason": reason})
    result = pd.DataFrame(rows)
    if len(result) != 396:
        raise RuntimeError(f"Expected 396 comparison rows, got {len(result)}")
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        result.to_parquet(path, index=False)
    return result


def _fill_after(m5: pd.DataFrame, start_ts, entry: float, max_bars: int):
    pos = int(m5.timestamp.searchsorted(pd.Timestamp(start_ts), side="right"))
    end = min(len(m5), pos + int(max_bars))
    for i in range(pos, end):
        row = m5.iloc[i]
        if float(row.low) <= entry <= float(row.high):
            return row.timestamp
    return None


def summarize_materialized_comparison(comparison: pd.DataFrame, *, summary_path: str | Path | None = None,
                                      overlap_path: str | Path | None = None) -> tuple[pd.DataFrame, dict]:
    summaries = []
    for model, group in comparison.groupby("entry_model", sort=False):
        valid = group.entry.notna()
        tp1_rows = group[group.tp1_valid]
        tp2_rows = group[group.tp2_valid]
        tp3_rows = group[group.tp3_valid]
        summaries.append({
            "entry_model": model, "total_candidates": len(group),
            "valid_entries": int(valid.sum()), "unavailable_entries": int((~valid).sum()),
            "tp1_valid": int(group.tp1_valid.sum()), "tp2_valid": int(group.tp2_valid.sum()),
            "tp3_valid": int(group.tp3_valid.sum()), "tp3_ge_3r": int(group.tp3_ge_3r.sum()),
            "tp1_behind_entry": int(group.tp1_behind_entry.sum()),
            "tp2_behind_entry": int(group.tp2_behind_entry.sum()),
            "tp3_behind_entry": int(group.tp3_behind_entry.sum()),
            "m5_fills": int(group.m5_fill.sum()),
            "fill_rate_valid_entries": float(group.m5_fill.sum() / valid.sum()) if valid.sum() else 0.0,
            "median_tp1_r": float(tp1_rows.tp1_r.median()) if len(tp1_rows) else None,
            "median_tp2_r": float(tp2_rows.tp2_r.median()) if len(tp2_rows) else None,
            "median_tp3_r": float(tp3_rows.tp3_r.median()) if len(tp3_rows) else None,
            "maximum_tp3_r": float(tp3_rows.tp3_r.max()) if len(tp3_rows) else None,
            "tp3_ge_2r": int((tp3_rows.tp3_r >= 2.0).sum()) if len(tp3_rows) else 0,
            "tp3_ge_2_5r": int((tp3_rows.tp3_r >= 2.5).sum()) if len(tp3_rows) else 0,
            "tp3_ge_3r_count": int((tp3_rows.tp3_r >= 3.0).sum()) if len(tp3_rows) else 0,
        })
    summary = pd.DataFrame(summaries)
    valid_sets = {m: set(g.loc[g.entry.notna(), "candidate_index"]) for m, g in comparison.groupby("entry_model")}
    overlap = {
        "all_three": len(valid_sets["fvg_origin"] & valid_sets["fvg_ce"] & valid_sets["order_block"]),
        "only_fvg_origin": len(valid_sets["fvg_origin"] - valid_sets["fvg_ce"] - valid_sets["order_block"]),
        "only_fvg_ce": len(valid_sets["fvg_ce"] - valid_sets["fvg_origin"] - valid_sets["order_block"]),
        "only_order_block": len(valid_sets["order_block"] - valid_sets["fvg_origin"] - valid_sets["fvg_ce"]),
        "origin_ce_only": len((valid_sets["fvg_origin"] & valid_sets["fvg_ce"]) - valid_sets["order_block"]),
        "origin_ob_only": len((valid_sets["fvg_origin"] & valid_sets["order_block"]) - valid_sets["fvg_ce"]),
        "ce_ob_only": len((valid_sets["fvg_ce"] & valid_sets["order_block"]) - valid_sets["fvg_origin"]),
    }
    if summary_path is not None:
        summary.to_csv(summary_path, index=False)
    if overlap_path is not None:
        Path(overlap_path).write_text(json.dumps(overlap, indent=2))
    return summary, overlap
