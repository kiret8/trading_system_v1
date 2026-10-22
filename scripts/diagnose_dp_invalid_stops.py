from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SAVED_ARTIFACT_DIRNAME = "continuous_saved_pa_dp_tfb_20240910_20260910_1pct_uncapped"


def main_repo_root() -> Path:
    return ROOT.parents[1] / "trading_system_v1"


def default_saved_plans() -> Path:
    return (
        main_repo_root()
        / "outputs"
        / SAVED_ARTIFACT_DIRNAME
        / "pa_dp_saved_plans_used.parquet"
    )


def default_trade_log() -> Path:
    candidates = list(
        (ROOT / "outputs").glob("dp_tfb_two_year_25k_1pct_risk_cap4_*/trade_log.csv")
    )
    if not candidates:
        raise FileNotFoundError(
            "Could not auto-find the two-year trade_log.csv. Pass --trade-log explicitly."
        )
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _finite_number(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _direction(value: Any) -> str:
    raw = str(value).strip().lower()
    if raw in {"long", "buy", "bullish"}:
        return "long"
    if raw in {"short", "sell", "bearish"}:
        return "short"
    return raw


def diagnose_plan(plan: pd.Series) -> dict[str, Any]:
    entry = plan.get("entry_price")
    stop = plan.get("stop_price")
    target = plan.get("target_price")
    direction = _direction(plan.get("direction", ""))

    entry_ok = _finite_number(entry)
    stop_ok = _finite_number(stop)
    target_ok = _finite_number(target)
    if not entry_ok or not stop_ok:
        reason = "non_finite_entry_or_stop"
        stop_side_ok = False
        distance = None
    else:
        entry_value = float(entry)
        stop_value = float(stop)
        distance = abs(entry_value - stop_value)
        if direction == "long":
            stop_side_ok = stop_value < entry_value
        elif direction == "short":
            stop_side_ok = stop_value > entry_value
        else:
            stop_side_ok = False
        if direction not in {"long", "short"}:
            reason = "unsupported_direction"
        elif distance <= 0:
            reason = "zero_stop_distance"
        elif not stop_side_ok:
            reason = "stop_on_wrong_side_of_entry"
        else:
            reason = "source_plan_stop_is_valid"

    return {
        "source_direction_normalized": direction,
        "source_entry_finite": entry_ok,
        "source_stop_finite": stop_ok,
        "source_target_finite": target_ok,
        "source_stop_distance": distance,
        "source_stop_side_valid": stop_side_ok,
        "source_plan_diagnosis": reason,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Diagnose skipped_invalid_stop rows against the exact saved DP plans. "
            "This is read-only and does not regenerate signals or rerun the portfolio."
        )
    )
    parser.add_argument("--trade-log", type=Path, default=None)
    parser.add_argument("--saved-plans", type=Path, default=default_saved_plans())
    parser.add_argument("--output-csv", type=Path, default=None)
    args = parser.parse_args()

    trade_log_path = (
        args.trade_log.expanduser().resolve()
        if args.trade_log is not None
        else default_trade_log().resolve()
    )
    saved_plans_path = args.saved_plans.expanduser().resolve()
    if not trade_log_path.is_file():
        raise FileNotFoundError(f"Trade log not found: {trade_log_path}")
    if not saved_plans_path.is_file():
        raise FileNotFoundError(
            f"Saved plan source not found: {saved_plans_path}. "
            "Pass its actual path with --saved-plans."
        )

    trades = pd.read_csv(trade_log_path)
    needed_trade_columns = {"setup_id", "strategy", "status"}
    missing = needed_trade_columns - set(trades.columns)
    if missing:
        raise ValueError(f"Trade log missing columns: {sorted(missing)}")

    invalid = trades.loc[
        trades["status"].astype(str).eq("skipped_invalid_stop")
        & trades["strategy"].astype(str).str.strip().str.lower().eq(
            "david_paul_reverse_divergence"
        )
    ].copy()
    if invalid.empty:
        print(f"No DP skipped_invalid_stop rows found in {trade_log_path}")
        return 0

    plans = pd.read_parquet(saved_plans_path)
    required_plan_columns = {
        "setup_id",
        "strategy",
        "direction",
        "entry_time",
        "entry_price",
        "stop_price",
        "target_price",
    }
    missing = required_plan_columns - set(plans.columns)
    if missing:
        raise ValueError(f"Saved plans missing columns: {sorted(missing)}")

    plans = plans.copy()
    plans["setup_id"] = plans["setup_id"].astype(str)
    invalid["setup_id"] = invalid["setup_id"].astype(str)
    plans["strategy_normalized"] = plans["strategy"].astype(str).str.strip().str.lower()
    plans = plans.loc[
        plans["strategy_normalized"].eq("david_paul_reverse_divergence")
    ].copy()

    duplicates = plans["setup_id"].duplicated(keep=False)
    if duplicates.any():
        duplicate_ids = plans.loc[duplicates, "setup_id"].unique().tolist()
        raise ValueError(
            "Saved DP plans have duplicate setup_id values; cannot safely map skipped rows. "
            f"Examples: {duplicate_ids[:10]}"
        )

    # Keep optional provenance columns when present, but do not depend on them.
    optional = [
        "stop_basis",
        "target_basis",
        "reward_r",
        "source_timeframe",
        "setup_tf",
        "origin_time",
        "confirmation_time",
        "trigger_time",
        "metadata",
    ]
    base_columns = [
        "setup_id", "direction", "entry_time", "entry_price", "stop_price",
        "target_price", "strategy_normalized",
    ]
    source_columns = base_columns + [column for column in optional if column in plans.columns]
    joined = invalid[
        ["setup_id", "entry_time", "reason", "intended_risk", "equity_before_entry"]
    ].rename(columns={"entry_time": "trade_log_entry_time", "reason": "trade_log_reason"})
    joined = joined.merge(
        plans[source_columns].rename(
            columns={
                "direction": "source_direction",
                "entry_time": "source_entry_time",
                "entry_price": "source_entry_price",
                "stop_price": "source_stop_price",
                "target_price": "source_target_price",
                "strategy_normalized": "source_strategy",
                "stop_basis": "source_stop_basis",
                "target_basis": "source_target_basis",
                "reward_r": "source_reward_r",
                "source_timeframe": "source_source_timeframe",
                "setup_tf": "source_setup_tf",
                "origin_time": "source_origin_time",
                "confirmation_time": "source_confirmation_time",
                "trigger_time": "source_trigger_time",
                "metadata": "source_metadata",
            }
        ),
        how="left",
        on="setup_id",
        validate="one_to_one",
        indicator=True,
    )

    diagnosis_rows: list[dict[str, Any]] = []
    for _, row in joined.iterrows():
        source = pd.Series(
            {
                "direction": row.get("source_direction"),
                "entry_price": row.get("source_entry_price"),
                "stop_price": row.get("source_stop_price"),
                "target_price": row.get("source_target_price"),
            }
        )
        diagnosis = diagnose_plan(source) if row["_merge"] == "both" else {
            "source_direction_normalized": None,
            "source_entry_finite": False,
            "source_stop_finite": False,
            "source_target_finite": False,
            "source_stop_distance": None,
            "source_stop_side_valid": False,
            "source_plan_diagnosis": "setup_id_not_found_in_saved_plans",
        }
        diagnosis_rows.append(diagnosis)
    joined = pd.concat([joined.reset_index(drop=True), pd.DataFrame(diagnosis_rows)], axis=1)

    out_path = (
        args.output_csv.expanduser().resolve()
        if args.output_csv is not None
        else trade_log_path.parent / "invalid_stop_diagnosis.csv"
    )
    joined.to_csv(out_path, index=False)

    pd.set_option("display.max_columns", 40)
    pd.set_option("display.width", 240)
    print(f"Trade log:   {trade_log_path}")
    print(f"Saved plans: {saved_plans_path}")
    print(f"Invalid DP rows: {len(joined)}")
    print(f"Matched source plans: {int(joined['_merge'].eq('both').sum())}")
    print(f"Diagnosis CSV: {out_path}")
    print("\nDIAGNOSIS COUNTS:")
    print(joined["source_plan_diagnosis"].value_counts(dropna=False).to_string())
    display_columns = [
        "setup_id",
        "trade_log_entry_time",
        "source_entry_time",
        "source_direction",
        "source_entry_price",
        "source_stop_price",
        "source_target_price",
        "source_stop_distance",
        "source_stop_side_valid",
        "source_plan_diagnosis",
    ]
    display_columns.extend(
        column for column in (
            "source_stop_basis",
            "source_setup_tf",
            "source_origin_time",
            "source_confirmation_time",
            "source_trigger_time",
        ) if column in joined.columns
    )
    print("\nPER-SETUP SOURCE VALUES:")
    print(joined[display_columns].to_string(index=False))
    print(
        "\nNo plans were changed and no replay was run. "
        "A stop on the wrong side may mean the setup was invalidated before entry; "
        "do not automatically move the stop until that is verified."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
