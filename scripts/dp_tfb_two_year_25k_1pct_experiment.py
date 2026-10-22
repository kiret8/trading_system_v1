from __future__ import annotations

import argparse
import hashlib
import sys
import numpy as np
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from scripts import combined_pa_no_h1_rejection_dp_tfb_experiment as engine
from trading_system.fundamental.replay import prepare_news_events
from trading_system.strategy_v33.trend_following_breakout import (
    TrendFollowingBreakoutConfig,
    h4_breakout_table,
)

START = pd.Timestamp("2024-09-10T00:00:00Z")
MID = pd.Timestamp("2025-09-10T00:00:00Z")
END = pd.Timestamp("2026-09-10T00:00:00Z")
INITIAL_CAPITAL = 25_000.0
RISK_FRACTION = 0.01
AGGREGATE_OPEN_RISK_CAP: float | None = None
BREAKOUT_MAX_POSITIONS: int | None = None
ENTRY_SLIPPAGE_PRICE = 0.02
DP_STRATEGY = "david_paul_reverse_divergence"
TFB_STRATEGY = engine.BREAKOUT_NAME
STRATEGIES = (DP_STRATEGY, TFB_STRATEGY)
SAVED_ARTIFACT_DIRNAME = "continuous_saved_pa_dp_tfb_20240910_20260910_1pct_uncapped"
EXPERIMENT_ID = "dp_tfb_two_year_25k_1pct_risk_cap4_20240910_20260910"


def main_repo_root() -> Path:
    return ROOT.parents[1] / "trading_system_v1"


def default_data_root() -> Path:
    shared_repo_data = main_repo_root() / "data"
    return shared_repo_data if shared_repo_data.is_dir() else ROOT / "data"


def default_saved_artifact_dir() -> Path:
    return main_repo_root() / "outputs" / SAVED_ARTIFACT_DIRNAME


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def select_david_paul_plans(
    plans: pd.DataFrame,
    *,
    start: pd.Timestamp = START,
    end: pd.Timestamp = END,
) -> pd.DataFrame:
    """Select only causal DP plans inside [start, end), rejecting ambiguous plans."""
    required = {
        "setup_id",
        "strategy",
        "direction",
        "entry_time",
        "entry_price",
        "stop_price",
        "target_price",
    }
    missing = required - set(plans.columns)
    if missing:
        raise ValueError(f"Generated plan file is missing required columns: {sorted(missing)}")

    selected = plans.copy()
    selected["setup_id"] = selected["setup_id"].astype(str)
    selected["strategy"] = selected["strategy"].astype(str).str.strip().str.lower()
    selected["entry_time"] = pd.to_datetime(selected["entry_time"], utc=True, errors="raise")
    selected = selected.loc[
        selected["strategy"].eq(DP_STRATEGY)
        & selected["entry_time"].ge(pd.Timestamp(start))
        & selected["entry_time"].lt(pd.Timestamp(end))
    ].copy()

    if selected["setup_id"].duplicated().any():
        duplicate_ids = selected.loc[
            selected["setup_id"].duplicated(keep=False), "setup_id"
        ].tolist()
        raise ValueError(f"Duplicate DP setup_id values in selected period: {duplicate_ids[:10]}")
    if selected.empty:
        raise ValueError(
            f"No {DP_STRATEGY} plans found in [{pd.Timestamp(start)}, {pd.Timestamp(end)}). "
            "Check that the plan generator and historical data cover both years."
        )
    return selected.sort_values(["entry_time", "setup_id"]).reset_index(drop=True)


def partition_david_paul_plans_by_stop_validity(
    plans: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate executable DP plans from invalid pivot-stop plans without modifying prices.

    A bullish/long setup needs stop < entry. A bearish/short setup needs stop > entry.
    Invalid historical plans are returned for an explicit audit file, not silently discarded.
    """
    required = {"direction", "entry_price", "stop_price"}
    missing = required - set(plans.columns)
    if missing:
        raise ValueError(f"DP plan frame missing stop-validation columns: {sorted(missing)}")

    selected = plans.copy()
    directions = selected["direction"].astype(str).str.strip().str.lower()
    entries = pd.to_numeric(selected["entry_price"], errors="coerce")
    stops = pd.to_numeric(selected["stop_price"], errors="coerce")
    finite_prices = pd.Series(
        np.isfinite(entries.to_numpy(dtype=float, na_value=np.nan))
        & np.isfinite(stops.to_numpy(dtype=float, na_value=np.nan)),
        index=selected.index,
    )
    valid_long = directions.isin(["bullish", "long"]) & stops.lt(entries)
    valid_short = directions.isin(["bearish", "short"]) & stops.gt(entries)
    valid = finite_prices & (valid_long | valid_short)

    reasons = pd.Series("divergence_pivot_stop_on_wrong_side_of_entry", index=selected.index, dtype=object)
    reasons.loc[~finite_prices] = "missing_or_non_finite_entry_or_stop"
    reasons.loc[~directions.isin(["bullish", "bearish", "long", "short"])] = "unsupported_direction"

    invalid = selected.loc[~valid].copy()
    invalid["stop_validation_reason"] = reasons.loc[~valid]
    invalid["stop_validation_direction"] = directions.loc[~valid]
    invalid["stop_validation_entry_price"] = entries.loc[~valid]
    invalid["stop_validation_stop_price"] = stops.loc[~valid]

    executable = selected.loc[valid].copy().reset_index(drop=True)
    invalid = invalid.reset_index(drop=True)
    return executable, invalid


def reanchor_invalid_dp_stops_to_m5_structure(
    invalid_plans: pd.DataFrame,
    m5_bars: pd.DataFrame,
    *,
    lookback_bars: int = 12,
    stop_buffer_price: float = 0.02,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create an explicitly alternative DP stop variant using recent M5 structure.

    Only plans already diagnosed with a wrong-side pivot stop are candidates.
    For bullish plans, place the stop below the minimum low of the last completed
    M5 bars with timestamps strictly before the plan timestamp; this avoids using
    the entry bar's high/low if timestamps label bar opens. For bearish plans, place
    above the maximum high. Recalculate TP at the plan's original R multiple. Never move
    a stop silently: the returned audit contains original and proposed levels.
    """
    if lookback_bars < 1:
        raise ValueError("lookback_bars must be >= 1")
    if not np.isfinite(stop_buffer_price) or stop_buffer_price < 0:
        raise ValueError("stop_buffer_price must be a finite non-negative price")

    plan_required = {
        "setup_id", "direction", "entry_time", "entry_price",
        "stop_price", "target_price",
    }
    plan_missing = plan_required - set(invalid_plans.columns)
    if plan_missing:
        raise ValueError(f"Invalid DP plans missing columns: {sorted(plan_missing)}")
    bar_required = {"timestamp", "high", "low"}
    bar_missing = bar_required - set(m5_bars.columns)
    if bar_missing:
        raise ValueError(f"M5 frame missing structural columns: {sorted(bar_missing)}")

    bars = m5_bars.copy()
    bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True, errors="raise")
    bars["high"] = pd.to_numeric(bars["high"], errors="coerce")
    bars["low"] = pd.to_numeric(bars["low"], errors="coerce")
    if "is_complete" in bars.columns:
        bars = bars.loc[bars["is_complete"].fillna(False)].copy()
    bars = (
        bars.loc[
            bars["high"].map(np.isfinite)
            & bars["low"].map(np.isfinite)
            & bars["high"].ge(bars["low"])
        ]
        .sort_values("timestamp")
        .drop_duplicates("timestamp", keep="last")
        .reset_index(drop=True)
    )

    repaired_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    for _, source in invalid_plans.iterrows():
        row = source.to_dict()
        direction_raw = str(source.get("direction", "")).strip().lower()
        direction = {
            "bullish": "long", "long": "long",
            "bearish": "short", "short": "short",
        }.get(direction_raw)
        entry = pd.to_numeric(pd.Series([source.get("entry_price")]), errors="coerce").iloc[0]
        old_stop = pd.to_numeric(pd.Series([source.get("stop_price")]), errors="coerce").iloc[0]
        old_target = pd.to_numeric(pd.Series([source.get("target_price")]), errors="coerce").iloc[0]
        try:
            entry_time = pd.to_datetime(source["entry_time"], utc=True, errors="raise")
        except (ValueError, TypeError, KeyError):
            entry_time = pd.NaT

        audit = {
            "setup_id": source.get("setup_id"),
            "direction": direction_raw,
            "entry_time": entry_time,
            "original_entry_price": entry,
            "original_stop_price": old_stop,
            "original_target_price": old_target,
            "new_stop_price": None,
            "new_target_price": None,
            "original_reward_r": None,
            "bars_available": 0,
            "lookback_bars_requested": lookback_bars,
            "stop_buffer_price": stop_buffer_price,
            "repair_status": "unresolved",
            "repair_reason": "",
        }

        if direction is None or not all(np.isfinite(float(v)) for v in (entry, old_stop, old_target)):
            audit["repair_reason"] = "unsupported_direction_or_non_finite_plan_prices"
            audit_rows.append(audit)
            continue

        original_stop_wrong_side = (
            old_stop >= entry if direction == "long" else old_stop <= entry
        )
        if not original_stop_wrong_side:
            audit["repair_reason"] = "not_a_wrong_side_stop"
            audit_rows.append(audit)
            continue

        # Use only bars timestamped before entry_time; do not use the entry/trigger bar.
        history = bars.loc[bars["timestamp"].lt(entry_time)].tail(lookback_bars)
        audit["bars_available"] = int(len(history))
        if len(history) < lookback_bars:
            audit["repair_reason"] = "insufficient_completed_m5_history"
            audit_rows.append(audit)
            continue

        if direction == "long":
            new_stop = float(history["low"].min()) - stop_buffer_price
        else:
            new_stop = float(history["high"].max()) + stop_buffer_price

        if (direction == "long" and new_stop >= entry) or (
            direction == "short" and new_stop <= entry
        ):
            audit["repair_reason"] = "recent_m5_structure_did_not_yield_valid_stop"
            audit_rows.append(audit)
            continue

        old_risk_distance = abs(float(entry) - float(old_stop))
        old_reward_distance = abs(float(old_target) - float(entry))
        reward_r = (
            old_reward_distance / old_risk_distance
            if old_risk_distance > 0 and old_reward_distance > 0
            else None
        )
        if reward_r is None or not np.isfinite(reward_r) or reward_r <= 0:
            audit["repair_reason"] = "could_not_infer_original_reward_multiple"
            audit_rows.append(audit)
            continue

        new_risk_distance = abs(float(entry) - new_stop)
        if direction == "long":
            new_target = float(entry) + reward_r * new_risk_distance
        else:
            new_target = float(entry) - reward_r * new_risk_distance

        row["stop_price"] = new_stop
        row["target_price"] = new_target
        if "stop_basis" in row:
            row["stop_basis"] = "m5_recent_12_bar_extreme_reanchored"
        row["stop_repair_applied"] = True
        row["original_stop_price"] = float(old_stop)
        row["original_target_price"] = float(old_target)
        row["original_reward_r"] = float(reward_r)
        row["repair_stop_basis"] = "m5_recent_12_bar_extreme_reanchored"
        repaired_rows.append(row)

        audit.update(
            {
                "new_stop_price": new_stop,
                "new_target_price": new_target,
                "original_reward_r": float(reward_r),
                "repair_status": "reanchored",
                "repair_reason": "m5_recent_structure_with_buffer",
            }
        )
        audit_rows.append(audit)

    repaired = pd.DataFrame(repaired_rows, columns=list(invalid_plans.columns) + [
        column for column in (
            "stop_repair_applied", "original_stop_price", "original_target_price",
            "original_reward_r", "repair_stop_basis",
        ) if column not in invalid_plans.columns
    ])
    audit_frame = pd.DataFrame(audit_rows)
    return repaired.reset_index(drop=True), audit_frame.reset_index(drop=True)


def select_breakout_signals(
    signals: pd.DataFrame,
    *,
    start: pd.Timestamp = START,
    end: pd.Timestamp = END,
) -> pd.DataFrame:
    """Validate and select the already-saved TFB signals for the two-year window."""
    required = {"signal_id", "direction", "signal_time", "signal_close", "atr"}
    missing = required - set(signals.columns)
    if missing:
        raise ValueError(f"Saved TFB signals are missing required columns: {sorted(missing)}")

    selected = signals.copy()
    selected["signal_id"] = selected["signal_id"].astype(str)
    selected["direction"] = selected["direction"].astype(str).str.strip().str.lower()
    selected["signal_time"] = pd.to_datetime(selected["signal_time"], utc=True, errors="raise")
    selected["signal_close"] = pd.to_numeric(selected["signal_close"], errors="raise")
    selected["atr"] = pd.to_numeric(selected["atr"], errors="raise")
    selected = selected.loc[
        selected["signal_time"].ge(pd.Timestamp(start))
        & selected["signal_time"].lt(pd.Timestamp(end))
    ].copy()

    if selected["signal_id"].duplicated().any():
        duplicate_ids = selected.loc[
            selected["signal_id"].duplicated(keep=False), "signal_id"
        ].tolist()
        raise ValueError(f"Duplicate saved TFB signal_id values: {duplicate_ids[:10]}")
    if not selected["direction"].isin(["long", "short"]).all():
        raise ValueError("Saved TFB signals contain unsupported directions; expected long/short.")
    if not pd.to_numeric(selected["atr"], errors="coerce").gt(0).all():
        raise ValueError("Saved TFB signals contain a missing or non-positive ATR.")
    if selected.empty:
        raise ValueError(
            f"No saved TFB signals found in [{pd.Timestamp(start)}, {pd.Timestamp(end)})."
        )
    return selected.sort_values(["signal_time", "signal_id"]).reset_index(drop=True)


def combine_news_frames(early: pd.DataFrame, recent: pd.DataFrame) -> pd.DataFrame:
    """Join the two source datasets used by the prior continuous replay, removing overlap."""
    combined = pd.concat([early, recent], ignore_index=True, sort=False)
    identity_columns = [
        column
        for column in ("published_at", "event_at", "currency", "impact", "title")
        if column in combined.columns
    ]
    if len(identity_columns) >= 3:
        combined = combined.drop_duplicates(subset=identity_columns, keep="last")
    else:
        combined = combined.drop_duplicates()
    return combined.reset_index(drop=True)


def build_execution_config() -> engine.SharedExecutionConfig:
    """Fixed 1% risk per entry, with no aggregate cap or TFB concurrency cap."""
    return engine.SharedExecutionConfig(
        initial_capital=INITIAL_CAPITAL,
        risk_fraction=RISK_FRACTION,
        risk_tiers=(RISK_FRACTION,),
        max_total_open_risk=AGGREGATE_OPEN_RISK_CAP,
        entry_slippage_price=ENTRY_SLIPPAGE_PRICE,
        breakout_max_positions=BREAKOUT_MAX_POSITIONS,
    )


def summarize_closed_trades(trades: pd.DataFrame) -> dict[str, Any]:
    """Metrics for a set of already-filtered closed trades."""
    if trades.empty:
        closed = trades.copy()
    elif "status" in trades.columns:
        closed = trades.loc[trades["status"].eq("closed")].copy()
    else:
        closed = trades.copy()

    pnl = pd.to_numeric(
        closed.get("pnl", pd.Series(index=closed.index, dtype=float)),
        errors="coerce",
    ).fillna(0.0)
    wins = pnl.loc[pnl.gt(0)]
    losses = pnl.loc[pnl.lt(0)]
    risk = pd.to_numeric(
        closed.get("actual_risk", pd.Series(index=closed.index, dtype=float)),
        errors="coerce",
    )
    valid_risk = risk.gt(0)
    r_multiple = pnl.loc[valid_risk] / risk.loc[valid_risk]
    gross_profit = float(wins.sum())
    gross_loss = float(losses.sum())
    pf = (
        gross_profit / abs(gross_loss)
        if gross_loss < 0
        else (float("inf") if gross_profit > 0 else None)
    )
    count = int(len(closed))
    return {
        "closed_trades": count,
        "wins": int(pnl.gt(0).sum()),
        "losses": int(pnl.lt(0).sum()),
        "win_rate": float(pnl.gt(0).mean()) if count else None,
        "net_pnl": float(pnl.sum()),
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "profit_factor": pf,
        "expectancy_r": float(r_multiple.mean()) if len(r_multiple) else None,
    }


def yearly_windows() -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    return [
        ("year_1_2024-09-10_to_2025-09-10", START, MID),
        ("year_2_2025-09-10_to_2026-09-10", MID, END),
    ]


def _coverage(path: Path, *, start: pd.Timestamp, end: pd.Timestamp) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required historical frame: {path}")
    frame = pd.read_parquet(path, columns=["timestamp"])
    stamps = pd.to_datetime(frame["timestamp"], utc=True, errors="raise")
    in_period = stamps.loc[stamps.ge(start) & stamps.lt(end)]
    if in_period.empty:
        raise RuntimeError(f"No timestamps from the requested two-year period exist in {path}")
    first = pd.Timestamp(in_period.min())
    last = pd.Timestamp(in_period.max())
    tolerance = pd.Timedelta(days=2)
    if first > start + tolerance or last < end - tolerance:
        raise RuntimeError(
            f"Historical data does not cover the full requested period for {path.name}. "
            f"Available in-period bars: {first.isoformat()} through {last.isoformat()}; "
            f"required period: [{start.isoformat()}, {end.isoformat()}). "
            "Supply an input directory containing both test years with --input-dir."
        )
    return {
        "path": str(path.resolve()),
        "in_period_rows": int(len(in_period)),
        "first_in_period_timestamp": first.isoformat(),
        "last_in_period_timestamp": last.isoformat(),
    }


def _strategy_rows(trades: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for strategy in STRATEGIES:
        all_rows = trades.loc[trades["strategy"].astype(str).eq(strategy)].copy()
        contribution = summarize_closed_trades(all_rows)
        statuses = all_rows["status"].astype(str) if "status" in all_rows else pd.Series(dtype=str)
        contribution.update(
            {
                "strategy": strategy,
                "trade_events": int(len(all_rows)),
                "trades_opened": int(statuses.isin(["closed", "open_at_end"]).sum()),
                "skipped_setups": int(statuses.str.startswith("skipped_").sum()),
                "skips_minimum_lot": int(statuses.str.contains("minimum_lot", regex=False).sum()),
                "skips_risk_cap": int(statuses.str.contains("max_total_open_risk", regex=False).sum()),
                "skips_news": int(statuses.str.contains("news", regex=False).sum()),
            }
        )
        rows.append(contribution)
    return rows


def _yearly_rows(trades: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, start, end in yearly_windows():
        if trades.empty or "exit_time" not in trades.columns:
            closed_in_window = trades.iloc[0:0].copy()
        else:
            closed = trades.loc[trades["status"].eq("closed")].copy()
            exit_time = pd.to_datetime(closed["exit_time"], utc=True, errors="coerce")
            closed_in_window = closed.loc[exit_time.ge(start) & exit_time.lt(end)].copy()
        for strategy in ("combined", *STRATEGIES):
            subset = (
                closed_in_window
                if strategy == "combined"
                else closed_in_window.loc[
                    closed_in_window["strategy"].astype(str).eq(strategy)
                ]
            )
            rows.append(
                {
                    "period": label,
                    "period_start": start.isoformat(),
                    "period_end_exclusive": end.isoformat(),
                    "strategy": strategy,
                    **summarize_closed_trades(subset),
                    "capital_reset_at_boundary": False,
                    "basis": "closed trades assigned by exit_time; one continuous two-year account",
                }
            )
    return rows


def _parse_args() -> argparse.Namespace:
    saved_dir = default_saved_artifact_dir()
    data_root = default_data_root()
    parser = argparse.ArgumentParser(
        description=(
            "Two-year continuous replay using only saved David Paul plans and saved TFB signals, "
            "with USD 25,000 starting equity and fixed 1% risk per entry."
        )
    )
    parser.add_argument("--data-root", type=Path, default=data_root)
    parser.add_argument(
        "--invalid-dp-stop-policy",
        choices=("exclude", "m5_12bar_structure"),
        default="exclude",
        help=(
            "How to handle DP plans whose divergence-pivot stop is on the wrong side. "
            "'exclude' preserves the baseline; 'm5_12bar_structure' tests an alternative "
            "stop based on the last 12 M5 bars, with original R multiple preserved."
        ),
    )
    parser.add_argument(
        "--m5-path",
        type=Path,
        default=None,
        help="Optional path to XAUUSD M5 parquet; defaults to <input-dir>/XAUUSD_M5.parquet.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=data_root / "processed" / "live_mt5_reference_period",
    )
    parser.add_argument(
        "--saved-plans",
        type=Path,
        default=saved_dir / "pa_dp_saved_plans_used.parquet",
    )
    parser.add_argument(
        "--tfb-signals",
        type=Path,
        default=saved_dir / "tfb_signals_from_saved_bars.parquet",
    )
    parser.add_argument(
        "--news-2024-2025-path",
        type=Path,
        default=data_root
        / "processed"
        / "fundamental_20240910_20250910"
        / "news_events_true_replay_20240910_20250910.parquet",
    )
    parser.add_argument(
        "--news-path",
        type=Path,
        default=data_root / "processed" / "fundamental" / "news_events_true_replay.parquet",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="New output directory. Must not already exist; defaults to a timestamped outputs/ directory.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    data_root = args.data_root.expanduser().resolve()
    input_dir = args.input_dir.expanduser().resolve()
    saved_plans_path = args.saved_plans.expanduser().resolve()
    tfb_signals_path = args.tfb_signals.expanduser().resolve()
    early_news_path = args.news_2024_2025_path.expanduser().resolve()
    current_news_path = args.news_path.expanduser().resolve()

    m1_path = input_dir / "XAUUSD_M1.parquet"
    h4_path = input_dir / "XAUUSD_H4.parquet"
    required_paths = (
        saved_plans_path,
        tfb_signals_path,
        m1_path,
        h4_path,
        early_news_path,
        current_news_path,
    )
    missing = [str(path) for path in required_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing required saved replay inputs. This runner will not regenerate them:\n"
            + "\n".join(missing)
        )

    data_coverage = {
        "M1": _coverage(m1_path, start=START, end=END),
        "H4": _coverage(h4_path, start=START, end=END),
    }

    out_root = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else ROOT
        / "outputs"
        / f"{EXPERIMENT_ID}_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}"
    )
    if out_root.exists():
        raise FileExistsError(
            f"Output directory already exists: {out_root}. Choose another --output-dir; "
            "this runner never overwrites a previous experiment."
        )
    out_root.mkdir(parents=True, exist_ok=False)

    print("Loading saved annual DP plans; retaining only DP rows.", flush=True)
    saved_plans = pd.read_parquet(saved_plans_path)
    dp_plans_selected = select_david_paul_plans(saved_plans, start=START, end=END)
    dp_plans_valid, invalid_dp_plans = partition_david_paul_plans_by_stop_validity(
        dp_plans_selected
    )
    stop_repair_audit = invalid_dp_plans.copy()
    repaired_dp_plans = pd.DataFrame(columns=dp_plans_valid.columns)
    m5_path = (
        args.m5_path.expanduser().resolve()
        if args.m5_path is not None
        else input_dir / "XAUUSD_M5.parquet"
    )
    if args.invalid_dp_stop_policy == "m5_12bar_structure":
        if not m5_path.is_file():
            raise FileNotFoundError(
                "The M5 re-anchored stop experiment requires M5 historical candles. "
                f"Expected {m5_path}; pass --m5-path if the file is elsewhere. "
                "The baseline exclude policy does not require M5 data."
            )
        print(f"Loading M5 bars for alternative DP structural stops: {m5_path}", flush=True)
        m5_bars = pd.read_parquet(m5_path)
        repaired_dp_plans, stop_repair_audit = reanchor_invalid_dp_stops_to_m5_structure(
            invalid_dp_plans,
            m5_bars,
            lookback_bars=12,
            stop_buffer_price=0.02,
        )
        repaired_ids = set(repaired_dp_plans["setup_id"].astype(str))
        unresolved_ids = set(invalid_dp_plans["setup_id"].astype(str)) - repaired_ids
        invalid_dp_plans_remaining = invalid_dp_plans.loc[
            invalid_dp_plans["setup_id"].astype(str).isin(unresolved_ids)
        ].copy()
        dp_plans = pd.concat([dp_plans_valid, repaired_dp_plans], ignore_index=True, sort=False)
        dp_plans = dp_plans.sort_values(["entry_time", "setup_id"]).reset_index(drop=True)
        print(
            f"DP plans re-anchored to M5 structure={len(repaired_dp_plans):,}; "
            f"still excluded after audit={len(invalid_dp_plans_remaining):,}.",
            flush=True,
        )
    else:
        invalid_dp_plans_remaining = invalid_dp_plans.copy()
        dp_plans = dp_plans_valid.copy()
        stop_repair_audit = stop_repair_audit.copy()
        stop_repair_audit["repair_status"] = "excluded_baseline"
        stop_repair_audit["repair_reason"] = stop_repair_audit.get(
            "stop_validation_reason", pd.Series("wrong_side_stop", index=stop_repair_audit.index)
        )
    dp_selected_counts = {
        label: int(
            (
                dp_plans_selected["entry_time"].ge(start)
                & dp_plans_selected["entry_time"].lt(end)
            ).sum()
        )
        for label, start, end in yearly_windows()
    }
    dp_counts = {
        label: int(
            (dp_plans["entry_time"].ge(start) & dp_plans["entry_time"].lt(end)).sum()
        )
        for label, start, end in yearly_windows()
    }
    invalid_dp_counts = {
        label: int(
            (
                pd.to_datetime(invalid_dp_plans["entry_time"], utc=True).ge(start)
                & pd.to_datetime(invalid_dp_plans["entry_time"], utc=True).lt(end)
            ).sum()
        )
        for label, start, end in yearly_windows()
    }
    invalid_dp_remaining_counts = {
        label: int(
            (
                pd.to_datetime(invalid_dp_plans_remaining["entry_time"], utc=True).ge(start)
                & pd.to_datetime(invalid_dp_plans_remaining["entry_time"], utc=True).lt(end)
            ).sum()
        )
        for label, start, end in yearly_windows()
    }
    audit_path = out_root / "dp_invalid_stop_plans_audit.csv"
    engine._atomic_csv(audit_path, stop_repair_audit)
    engine._atomic_csv(
        out_root / "dp_invalid_stop_plans_excluded.csv",
        invalid_dp_plans_remaining,
    )
    print(
        f"DP source plans={len(dp_plans_selected):,}; executable DP plans={len(dp_plans):,}; "
        f"wrong-side source stops={len(invalid_dp_plans):,}; "
        f"re-anchored={len(repaired_dp_plans):,}; still excluded={len(invalid_dp_plans_remaining):,}.",
        flush=True,
    )

    print("Loading saved two-year TFB signals; no signal generation will be rerun.", flush=True)
    saved_tfb_signals = pd.read_parquet(tfb_signals_path)
    tfb_signals = select_breakout_signals(saved_tfb_signals, start=START, end=END)
    tfb_counts = {
        label: int(
            (tfb_signals["signal_time"].ge(start) & tfb_signals["signal_time"].lt(end)).sum()
        )
        for label, start, end in yearly_windows()
    }
    if any(dp_counts[label] == 0 or tfb_counts[label] == 0 for label, _, _ in yearly_windows()):
        raise RuntimeError(
            "At least one strategy has zero saved inputs in one annual slice. "
            f"DP plans by year: {dp_counts}; TFB signals by year: {tfb_counts}."
        )

    print("Loading M1, H4 ATR, and the two news datasets used by the previous replay.", flush=True)
    m1 = pd.read_parquet(m1_path)
    m1["timestamp"] = pd.to_datetime(m1["timestamp"], utc=True, errors="raise")
    m1["spread"] = engine.standard_account_spread_points(m1["timestamp"])

    h4 = pd.read_parquet(h4_path)
    h4["timestamp"] = pd.to_datetime(h4["timestamp"], utc=True, errors="raise")
    h4 = h4.loc[h4["timestamp"].lt(END)].copy()
    # The saved TFB signals are reused. Only the completed-H4 ATR series needed for
    # trailing-stop management is recalculated from the small H4 bar frame.
    breakout_config = TrendFollowingBreakoutConfig()
    h4_table = h4_breakout_table(h4, breakout_config)
    h4_atr = h4_table[["close_time", "atr"]].copy()

    early_news_raw = pd.read_parquet(early_news_path)
    current_news_raw = pd.read_parquet(current_news_path)
    combined_news_raw = combine_news_frames(early_news_raw, current_news_raw)
    news = prepare_news_events(combined_news_raw)
    if news.empty:
        raise RuntimeError(
            "Combined two-period news dataset is empty after prepare_news_events."
        )

    engine.START = START
    engine.END = END
    engine.STRATEGY_ORDER = STRATEGIES
    execution_config = build_execution_config()

    print("Running M1 portfolio replay using the saved DP plans and saved TFB signals.", flush=True)
    equity, trades, replay_result = engine.run_shared_replay(
        dp_plans,
        tfb_signals,
        m1=m1,
        h4_atr=h4_atr,
        news_events=news,
        config=execution_config,
        strategies=set(STRATEGIES),
    )
    portfolio_metrics = engine._max_metrics(equity, trades, INITIAL_CAPITAL)
    engine._flatten_skips(portfolio_metrics)
    portfolio_metrics.update(
        {
            "initial_capital": INITIAL_CAPITAL,
            "risk_fraction_per_trade": RISK_FRACTION,
            "risk_tiers": [RISK_FRACTION],
            "risk_policy": "strict_fixed_risk_no_escalation",
            "aggregate_open_risk_cap_fraction": AGGREGATE_OPEN_RISK_CAP,
            "breakout_max_concurrent_positions": BREAKOUT_MAX_POSITIONS,
            "strategies_in_test": list(STRATEGIES),
        }
    )

    strategy_metrics = _strategy_rows(trades)
    monthly_rows = engine._monthly_rows(
        trades,
        config_id=EXPERIMENT_ID,
        run_type="combined",
        strategy="combined",
    )
    for strategy in STRATEGIES:
        monthly_rows.extend(
            engine._monthly_rows(
                trades.loc[trades["strategy"].astype(str).eq(strategy)].copy(),
                config_id=EXPERIMENT_ID,
                run_type="combined_contribution",
                strategy=strategy,
            )
        )
    yearly_metrics = _yearly_rows(trades)

    engine._atomic_csv(out_root / "equity_curve_m1.csv", equity)
    engine._atomic_csv(out_root / "trade_log.csv", trades)
    for strategy, filename in (
        (DP_STRATEGY, "trade_log_dp.csv"),
        (TFB_STRATEGY, "trade_log_tfb.csv"),
    ):
        engine._atomic_csv(
            out_root / filename,
            trades.loc[trades["strategy"].astype(str).eq(strategy)].copy(),
        )
    engine._atomic_csv(out_root / "strategy_metrics.csv", pd.DataFrame(strategy_metrics))
    engine._atomic_csv(out_root / "monthly_performance.csv", pd.DataFrame(monthly_rows))
    engine._atomic_csv(out_root / "yearly_performance.csv", pd.DataFrame(yearly_metrics))

    input_paths = {
        "saved_pa_dp_plan_source": saved_plans_path,
        "saved_tfb_signal_source": tfb_signals_path,
        "m1": m1_path,
        "h4": h4_path,
        "news_2024_2025": early_news_path,
        "news_2025_2026": current_news_path,
    }
    if args.invalid_dp_stop_policy == "m5_12bar_structure":
        input_paths["m5_stop_bars"] = m5_path
    code_paths = (
        Path(__file__),
        ROOT / "src" / "trading_system" / "strategy_v33" / "orchestrator.py",
        ROOT / "scripts" / "combined_pa_no_h1_rejection_dp_tfb_experiment.py",
        ROOT / "src" / "trading_system" / "backtesting" / "portfolio.py",
        ROOT / "src" / "trading_system" / "strategy_v33" / "trend_following_breakout.py",
        ROOT / "src" / "trading_system" / "fundamental" / "replay.py",
    )
    manifest: dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "status": "completed",
        "period": {"start_inclusive": START.isoformat(), "end_exclusive": END.isoformat()},
        "annual_slices": [
            {
                "label": label,
                "start_inclusive": start.isoformat(),
                "end_exclusive": end.isoformat(),
                "dp_plan_count": dp_counts[label],
                "dp_source_plan_count": dp_selected_counts[label],
                "dp_invalid_stop_plans_found": invalid_dp_counts[label],
                "dp_invalid_stop_plans_reanchored": int(
                    (
                        stop_repair_audit.get("repair_status", pd.Series(dtype=str)).eq("reanchored")
                        & pd.to_datetime(stop_repair_audit.get("entry_time", pd.Series(dtype="datetime64[ns, UTC]")), utc=True, errors="coerce").ge(start)
                        & pd.to_datetime(stop_repair_audit.get("entry_time", pd.Series(dtype="datetime64[ns, UTC]")), utc=True, errors="coerce").lt(end)
                    ).sum()
                ),
                "dp_invalid_stop_plans_excluded": invalid_dp_remaining_counts[label],
                "tfb_signal_count": tfb_counts[label],
                "account_resets": False,
            }
            for label, start, end in yearly_windows()
        ],
        "configuration": {
            "symbol": "XAUUSD",
            "initial_capital": INITIAL_CAPITAL,
            "risk_fraction_per_trade": RISK_FRACTION,
            "risk_tiers": [RISK_FRACTION],
            "risk_policy": "strict_fixed_risk_no_escalation",
            "aggregate_open_risk_cap": AGGREGATE_OPEN_RISK_CAP,
            "breakout_max_concurrent_positions": BREAKOUT_MAX_POSITIONS,
            "strategies_in_test": list(STRATEGIES),
            "price_action_included": False,
            "trendline_break_included": False,
            "spread_model": "standard-12-14",
            "entry_slippage_price": ENTRY_SLIPPAGE_PRICE,
            "commission_rate_override": None,
            "commission_schedule": "existing historical portfolio schedule",
            "sizing_basis": "marked equity immediately before each entry; exactly one risk tier at 1%",
            "annual_metrics_basis": "closed trades grouped by exit_time; one continuous account across the boundary",
            "invalid_dp_stop_policy": args.invalid_dp_stop_policy,
            "m5_stop_lookback_bars": 12 if args.invalid_dp_stop_policy == "m5_12bar_structure" else None,
            "m5_stop_buffer_price": 0.02 if args.invalid_dp_stop_policy == "m5_12bar_structure" else None,
        },
        "data_coverage": data_coverage,
        "input_counts": {
            "saved_plan_source_rows": int(len(saved_plans)),
            "david_paul_plans_selected_before_stop_validation": int(len(dp_plans_selected)),
            "david_paul_plans_used": int(len(dp_plans)),
            "david_paul_invalid_stop_plans_found": int(len(invalid_dp_plans)),
            "david_paul_invalid_stop_plans_reanchored": int(
                stop_repair_audit.get("repair_status", pd.Series(dtype=str)).eq("reanchored").sum()
            ),
            "david_paul_invalid_stop_plans_excluded": int(len(invalid_dp_plans_remaining)),
            "invalid_dp_stop_policy": args.invalid_dp_stop_policy,
            "m5_stop_source_path": str(m5_path) if args.invalid_dp_stop_policy == "m5_12bar_structure" else None,
            "non_dp_plan_rows_excluded": int(len(saved_plans) - len(dp_plans_selected)),
            "david_paul_selected_plan_counts_by_year": dp_selected_counts,
            "david_paul_plan_counts_by_year": dp_counts,
            "david_paul_invalid_stop_counts_by_year": invalid_dp_counts,
            "saved_tfb_source_rows": int(len(saved_tfb_signals)),
            "tfb_signals_used": int(len(tfb_signals)),
            "tfb_signal_counts_by_year": tfb_counts,
            "news_early_source_rows": int(len(early_news_raw)),
            "news_current_source_rows": int(len(current_news_raw)),
            "combined_news_rows_after_overlap_dedup": int(len(combined_news_raw)),
            "prepared_news_rows": int(len(news)),
            "m1_bars_in_source": int(len(m1)),
            "h4_bars_in_source": int(len(h4)),
        },
        "input_hashes": {
            name: {"path": str(path.resolve()), "sha256": sha256_file(path)}
            for name, path in input_paths.items()
        },
        "code_hashes": {
            str(path.relative_to(ROOT)): sha256_file(path)
            for path in code_paths
            if path.is_file()
        },
        "saved_signal_reuse": True,
        "causal_m5_reconstruction_rerun": False,
        "portfolio_metrics": portfolio_metrics,
        "strategy_metrics": strategy_metrics,
        "replay_result": replay_result,
        "outputs": [
            "equity_curve_m1.csv",
            "trade_log.csv",
            "trade_log_dp.csv",
            "trade_log_tfb.csv",
            "strategy_metrics.csv",
            "monthly_performance.csv",
            "yearly_performance.csv",
            "dp_invalid_stop_plans_audit.csv",
            "dp_invalid_stop_plans_excluded.csv",
            "report.md",
            "run_manifest.json",
        ],
    }
    engine._atomic_json(out_root / "run_manifest.json", manifest)

    report = [
        "# Two-year DP + TFB portfolio experiment",
        "",
        f"- Period: {START.isoformat()} to {END.isoformat()} (end exclusive).",
        f"- Initial capital: USD {INITIAL_CAPITAL:,.2f}.",
        f"- Risk per trade: {RISK_FRACTION:.2%} fixed; no adaptive escalation.",
        "- Aggregate open-risk cap: none, matching the prior saved DP + TFB replay.",
        "- TFB concurrent-position cap: none, matching the prior saved DP + TFB replay.",
        "- Strategies: David Paul Reverse Divergence + Trend Following Breakout only.",
        "- PA and Trendline Break trades are excluded from the measured portfolio.",
        "- Reuses the previously saved two-year DP plans and TFB signal file; does not rerun 141,724 M5 causal cycles.",
        "- The account runs continuously across both annual slices; capital is not reset at the year boundary.",
        "- Annual summaries assign closed trades by exit time. Full methodology and input hashes are in run_manifest.json.",
        "",
        "## Combined portfolio",
        "",
        "| Metric | Result |",
        "|---|---:|",
        f"| Closed trades | {portfolio_metrics.get('closed_trades', 0):,} |",
        f"| Net closed-trade P/L | USD {portfolio_metrics.get('net_pnl', 0.0):,.2f} |",
        f"| Win rate | {portfolio_metrics.get('win_rate') if portfolio_metrics.get('win_rate') is not None else 'n/a'} |",
        f"| Profit factor | {portfolio_metrics.get('profit_factor') if portfolio_metrics.get('profit_factor') is not None else 'n/a'} |",
        f"| Expectancy (R) | {portfolio_metrics.get('expectancy_r') if portfolio_metrics.get('expectancy_r') is not None else 'n/a'} |",
        f"| Maximum drawdown | USD {portfolio_metrics.get('max_drawdown_dollars', 0.0):,.2f} ({portfolio_metrics.get('max_drawdown_percent', 0.0):.2%}) |",
        f"| Final marked equity | USD {portfolio_metrics.get('final_marked_equity', 0.0):,.2f} |",
        f"| Skipped by aggregate risk cap | {portfolio_metrics.get('skips_risk_cap', 0):,} |",
        "",
        "## Strategy contribution",
        "",
        "| Strategy | Closed trades | Net P/L | Win rate | Profit factor | Expectancy (R) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in strategy_metrics:
        pf = row["profit_factor"]
        report.append(
            f"| {row['strategy']} | {row['closed_trades']:,} | USD {row['net_pnl']:,.2f} | "
            f"{row['win_rate'] if row['win_rate'] is not None else 'n/a'} | "
            f"{pf if pf is not None else 'n/a'} | "
            f"{row['expectancy_r'] if row['expectancy_r'] is not None else 'n/a'} |"
        )
    report.extend(
        [
            "",
            "## Annual slices",
            "",
            "See yearly_performance.csv. These are exit-time attribution slices of one continuous account, not two independent account resets.",
            "",
            "## Notes",
            "",
            "- The saved plan source contains PA and DP plans; this run filters and passes DP plans only.",
        f"- DP plans selected from source: {len(dp_plans_selected):,}; excluded before replay because the divergence-pivot stop was on the wrong side or prices were invalid: {len(invalid_dp_plans):,}.",
        "- Every excluded DP plan is recorded in dp_invalid_stop_plans_excluded.csv; no stop is moved or widened to force a trade.",
            "- TFB signals are loaded from the exact saved signal file listed in the manifest. Only H4 ATR values needed for trailing-stop management are recalculated from H4 bars.",
            "- Both news datasets from the previous continuous replay are merged and overlapping events are deduplicated before normalization.",
            "- Spread, slippage, historical commissions, scheduled-news locks/exits, session restrictions, weekend exits, and minimum lot constraints are retained.",
            "- There is no aggregate open-risk cap: 1% is the per-entry sizing target, not a total portfolio exposure limit.",
            "- This is a backtest; broker margin/stop-out and financing are not modeled by the reused research engine.",
            "",
            f"Output directory: {out_root.resolve()}",
            "",
        ]
    )
    (out_root / "report.md").write_text("\n".join(report), encoding="utf-8")

    print("\n=== TWO-YEAR DP + TFB RESULTS ===")
    print(f"PERIOD={START.isoformat()} -> {END.isoformat()} (end-exclusive)")
    print(f"INITIAL_CAPITAL=USD {INITIAL_CAPITAL:,.2f}")
    print("RISK_PER_TRADE=1.00%; AGGREGATE_OPEN_RISK_CAP=None; TFB_CONCURRENT_POSITION_CAP=None")
    print(f"INVALID_DP_STOP_POLICY={args.invalid_dp_stop_policy}")
    print(
        f"DP_PLANS_SELECTED={len(dp_plans_selected):,}; DP_PLANS_EXECUTABLE={len(dp_plans):,}; "
        f"DP_INVALID_STOP_FOUND={len(invalid_dp_plans):,}; DP_STOP_REANCHORED={len(repaired_dp_plans):,}; "
        f"DP_INVALID_STOP_STILL_EXCLUDED={len(invalid_dp_plans_remaining):,}; "
        f"SAVED_TFB_SIGNALS={len(tfb_signals):,}; NEWS_ROWS={len(news):,}"
    )
    print(
        f"CLOSED_TRADES={portfolio_metrics.get('closed_trades', 0):,}; "
        f"NET_PNL=USD {portfolio_metrics.get('net_pnl', 0.0):,.2f}; "
        f"PF={portfolio_metrics.get('profit_factor')}; "
        f"MAX_DD={portfolio_metrics.get('max_drawdown_percent', 0.0):.2%}"
    )
    for row in strategy_metrics:
        print(
            f"{row['strategy']}: closed={row['closed_trades']:,}, "
            f"net=USD {row['net_pnl']:,.2f}, PF={row['profit_factor']}, "
            f"WR={row['win_rate']}"
        )
    print(f"OUTPUT_DIR={out_root.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
