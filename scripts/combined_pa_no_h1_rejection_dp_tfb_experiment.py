from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trading_system.backtesting.portfolio import (
    PortfolioBacktestConfig,
    _close_fraction,
    _commission,
    _commission_rate_for_timestamp,
    _norm_ts,
    _Position,
    _prepare_bars,
    _prepare_plans,
    _process_position_bar,
    _targets_for_plan,
    _trade_record,
    standard_account_spread_points,
)
from trading_system.fundamental.replay import (
    high_impact_exit_cutoffs,
    prepare_daily_context,
    prepare_news_events,
    setup_reading_allowed,
    weekend_close_due,
)
from trading_system.strategy_v33.trend_following_breakout import (
    STRATEGY_NAME as BREAKOUT_NAME,
)
from trading_system.strategy_v33.trend_following_breakout import (
    TrendFollowingBreakoutConfig,
    attach_fundamental_context,
    d1_regime_table,
    generate_signals,
    h4_breakout_table,
    map_signal_to_m1,
    trail_stop,
)

START = pd.Timestamp("2025-09-10T00:00:00Z")
END = pd.Timestamp("2026-09-10T00:00:00Z")
RISK_CAP = 0.04
RISK_LADDER_1_TO_5_PERCENT = tuple(value / 200 for value in range(2, 11))
EXPERIMENT_SCENARIOS = (
    {
        "config_id": "strict_25000_risk_040pct",
        "initial_capital": 25_000.0,
        "risk_fraction": 0.004,
        "risk_tiers": (0.004,),
        "max_total_open_risk": RISK_CAP,
        "policy": "strict_fixed_risk",
    },
    {
        "config_id": "adaptive_1000_risk_1_to_5pct",
        "initial_capital": 1_000.0,
        "risk_fraction": 0.01,
        "risk_tiers": RISK_LADDER_1_TO_5_PERCENT,
        "max_total_open_risk": None,
        "policy": "minimum_lot_adaptive_risk_ladder",
    },
)
STRATEGY_ORDER = ("david_paul_reverse_divergence", "price_action", "TrendFollowingBreakoutStrategy")
PA_PATTERNS = ("ENGULF", "REJECTION", "PINBAR", "OUTSIDE", "INSIDE_BREAK", "BREAK_RETEST")
MAX_COMMISSION_RATE = 0.000007
STRATEGY_SLUGS = {
    "price_action": "price_action",
    "david_paul_reverse_divergence": "david_paul_reverse_divergence",
    "TrendFollowingBreakoutStrategy": "trend_following_breakout",
}


def _resolve_canonical_regression(provided: Path | None) -> tuple[Path, dict[str, Any]]:
    candidates = [provided.resolve()] if provided else []
    if not candidates:
        output_root = ROOT / "outputs"
        candidates = sorted(
            output_root.glob(
                "combined_pa_no_h1_rejection_dp_tfb_*/00_canonical_10k_1pct_regression"
            ),
            reverse=True,
        )
    for folder in candidates:
        reconciliation_path = folder / "baseline_reconciliation.json"
        manifest_path = folder / "run_manifest.json"
        if not reconciliation_path.is_file() or not manifest_path.is_file():
            continue
        reconciliation = json.loads(reconciliation_path.read_text(encoding="utf-8"))
        baseline_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        cfg = baseline_manifest.get("configuration", {})
        if (
            reconciliation.get("status") == "PASS"
            and float(cfg.get("initial_capital", 0)) == 10_000.0
            and float(cfg.get("risk_fraction", 0)) == 0.01
            and float(cfg.get("max_total_open_risk", 0)) == RISK_CAP
            and cfg.get("commission_rate_override") == 0.0
            and float(cfg.get("entry_slippage_price", 0)) == 0.02
        ):
            return folder.resolve(), {
                "path": str(folder.resolve()),
                "reconciliation_status": reconciliation["status"],
                "reconciliation_sha256": sha256_file(reconciliation_path),
                "baseline_manifest_sha256": sha256_file(manifest_path),
                "configuration": cfg,
            }
    raise RuntimeError(
        "A passing, exact canonical 10k/1% engine regression is required. "
        "Run scripts/pa_rejection_ablation_reconciled.py --baseline-only first and "
        "supply its 00_canonical_10k_1pct_regression directory with --canonical-regression."
    )
HASHED_CODE_FILES = (
    Path(__file__),
    ROOT / Path("src") / "trading_system" / "backtesting" / "portfolio.py",
    ROOT / Path("src") / "trading_system" / "strategy_v33" / "trend_following_breakout.py",
    ROOT / Path("src") / "trading_system" / "fundamental" / "replay.py",
    ROOT / Path("src") / "trading_system" / "fundamental" / "macro_state.py",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_value(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], cwd=ROOT, text=True, capture_output=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _atomic_json(path: Path, value: Any) -> None:
    def safe(item: Any) -> Any:
        if isinstance(item, dict):
            return {str(key): safe(nested) for key, nested in item.items()}
        if isinstance(item, (list, tuple)):
            return [safe(nested) for nested in item]
        if isinstance(item, (np.floating, float)):
            return float(item) if math.isfinite(float(item)) else None
        if isinstance(item, np.integer):
            return int(item)
        return item

    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(safe(value), indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _family_map_from_h1(plan_ids: set[str], h1_path: Path) -> dict[str, dict[str, str]]:
    h1 = pd.read_parquet(h1_path, columns=["timestamp"])
    timestamps = pd.to_datetime(h1["timestamp"], utc=True, errors="raise")
    found: dict[str, dict[str, str]] = {}
    for value in timestamps:
        stamp = pd.Timestamp(value).isoformat()
        for direction in ("bullish", "bearish"):
            for pattern in PA_PATTERNS:
                raw = f"price_action|{direction}|{stamp}|H1:{stamp}:{pattern}"
                setup_id = "PRIC_" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
                if setup_id in plan_ids:
                    found[setup_id] = {
                        "origin_pattern": pattern,
                        "origin_time": stamp,
                        "origin_direction": direction,
                    }
    missing = plan_ids - set(found)
    if missing:
        raise RuntimeError(
            f"H1 origin classification is incomplete ({len(found):,}/{len(plan_ids):,}); "
            f"unmatched IDs: {', '.join(sorted(missing)[:10])}"
        )
    return found


def _lifecycle_origin_refs(
    plan_ids: set[str], lifecycle_path: Path
) -> dict[str, set[str]]:
    refs: dict[str, set[str]] = {}
    for chunk in pd.read_csv(
        lifecycle_path,
        usecols=["setup_id", "strategy", "origin_reference"],
        chunksize=200_000,
    ):
        selected = chunk.loc[
            chunk["strategy"].astype(str).str.strip().str.lower().eq("price_action")
            & chunk["setup_id"].astype(str).isin(plan_ids)
            & chunk["origin_reference"].notna(),
            ["setup_id", "origin_reference"],
        ].drop_duplicates()
        for setup_id, ref in selected.itertuples(index=False, name=None):
            refs.setdefault(str(setup_id), set()).add(str(ref))
    return refs


def classify_and_filter_pa_plans(
    plans: pd.DataFrame,
    *,
    h1_path: Path,
    lifecycle_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pa = plans.loc[plans["strategy"].eq("price_action")]
    ids = set(pa["setup_id"].astype(str))
    family_map = _family_map_from_h1(ids, h1_path)
    lifecycle_refs = _lifecycle_origin_refs(ids, lifecycle_path)
    audit_rows: list[dict[str, Any]] = []
    for setup_id in sorted(ids):
        refs = lifecycle_refs.get(setup_id, set())
        mapped_patterns = {ref.rsplit(":", 1)[-1] for ref in refs if ref.startswith("H1:")}
        expected = family_map[setup_id]["origin_pattern"]
        if mapped_patterns != {expected}:
            raise RuntimeError(
                f"Lifecycle/H1 origin disagreement for {setup_id}: "
                f"hash={expected!r}, lifecycle={sorted(mapped_patterns)!r}"
            )
        audit_rows.append(
            {
                "setup_id": setup_id,
                **family_map[setup_id],
                "lifecycle_origin_refs": ";".join(sorted(refs)),
                "classification_source": "H1 setup-id hash confirmed by lifecycle origin_reference",
            }
        )

    origins = pd.DataFrame(audit_rows)
    enriched = plans.merge(origins, on="setup_id", how="left", validate="one_to_one")
    remove_mask = enriched["strategy"].eq("price_action") & enriched["origin_pattern"].eq("REJECTION")
    kept = enriched.loc[~remove_mask].copy()
    removed = enriched.loc[remove_mask].copy()
    if len(removed) != 394 or int((kept["strategy"] == "price_action").sum()) != 854:
        raise RuntimeError(
            "PA H1-origin rejection filter did not match the audited annual taxonomy "
            f"(removed={len(removed)}, kept_PA={(kept['strategy'] == 'price_action').sum()})"
        )
    if not kept.loc[kept["strategy"].eq("david_paul_reverse_divergence"), "setup_id"].equals(
        plans.loc[plans["strategy"].eq("david_paul_reverse_divergence"), "setup_id"]
    ):
        raise RuntimeError("The PA filter unexpectedly changed David Paul plans")
    selected = kept.loc[
        kept["strategy"].isin(("price_action", "david_paul_reverse_divergence"))
    ].copy()
    selected.drop(
        columns=["origin_pattern", "origin_time", "origin_direction", "lifecycle_origin_refs",
                 "classification_source"],
        errors="ignore",
        inplace=True,
    )
    return selected.reset_index(drop=True), origins


@dataclass(frozen=True)
class SharedExecutionConfig:
    initial_capital: float
    risk_fraction: float
    max_total_open_risk: float | None = RISK_CAP
    risk_tiers: tuple[float, ...] = ()
    entry_slippage_price: float = 0.02
    point: float = 0.01
    contract_size: float = 100.0
    volume_step: float = 0.01
    volume_min: float = 0.01
    pre_news_minutes: int = 15
    post_news_minutes: int = 15
    news_exit_pre_minutes: int = 3
    force_close_on_high_impact_news: bool = True
    force_close_on_weekend: bool = True
    rollover_start_minute_sk: int = 22 * 60 + 45
    rollover_restore_minute_sk: int = 15
    session_end_minute_sk: int = 22 * 60 + 45
    timezone: str = "Europe/Skopje"
    breakout_atr_stop: float = 2.0
    breakout_trail_atr: float = 3.0
    breakout_max_positions: int | None = 1
    remove_stops_during_rollover: bool = True
    swap_enabled: bool = False
    swap_long_points: float = 0.0
    swap_short_points: float = 0.0
    swap_rollover_timezone: str = "America/New_York"
    swap_rollover_hour: int = 17
    swap_rollover_minute: int = 0
    swap_triple_weekday: int = 2  # Python weekday: Monday=0, Wednesday=2
    commission_per_lot_round_trip: float | None = None
    commission_rate_override: float | None = None

    def __post_init__(self) -> None:
        if self.initial_capital <= 0:
            raise ValueError("initial_capital must be positive")
        if not 0 < self.risk_fraction <= 0.05:
            raise ValueError("risk_fraction must be > 0 and <= 5%")
        if self.max_total_open_risk is not None and not 0 < self.max_total_open_risk <= 1:
            raise ValueError("max_total_open_risk must be None or in (0, 1]")
        if self.risk_tiers:
            if self.risk_tiers[0] != self.risk_fraction:
                raise ValueError("risk_tiers must start at risk_fraction")
            if any(not 0 < tier <= 0.05 for tier in self.risk_tiers):
                raise ValueError("risk_tiers must be in (0, 5%]")
            if any(left >= right for left, right in zip(self.risk_tiers, self.risk_tiers[1:])):
                raise ValueError("risk_tiers must be strictly increasing")
        if self.volume_step <= 0 or self.volume_min <= 0:
            raise ValueError("volume_step and volume_min must be positive")
        if self.entry_slippage_price < 0:
            raise ValueError("entry_slippage_price must be non-negative")
        if self.breakout_max_positions is not None and self.breakout_max_positions < 1:
            raise ValueError("breakout_max_positions must be None or a positive integer")
        if not 0 <= self.swap_triple_weekday <= 6:
            raise ValueError("swap_triple_weekday must be in Python weekday range 0..6")
        if not 0 <= self.swap_rollover_hour <= 23 or not 0 <= self.swap_rollover_minute <= 59:
            raise ValueError("swap rollover time must be a valid hour/minute")
        if self.swap_enabled and not self.swap_rollover_timezone:
            raise ValueError("swap_rollover_timezone is required when swap is enabled")
        if self.commission_per_lot_round_trip is not None and (
            not math.isfinite(self.commission_per_lot_round_trip)
            or self.commission_per_lot_round_trip <= 0
        ):
            raise ValueError("commission_per_lot_round_trip must be positive and finite")
        if self.commission_rate_override is not None and (
            not math.isfinite(self.commission_rate_override)
            or self.commission_rate_override < 0
        ):
            raise ValueError("commission_rate_override must be finite and non-negative")
        if (
            self.commission_per_lot_round_trip is not None
            and self.commission_rate_override is not None
        ):
            raise ValueError(
                "commission_per_lot_round_trip and commission_rate_override are mutually exclusive"
            )

    def engine_config(self) -> PortfolioBacktestConfig:
        return PortfolioBacktestConfig(
            initial_capital=self.initial_capital,
            risk_fraction=self.risk_fraction,
            # This config is consumed by existing position-management helpers;
            # the research event loop enforces its own optional portfolio cap.
            max_total_open_risk=(
                self.max_total_open_risk
                if self.max_total_open_risk is not None
                else 1.0
            ),
            point=self.point,
            contract_size=self.contract_size,
            volume_step=self.volume_step,
            volume_min=self.volume_min,
            pre_news_minutes=self.pre_news_minutes,
            post_news_minutes=self.post_news_minutes,
            news_exit_pre_minutes=self.news_exit_pre_minutes,
            rollover_start_minute_sk=self.rollover_start_minute_sk,
            rollover_restore_minute_sk=self.rollover_restore_minute_sk,
            session_end_minute_sk=self.session_end_minute_sk,
            timezone=self.timezone,
            commission_rate_override=(
                self.commission_rate_override
                if self.commission_rate_override is not None
                else (
                    0.0
                    if self.commission_per_lot_round_trip is not None
                    else None
                )
            ),
            entry_slippage_price=self.entry_slippage_price,
        )


@dataclass
class BreakoutPosition:
    setup_id: str
    direction: str
    entry_idx: int
    entry_time: pd.Timestamp
    entry_price: float
    initial_stop: float
    current_stop: float
    extreme: float
    volume_lots: float
    intended_risk: float
    actual_risk: float
    reserved_risk: float
    entry_spread_points: float
    signal_atr: float
    entry_commission: float
    fundamental_context: dict[str, Any]
    stop_updates: int = 0
    gross_pnl: float = 0.0
    costs: float = 0.0


def fixed_risk_volume(
    *,
    equity: float,
    risk_fraction: float,
    entry: float,
    stop: float,
    contract_size: float = 100.0,
    volume_step: float = 0.01,
    volume_min: float = 0.01,
    commission_rate: float = MAX_COMMISSION_RATE,
    commission_per_lot_round_trip: float | None = None,
) -> dict[str, float]:
    """Size from marked equity, including the selected round-trip commission model."""
    budget = float(equity) * float(risk_fraction)
    distance = abs(float(entry) - float(stop))
    commission_cost = (
        float(commission_per_lot_round_trip)
        if commission_per_lot_round_trip is not None
        else (
            _commission(float(entry) * contract_size, commission_rate)
            + _commission(float(stop) * contract_size, commission_rate)
        )
    )
    per_lot = distance * contract_size + commission_cost
    minimum_risk = volume_min * per_lot
    result = {
        "intended_risk": budget,
        "minimum_lot_risk": minimum_risk,
        "actual_risk": 0.0,
        "volume_lots": 0.0,
    }
    if (
        equity <= 0
        or budget <= 0
        or distance <= 0
        or per_lot <= 0
        or not math.isfinite(per_lot)
    ):
        return result
    lots = math.floor(budget / (per_lot * volume_step) + 1e-12) * volume_step
    lots = round(lots, 8)
    if lots < volume_min - 1e-12:
        return result
    while lots >= volume_min - 1e-12 and lots * per_lot > budget + 1e-9:
        lots = round(lots - volume_step, 8)
    if lots >= volume_min - 1e-12:
        result["volume_lots"] = lots
        result["actual_risk"] = lots * per_lot
    return result


def size_for_risk_policy(
    *,
    equity: float,
    risk_tiers: tuple[float, ...],
    entry: float,
    stop: float,
    contract_size: float = 100.0,
    volume_step: float = 0.01,
    volume_min: float = 0.01,
    commission_rate: float = MAX_COMMISSION_RATE,
    commission_per_lot_round_trip: float | None = None,
) -> dict[str, Any]:
    """Return the lowest configured tier whose cost-aware size meets minimum volume."""
    if not risk_tiers:
        raise ValueError("risk_tiers must contain at least one tier")
    last: dict[str, Any] | None = None
    for tier_index, tier in enumerate(risk_tiers):
        sized = fixed_risk_volume(
            equity=equity,
            risk_fraction=tier,
            entry=entry,
            stop=stop,
            contract_size=contract_size,
            volume_step=volume_step,
            volume_min=volume_min,
            commission_rate=commission_rate,
            commission_per_lot_round_trip=commission_per_lot_round_trip,
        )
        last = {
            **sized,
            "selected_risk_fraction": tier,
            "risk_tier_index": tier_index,
            "risk_tiers_attempted": list(risk_tiers[: tier_index + 1]),
        }
        if sized["volume_lots"] >= volume_min - 1e-12:
            return last
    assert last is not None
    last["risk_tiers_attempted"] = list(risk_tiers)
    return last


def _risk_reservation(pos: _Position | BreakoutPosition) -> float:
    if isinstance(pos, BreakoutPosition):
        return pos.reserved_risk
    return pos.risk_amount * pos.remaining_fraction


def _context_from_signal(row: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "fundamental_timestamp",
        "fundamental_available",
        "fundamental_event_count_lookback",
        "fundamental_topics",
        "fundamental_recent_news",
        "fundamental_score",
        "fundamental_score_available",
        "fundamental_alignment",
        "fundamental_gold_bias",
        "fundamental_usd_bias",
        "fundamental_geopolitical_risk",
        "fundamental_inflation_pressure",
        "fundamental_macro_confidence",
        "fundamental_macro_conflict",
        "fundamental_gold_score",
        "fundamental_active_high_impact_events",
        "fundamental_news_window_active",
        "fundamental_news_window_reason",
    )
    return {key: row.get(key) for key in keys}


def _price_at_open(
    pos: _Position | BreakoutPosition, bar: Any, cfg: SharedExecutionConfig
) -> float:
    if pos.direction == "long":
        return float(bar.open)
    return float(bar.open) + max(0.0, float(bar.spread)) * cfg.point


def _close_breakout(
    pos: BreakoutPosition,
    *,
    timestamp: pd.Timestamp,
    price: float,
    reason: str,
    balance: float,
    cfg: SharedExecutionConfig,
    engine_cfg: PortfolioBacktestConfig,
) -> tuple[float, dict[str, Any]]:
    sign = 1.0 if pos.direction == "long" else -1.0
    gross = (float(price) - pos.entry_price) * sign * cfg.contract_size * pos.volume_lots
    commission = (
        float(cfg.commission_per_lot_round_trip) * 0.5 * pos.volume_lots
        if cfg.commission_per_lot_round_trip is not None
        else _commission(
            float(price) * cfg.contract_size * pos.volume_lots,
            _commission_rate_for_timestamp(timestamp, engine_cfg),
        )
    )
    pos.gross_pnl += gross
    pos.costs += commission
    balance += gross - commission
    return balance, {
        "setup_id": pos.setup_id,
        "strategy": BREAKOUT_NAME,
        "direction": pos.direction,
        "status": "closed",
        "entry_time": pos.entry_time,
        "exit_time": timestamp,
        "entry_price": pos.entry_price,
        "exit_price": float(price),
        "initial_stop": pos.initial_stop,
        "final_stop": pos.current_stop,
        "stop_updates": pos.stop_updates,
        "signal_atr": pos.signal_atr,
        "entry_spread_points": pos.entry_spread_points,
        "volume_lots": pos.volume_lots,
        "intended_risk": pos.intended_risk,
        "actual_risk": pos.actual_risk,
        "execution_risk_amount": abs(pos.entry_price - pos.initial_stop)
        * cfg.contract_size * pos.volume_lots,
        "reserved_risk": pos.reserved_risk,
        "gross_pnl": pos.gross_pnl,
        "costs": pos.costs,
        "pnl": pos.gross_pnl - pos.costs,
        "commission_entry_usd": float(pos.entry_commission),
        "commission_exit_usd": float(commission),
        "commission_total_usd": float(pos.entry_commission + commission),
        "r_multiple": (pos.gross_pnl - pos.costs) / pos.actual_risk if pos.actual_risk else None,
        "resolution": reason,
        **pos.fundamental_context,
    }


def _record_plan_trade(
    pos: _Position,
    *,
    exit_time: Any,
    exit_price: float | None,
    resolution: str,
    status: str,
    actual_risk: float,
) -> dict[str, Any]:
    row = _trade_record(pos, exit_time, exit_price, resolution, status)
    if bool(getattr(pos, "_flat_commission_mode", False)):
        entry_commission = float(getattr(pos, "_flat_commission_entry_usd", 0.0))
        exit_commission = float(getattr(pos, "_flat_commission_exit_usd", 0.0))
        row.update(
            commission_entry_usd=entry_commission,
            commission_exit_usd=exit_commission,
            commission_total_usd=entry_commission + exit_commission,
        )
    row.update(
        {
            "intended_risk": float(pos.risk_before_execution * pos.risk_fraction),
            "actual_risk": float(actual_risk),
            "reserved_risk": float(pos.risk_amount),
            "r_multiple": (
                (float(pos.realized_gross_pnl) - float(pos.realized_costs)) / actual_risk
                if status == "closed" and actual_risk > 0
                else None
            ),
        }
    )
    return row


def _current_open_risk(active: dict[str, _Position | BreakoutPosition]) -> float:
    return float(sum(_risk_reservation(pos) for pos in active.values()))


def _active_equity(
    balance: float,
    active: dict[str, _Position | BreakoutPosition],
    bid: float,
    ask: float,
    cfg: SharedExecutionConfig,
) -> float:
    equity = float(balance)
    for pos in active.values():
        mark = bid if pos.direction == "long" else ask
        if isinstance(pos, BreakoutPosition):
            equity += (
                (mark - pos.entry_price)
                * (1 if pos.direction == "long" else -1)
                * cfg.contract_size
                * pos.volume_lots
            )
        else:
            equity += (
                (mark - pos.entry_price)
                * (1 if pos.direction == "long" else -1)
                * pos.contract_size
                * pos.volume_lots
                * pos.remaining_fraction
            )
    return equity


def _max_metrics(eq: pd.DataFrame, trades: pd.DataFrame, initial_capital: float) -> dict[str, Any]:
    if eq.empty:
        raise ValueError("Replay produced an empty equity curve")
    if not eq["timestamp"].is_monotonic_increasing:
        raise ValueError("Equity timestamps are not time ordered")
    equity = pd.to_numeric(eq["equity"], errors="raise")
    series = pd.concat([pd.Series([float(initial_capital)]), equity.reset_index(drop=True)], ignore_index=True)
    peaks = series.cummax()
    dd_cash = series - peaks
    dd_pct = series / peaks.replace(0, np.nan) - 1
    cash_idx = int(dd_cash.idxmin())
    pct_idx = int(dd_pct.idxmin())
    cash_peak_idx = int(series.iloc[: cash_idx + 1].idxmax())
    pct_peak_idx = int(series.iloc[: pct_idx + 1].idxmax())

    def sample_timestamp(index: int) -> str:
        return (
            "initial_capital_at_first_m1_timestamp"
            if index == 0
            else str(eq.iloc[index - 1]["timestamp"])
        )

    closed = trades.loc[trades["status"].eq("closed")] if not trades.empty else trades
    pnl = pd.to_numeric(closed.get("pnl", pd.Series(dtype=float)), errors="coerce").fillna(0.0)
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    gross_profit, gross_loss = float(wins.sum()), float(-losses.sum())
    actual = pd.to_numeric(closed.get("actual_risk", pd.Series(dtype=float)), errors="coerce")
    rvals = pnl.loc[actual.gt(0)] / actual.loc[actual.gt(0)] if len(actual) else pd.Series(dtype=float)
    status_counts = trades["status"].astype(str).value_counts().to_dict() if not trades.empty else {}
    skipped = {
        key: int(value)
        for key, value in status_counts.items()
        if str(key).startswith("skipped_")
    }
    final_equity = float(equity.iloc[-1])
    final_realized_equity = float(pd.to_numeric(eq["balance"], errors="raise").iloc[-1])
    opened = trades["status"].isin(["closed", "open_at_end"]) if not trades.empty else pd.Series(dtype=bool)
    return {
        "closed_trades": len(closed),
        "total_trades_opened": int(opened.sum()),
        "wins": int((pnl > 0).sum()),
        "losses": int((pnl < 0).sum()),
        "win_rate": float((pnl > 0).mean()) if len(pnl) else None,
        "net_pnl": float(pnl.sum()),
        "closed_trade_net_pnl": float(pnl.sum()),
        "return_on_initial_capital": float((final_equity - initial_capital) / initial_capital),
        "realized_return_on_initial_capital": float(
            (final_realized_equity - initial_capital) / initial_capital
        ),
        "profit_factor": (
            gross_profit / gross_loss
            if gross_loss
            else (float("inf") if gross_profit > 0 else None)
        ),
        "expectancy_r": float(rvals.mean()) if len(rvals) else None,
        "max_drawdown_dollars": float(dd_cash.iloc[cash_idx]),
        "max_drawdown_percent": float(dd_pct.iloc[pct_idx]),
        "max_drawdown_timestamp": (
            str(eq.iloc[cash_idx - 1]["timestamp"]) if cash_idx > 0 else str(eq.iloc[0]["timestamp"])
        ),
        "max_drawdown_peak_equity": float(series.iloc[cash_peak_idx]),
        "max_drawdown_peak_timestamp": sample_timestamp(cash_peak_idx),
        "max_drawdown_trough_equity": float(series.iloc[cash_idx]),
        "max_drawdown_trough_timestamp": sample_timestamp(cash_idx),
        "max_drawdown_percent_peak_equity": float(series.iloc[pct_peak_idx]),
        "max_drawdown_percent_peak_timestamp": sample_timestamp(pct_peak_idx),
        "max_drawdown_percent_trough_equity": float(series.iloc[pct_idx]),
        "max_drawdown_percent_trough_timestamp": sample_timestamp(pct_idx),
        "final_marked_equity": final_equity,
        "final_realized_equity": final_realized_equity,
        "return_on_initial_equity": float((final_equity - initial_capital) / initial_capital),
        "open_positions_at_end": int(status_counts.get("open_at_end", 0)),
        "skips_by_reason": skipped,
        "skips_minimum_lot": int(
            sum(v for k, v in skipped.items() if "minimum_lot" in k)
        ),
        "skips_risk_cap": int(
            sum(v for k, v in skipped.items() if "max_total_open_risk" in k)
        ),
        "skips_news": int(sum(v for k, v in skipped.items() if "news" in k)),
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "trades_opened": int(
            status_counts.get("closed", 0) + status_counts.get("open_at_end", 0)
        ),
        "skipped_setups": int(sum(skipped.values())),
    }


def _monthly_rows(
    trades: pd.DataFrame, *, config_id: str, run_type: str, strategy: str
) -> list[dict[str, Any]]:
    closed = (
        trades.loc[trades["status"].eq("closed")].copy()
        if not trades.empty and "exit_time" in trades and "pnl" in trades
        else pd.DataFrame(columns=["exit_time", "pnl"])
    )
    if not closed.empty:
        closed["month"] = pd.to_datetime(closed["exit_time"], utc=True).dt.strftime("%Y-%m")
        closed["pnl"] = pd.to_numeric(closed["pnl"], errors="coerce").fillna(0.0)
    rows = []
    grouped = {month: group for month, group in closed.groupby("month", sort=True)} if len(closed) else {}
    for period in pd.period_range(START, END - pd.Timedelta(seconds=1), freq="M"):
        month = str(period)
        group = grouped.get(month, pd.DataFrame(columns=["pnl"]))
        pnl = pd.to_numeric(group["pnl"], errors="coerce").fillna(0.0)
        wins = int((pnl > 0).sum())
        rows.append(
            {
                "config_id": config_id,
                "run_type": run_type,
                "strategy": strategy,
                "month": month,
                "closed_trades": len(group),
                "wins": wins,
                "losses": int((pnl < 0).sum()),
                "win_rate": float(wins / len(group)) if len(group) else None,
                "net_pnl": float(pnl.sum()),
            }
        )
    return rows


def _build_swap_rollover_schedule(
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    timezone_name: str = "America/New_York",
    rollover_hour: int = 17,
    rollover_minute: int = 0,
    triple_weekday: int = 2,
) -> list[tuple[pd.Timestamp, int]]:
    """Build DST-aware IC Markets-style 17:00 New York swap rollovers."""
    start_utc = _norm_ts(start)
    end_utc = _norm_ts(end)
    if start_utc >= end_utc:
        return []
    tz = ZoneInfo(timezone_name)
    first_day = start_utc.tz_convert(tz).date() - timedelta(days=1)
    last_day = end_utc.tz_convert(tz).date() + timedelta(days=1)
    events: list[tuple[pd.Timestamp, int]] = []
    day = first_day
    while day <= last_day:
        if day.weekday() < 5:
            local_naive = pd.Timestamp(
                year=day.year,
                month=day.month,
                day=day.day,
                hour=rollover_hour,
                minute=rollover_minute,
            )
            event_utc = local_naive.tz_localize(tz).tz_convert("UTC")
            if start_utc < event_utc <= end_utc:
                multiplier = 3 if day.weekday() == triple_weekday else 1
                events.append((event_utc, multiplier))
        day += timedelta(days=1)
    return events


def run_shared_replay(
    plans: pd.DataFrame,
    breakout_signals: pd.DataFrame,
    *,
    m1: pd.DataFrame,
    h4_atr: pd.DataFrame,
    news_events: pd.DataFrame,
    config: SharedExecutionConfig,
    strategies: set[str] | None = None,
    audit_window_utc: tuple[pd.Timestamp, pd.Timestamp] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """One M1 event loop; optional forensic snapshots do not change execution rules."""
    engine_cfg = config.engine_config()
    if audit_window_utc is not None:
        audit_start, audit_end = (_norm_ts(v) for v in audit_window_utc)
        if audit_start >= audit_end:
            raise ValueError("audit_window_utc must have start < end")
        audit_window_utc = (audit_start, audit_end)
    wanted = strategies or {
        "price_action",
        "david_paul_reverse_divergence",
        BREAKOUT_NAME,
    }
    bars = _prepare_bars(m1)
    if "spread" not in bars:
        bars["spread"] = standard_account_spread_points(bars["timestamp"])
    plans_prepared = _prepare_plans(plans)
    bars = bars.loc[(bars["timestamp"] >= START) & (bars["timestamp"] < END)].reset_index(drop=True)
    if bars.empty:
        raise ValueError("No M1 execution bars exist in the requested period")
    swap_rollovers_by_bar: dict[int, list[tuple[pd.Timestamp, int]]] = {}
    swap_schedule: list[tuple[pd.Timestamp, int]] = []
    if config.swap_enabled:
        first_bar_time = pd.Timestamp(bars["timestamp"].iloc[0])
        last_bar_time = pd.Timestamp(bars["timestamp"].iloc[-1])
        swap_schedule = _build_swap_rollover_schedule(
            first_bar_time - pd.Timedelta(minutes=1),
            last_bar_time,
            timezone_name=config.swap_rollover_timezone,
            rollover_hour=config.swap_rollover_hour,
            rollover_minute=config.swap_rollover_minute,
            triple_weekday=config.swap_triple_weekday,
        )
        bar_times_ns = pd.DatetimeIndex(bars["timestamp"]).as_unit("ns").asi8
        for event_time, multiplier in swap_schedule:
            # Charge after processing the last observed M1 bar before rollover.
            # Stop/target exits on that bar are handled first, so only positions
            # surviving to the rollover boundary incur swap.
            bar_idx = int(np.searchsorted(bar_times_ns, event_time.value, side="left") - 1)
            if 0 <= bar_idx < len(bar_times_ns):
                swap_rollovers_by_bar.setdefault(bar_idx, []).append((event_time, multiplier))
    news = prepare_news_events(news_events)
    cutoffs = high_impact_exit_cutoffs(news, pre_exit_minutes=config.news_exit_pre_minutes)
    cutoff_map = {_norm_ts(ts): reason for ts, reason in cutoffs}
    sk = ZoneInfo(config.timezone)
    audit_bar_rows: list[dict[str, Any]] = []
    audit_position_rows: list[dict[str, Any]] = []
    audit_event_rows: list[dict[str, Any]] = []
    rollover_saved_stops: dict[str, float] = {}
    rollover_breach_seen: set[str] = set()

    entries_at: dict[int, list[dict[str, Any]]] = {}
    skipped_before_replay: list[dict[str, Any]] = []
    bar_ns = pd.DatetimeIndex(bars["timestamp"]).as_unit("ns").asi8
    for row in plans_prepared.to_dict("records"):
        strategy = str(row["strategy"])
        if strategy not in wanted:
            continue
        entry_time = _norm_ts(row["entry_time"])
        idx = int(np.searchsorted(bar_ns, entry_time.value, side="left"))
        if idx >= len(bar_ns) or bar_ns[idx] != entry_time.value:
            skipped_before_replay.append(
                {
                    "setup_id": str(row["setup_id"]),
                    "strategy": strategy,
                    "direction": str(row["direction"]),
                    "entry_time": entry_time,
                    "exit_time": pd.NaT,
                    "status": "skipped_no_m1_execution_bar",
                    "reason": "no_m1_execution_bar",
                    "intended_risk": None,
                    "actual_risk": 0.0,
                    "volume_lots": 0.0,
                }
            )
            continue
        entries_at.setdefault(idx, []).append(
            {"kind": "plan", "strategy": strategy, "setup_id": str(row["setup_id"]), "row": row}
        )

    if BREAKOUT_NAME in wanted and breakout_signals is not None and not breakout_signals.empty:
        for row in breakout_signals.to_dict("records"):
            idx = map_signal_to_m1(bars["timestamp"], row["signal_time"])
            if idx is None:
                skipped_before_replay.append(
                    {
                        "setup_id": str(row["signal_id"]),
                        "strategy": BREAKOUT_NAME,
                        "direction": row["direction"],
                        "entry_time": pd.Timestamp(row["signal_time"]),
                        "exit_time": pd.NaT,
                        "status": "skipped_no_m1_execution_bar",
                        "reason": "no_m1_available_after_signal",
                        "intended_risk": None,
                        "actual_risk": 0.0,
                        "volume_lots": 0.0,
                    }
                )
                continue
            entries_at.setdefault(idx, []).append(
                {
                    "kind": "breakout",
                    "strategy": BREAKOUT_NAME,
                    "setup_id": str(row["signal_id"]),
                    "row": row,
                }
            )

    h4_valid = h4_atr.dropna(subset=["atr"]).sort_values("close_time").reset_index(drop=True)
    h4_ns = pd.DatetimeIndex(pd.to_datetime(h4_valid["close_time"], utc=True)).as_unit("ns").asi8
    h4_values = h4_valid["atr"].to_numpy(float)
    atr_indices = np.searchsorted(h4_ns, bar_ns, side="right") - 1
    atr_at_m1 = np.where(
        atr_indices >= 0,
        h4_values[np.maximum(atr_indices, 0)] if len(h4_values) else np.nan,
        np.nan,
    )

    active: dict[str, _Position | BreakoutPosition] = {}
    meta: dict[str, dict[str, float]] = {}
    trade_rows = skipped_before_replay.copy()
    equity_rows: list[dict[str, Any]] = []
    balance = float(config.initial_capital)
    max_reserved = 0.0
    max_reserved_fraction = 0.0
    max_open_positions = 0
    risk_cap_rejections = 0
    breakout_active = 0
    total_commission_entry_usd = 0.0
    total_commission_exit_usd = 0.0
    total_swap_pnl_usd = 0.0
    total_swap_charges_usd = 0.0
    total_swap_credits_usd = 0.0
    swap_position_charge_count = 0
    swap_audit_rows: list[dict[str, Any]] = []
    swap_pnl_cumulative_usd = 0.0

    def annotate_latest(pos_id: str, row: dict[str, Any]) -> None:
        details = meta.get(pos_id, {})
        row.setdefault("swap_pnl_usd", float(details.get("swap_pnl_usd", 0.0)))
        row.setdefault("intended_risk", details.get("intended_risk"))
        row.setdefault("actual_risk", details.get("actual_risk", 0.0))
        row.setdefault("reserved_risk", details.get("reserved_risk", 0.0))
        row.setdefault("volume_lots", details.get("volume_lots", 0.0))
        row.update(details.get("trade_details", {}))

    def force_close(pos_id: str, now: pd.Timestamp, bar: Any, reason: str) -> None:
        nonlocal balance, breakout_active, total_commission_exit_usd
        pos = active[pos_id]
        price = _price_at_open(pos, bar, config)
        if isinstance(pos, BreakoutPosition):
            balance, record = _close_breakout(
                pos,
                timestamp=now,
                price=price,
                reason=reason,
                balance=balance,
                cfg=config,
                engine_cfg=engine_cfg,
            )
            total_commission_exit_usd += float(record.get("commission_exit_usd", 0.0))
            trade_rows.append(record)
            breakout_active -= 1
        else:
            remaining_fraction_before_close = float(pos.remaining_fraction)
            _close_fraction(
                pos,
                pos.remaining_fraction,
                price,
                now,
                balance_holder := {"balance": balance},
                cfg=engine_cfg,
            )
            balance = float(balance_holder["balance"])
            if config.commission_per_lot_round_trip is not None:
                exit_commission = (
                    float(config.commission_per_lot_round_trip)
                    * 0.5
                    * pos.volume_lots
                    * remaining_fraction_before_close
                )
                balance -= exit_commission
                pos.realized_costs += exit_commission
                setattr(
                    pos,
                    "_flat_commission_exit_usd",
                    float(getattr(pos, "_flat_commission_exit_usd", 0.0)) + exit_commission,
                )
                total_commission_exit_usd += exit_commission
            record = _record_plan_trade(
                pos,
                exit_time=now,
                exit_price=price,
                resolution=reason,
                status="closed",
                actual_risk=float(meta[pos_id]["actual_risk"]),
            )
            record["intended_risk"] = meta[pos_id]["intended_risk"]
            record["reserved_risk"] = meta[pos_id]["reserved_risk"]
            record.update(meta[pos_id]["fundamental_context"])
            trade_rows.append(record)
        annotate_latest(pos_id, trade_rows[-1])
        active.pop(pos_id)
        meta.pop(pos_id, None)

    for i, bar in enumerate(bars.itertuples(index=False)):
        now = _norm_ts(bar.timestamp)
        swap_pnl_this_bar_usd = 0.0
        swap_positions_charged_this_bar = 0
        local = now.tz_convert(sk)
        local_minute = local.hour * 60 + local.minute
        rollover = (
            local_minute >= config.rollover_start_minute_sk
            or local_minute < config.rollover_restore_minute_sk
        )

        if config.force_close_on_weekend and weekend_close_due(
            now, close_minute=config.session_end_minute_sk
        ):
            for pos_id in list(active):
                if active[pos_id].entry_time < now:
                    force_close(pos_id, now, bar, "weekend_force_close")
        news_reason = (
            cutoff_map.get(now)
            if config.force_close_on_high_impact_news
            else None
        )
        if news_reason is not None:
            for pos_id in list(active):
                if active[pos_id].entry_time < now:
                    force_close(pos_id, now, bar, news_reason)

        for pos_id, pos in active.items():
            if isinstance(pos, BreakoutPosition):
                # TFB breakout stops remain active during rollover in this engine.
                continue
            in_audit_window = (
                audit_window_utc is not None
                and audit_window_utc[0] <= now < audit_window_utc[1]
            )
            if rollover and config.remove_stops_during_rollover:
                if pos.current_stop is not None:
                    saved_stop = float(pos.current_stop)
                    rollover_saved_stops[pos_id] = saved_stop
                    rollover_breach_seen.discard(pos_id)
                    if in_audit_window:
                        audit_event_rows.append(
                            {
                                "timestamp_utc": now.isoformat(),
                                "timestamp_sk": local.isoformat(),
                                "event": "stop_removed_for_rollover",
                                "setup_id": pos_id,
                                "strategy": pos.strategy,
                                "position_type": "plan",
                                "direction": pos.direction,
                                "entry_time_utc": pos.entry_time.isoformat(),
                                "stop_before_rollover": saved_stop,
                                "stop_after_event": None,
                                "stop_moved_to_be": bool(pos.stop_moved_to_be),
                                "rollover_active": True,
                                "m1_open": float(bar.open),
                                "m1_high": float(bar.high),
                                "m1_low": float(bar.low),
                                "m1_close": float(bar.close),
                            }
                        )
                elif pos_id not in rollover_saved_stops:
                    # Defensive fallback if the audit window starts mid-rollover.
                    rollover_saved_stops[pos_id] = float(
                        pos.entry_price if pos.stop_moved_to_be else pos.original_stop
                    )
                pos.current_stop = None
            elif not rollover and pos.current_stop is None:
                saved_stop = rollover_saved_stops.get(pos_id)
                restored_stop = float(
                    pos.entry_price if pos.stop_moved_to_be else pos.original_stop
                )
                pos.current_stop = restored_stop
                if saved_stop is not None and in_audit_window:
                    audit_event_rows.append(
                        {
                            "timestamp_utc": now.isoformat(),
                            "timestamp_sk": local.isoformat(),
                            "event": "stop_restored_after_rollover",
                            "setup_id": pos_id,
                            "strategy": pos.strategy,
                            "position_type": "plan",
                            "direction": pos.direction,
                            "entry_time_utc": pos.entry_time.isoformat(),
                            "stop_before_rollover": saved_stop,
                            "stop_after_event": restored_stop,
                            "stop_moved_to_be": bool(pos.stop_moved_to_be),
                            "rollover_active": False,
                            "m1_open": float(bar.open),
                            "m1_high": float(bar.high),
                            "m1_low": float(bar.low),
                            "m1_close": float(bar.close),
                        }
                    )
                rollover_saved_stops.pop(pos_id, None)
                rollover_breach_seen.discard(pos_id)

        bid_open = float(bar.open)
        ask_open = bid_open + max(0.0, float(bar.spread)) * config.point
        candidates = sorted(
            entries_at.get(i, []),
            key=lambda item: (STRATEGY_ORDER.index(item["strategy"]), item["setup_id"]),
        )
        for candidate in candidates:
            raw = candidate["row"]
            pos_id = candidate["setup_id"]
            strategy = candidate["strategy"]
            equity_before = _active_equity(balance, active, bid_open, ask_open, config)
            direction_raw = str(raw.get("direction", "")).strip().lower()
            direction = {
                "bullish": "long",
                "bearish": "short",
                "long": "long",
                "short": "short",
            }.get(direction_raw)
            intended = equity_before * config.risk_fraction
            decision = {
                "setup_id": pos_id,
                "strategy": strategy,
                "direction": direction or direction_raw,
                "entry_time": now,
                "exit_time": pd.NaT,
                "equity_before_entry": equity_before,
                "intended_risk": intended,
                "actual_risk": 0.0,
                "reserved_risk": 0.0,
                "volume_lots": 0.0,
                "selected_risk_fraction": None,
                "selected_risk_tier_percent": None,
                "risk_tier_escalations": 0,
                "risk_tiers_attempted": None,
                "logical_entry": None,
                "logical_stop": None,
                "status": "",
                "reason": "",
            }
            if direction is None:
                decision.update(status="skipped_invalid_direction", reason="unsupported_direction")
                trade_rows.append(decision)
                continue
            if weekend_close_due(now, close_minute=config.session_end_minute_sk):
                decision.update(status="skipped_outside_session", reason="outside_daily_session_or_weekend")
                trade_rows.append(decision)
                continue
            if rollover:
                decision.update(status="skipped_rollover_lock", reason="rollover_lock")
                trade_rows.append(decision)
                continue
            allowed, why = setup_reading_allowed(
                now,
                news,
                pre_news_minutes=config.pre_news_minutes,
                post_news_minutes=config.post_news_minutes,
            )
            if not allowed:
                skip_status = (
                    "skipped_news_entry_lock"
                    if why == "high_impact_news_window"
                    else "skipped_outside_session"
                )
                decision.update(status=skip_status, reason=why)
                trade_rows.append(decision)
                continue
            if (
                candidate["kind"] == "breakout"
                and config.breakout_max_positions is not None
                and breakout_active >= config.breakout_max_positions
            ):
                decision.update(
                    status="skipped_breakout_position_already_open",
                    reason="breakout_max_concurrent_positions",
                )
                trade_rows.append(decision)
                continue

            spread_points = max(0.0, float(bar.spread))
            spread_price = spread_points * config.point
            slippage = config.entry_slippage_price
            if candidate["kind"] == "plan":
                logical_entry = float(raw["entry_price"])
                logical_stop = float(raw["stop_price"])
                logical_target = float(raw["target_price"])
                malformed = not math.isfinite(logical_entry) or not math.isfinite(logical_stop)
                malformed |= (
                    logical_stop >= logical_entry if direction == "long" else logical_stop <= logical_entry
                )
                if malformed:
                    decision.update(status="skipped_invalid_stop", reason="invalid_logical_stop")
                    trade_rows.append(decision)
                    continue
                entry = ask_open + slippage if direction == "long" else bid_open - slippage
                stop = logical_stop - spread_price if direction == "long" else logical_stop + spread_price
                if stop >= entry if direction == "long" else stop <= entry:
                    decision.update(status="skipped_invalid_stop", reason="invalid_execution_stop")
                    trade_rows.append(decision)
                    continue
                atr = None
                structural_stop_distance = abs(logical_entry - logical_stop)
            else:
                entry = ask_open + slippage if direction == "long" else bid_open - slippage
                atr = float(raw["atr"])
                if not math.isfinite(atr) or atr <= 0:
                    decision.update(status="skipped_invalid_atr", reason="invalid_atr")
                    trade_rows.append(decision)
                    continue
                stop = (
                    entry - config.breakout_atr_stop * atr
                    if direction == "long"
                    else entry + config.breakout_atr_stop * atr
                )
                logical_entry = float(raw.get("signal_close", entry))
                logical_stop = stop
                logical_target = float("nan")
                structural_stop_distance = config.breakout_atr_stop * atr

            risk_tiers = config.risk_tiers or (config.risk_fraction,)
            sized = size_for_risk_policy(
                equity=equity_before,
                risk_tiers=risk_tiers,
                entry=entry,
                stop=stop,
                contract_size=config.contract_size,
                volume_step=config.volume_step,
                volume_min=config.volume_min,
                commission_rate=max(
                    _commission_rate_for_timestamp(now, engine_cfg), MAX_COMMISSION_RATE
                ),
                commission_per_lot_round_trip=config.commission_per_lot_round_trip,
            )
            decision.update(
                intended_risk=sized["intended_risk"],
                actual_risk=sized["actual_risk"],
                volume_lots=sized["volume_lots"],
                minimum_lot_risk=sized["minimum_lot_risk"],
                selected_risk_fraction=sized["selected_risk_fraction"],
                selected_risk_tier_percent=sized["selected_risk_fraction"] * 100,
                risk_tier_escalations=sized["risk_tier_index"],
                risk_tiers_attempted=";".join(
                    f"{fraction * 100:g}%" for fraction in sized["risk_tiers_attempted"]
                ),
                risk_pct_of_pre_entry_equity=(
                    sized["actual_risk"] / equity_before * 100
                    if equity_before > 0 and sized["volume_lots"] > 0
                    else None
                ),
                structural_stop_distance=structural_stop_distance,
                execution_stop_distance=abs(entry - stop),
                logical_entry=logical_entry,
                logical_stop=logical_stop,
                execution_entry=entry,
                execution_stop=stop,
            )
            volume = sized["volume_lots"]
            actual_risk = sized["actual_risk"]
            if volume < config.volume_min - 1e-12:
                decision.update(
                    selected_risk_fraction=None,
                    selected_risk_tier_percent=None,
                    risk_tier_escalations=None,
                )
                if config.risk_tiers and config.risk_tiers[-1] > config.risk_fraction:
                    decision.update(
                        status="skipped_minimum_lot_risk_exceeds_5pct",
                        reason="minimum_lot_risk_exceeds_5pct",
                    )
                else:
                    decision.update(
                        status="skipped_minimum_lot_exceeds_risk_budget",
                        reason="minimum_lot_exceeds_fixed_risk_budget",
                    )
                trade_rows.append(decision)
                continue
            intended = float(sized["intended_risk"])
            current_reserved = _current_open_risk(active)
            risk_cap_amount = (
                equity_before * config.max_total_open_risk
                if config.max_total_open_risk is not None
                else None
            )
            if (
                risk_cap_amount is not None
                and current_reserved + actual_risk > risk_cap_amount + 1e-9
            ):
                risk_cap_rejections += 1
                decision.update(
                    status="skipped_max_total_open_risk",
                    reason="aggregate_open_risk_cap",
                    reserved_risk=current_reserved + actual_risk,
                    risk_cap_amount=risk_cap_amount,
                )
                trade_rows.append(decision)
                continue

            entry_commission = (
                float(config.commission_per_lot_round_trip) * 0.5 * volume
                if config.commission_per_lot_round_trip is not None
                else _commission(
                    entry * config.contract_size * volume,
                    _commission_rate_for_timestamp(now, engine_cfg),
                )
            )
            balance -= entry_commission
            total_commission_entry_usd += entry_commission
            if candidate["kind"] == "plan":
                target_events = _targets_for_plan(raw)
                target_price = logical_target
                pos = _Position(
                    setup_id=pos_id,
                    strategy=strategy,
                    direction=direction,
                    entry_time=now,
                    entry_price=entry,
                    strategy_entry_price=logical_entry,
                    logical_stop=logical_stop,
                    original_stop=stop,
                    logical_target=logical_target,
                    execution_target=target_price,
                    current_stop=stop,
                    risk_distance=abs(entry - stop),
                    risk_amount=actual_risk,
                    risk_before_execution=equity_before,
                    volume_lots=volume,
                    contract_size=config.contract_size,
                    entry_spread_points=spread_points,
                    slippage_price=slippage,
                    remaining_fraction=1.0,
                    stop_moved_to_be=False,
                    target_events=target_events,
                    target_hit=set(),
                    realized_costs=entry_commission,
                    risk_fraction=float(sized["selected_risk_fraction"]),
                )
            else:
                pos = BreakoutPosition(
                    setup_id=pos_id,
                    direction=direction,
                    entry_idx=i,
                    entry_time=now,
                    entry_price=entry,
                    initial_stop=stop,
                    current_stop=stop,
                    extreme=float(bar.high if direction == "long" else bar.low),
                    volume_lots=volume,
                    intended_risk=intended,
                    actual_risk=actual_risk,
                    reserved_risk=actual_risk,
                    entry_spread_points=spread_points,
                    signal_atr=float(atr),
                    entry_commission=entry_commission,
                    fundamental_context=_context_from_signal(raw),
                    costs=entry_commission,
                )
                breakout_active += 1
            if config.commission_per_lot_round_trip is not None and candidate["kind"] == "plan":
                setattr(pos, "_flat_commission_mode", True)
                setattr(pos, "_flat_commission_entry_usd", entry_commission)
                setattr(pos, "_flat_commission_exit_usd", 0.0)
            active[pos_id] = pos
            meta[pos_id] = {
                "intended_risk": intended,
                "actual_risk": actual_risk,
                "reserved_risk": actual_risk,
                "volume_lots": volume,
                "trade_details": {
                    "equity_before_entry": equity_before,
                    "selected_risk_fraction": sized["selected_risk_fraction"],
                    "selected_risk_tier_percent": sized["selected_risk_fraction"] * 100,
                    "risk_tier_escalations": sized["risk_tier_index"],
                    "risk_tiers_attempted": ";".join(
                        f"{fraction * 100:g}%" for fraction in sized["risk_tiers_attempted"]
                    ),
                    "risk_pct_of_pre_entry_equity": actual_risk / equity_before * 100,
                    "minimum_lot_risk": sized["minimum_lot_risk"],
                    "structural_stop_distance": structural_stop_distance,
                    "execution_stop_distance": abs(entry - stop),
                    "modeled_initial_cash_risk": actual_risk,
                },
                "fundamental_context": {
                    key: raw.get(key)
                    for key in raw
                    if key.startswith("fundamental_")
                    or key in {
                        "gold_bias",
                        "usd_bias",
                        "geopolitical_risk",
                        "inflation_pressure",
                        "monetary_policy_bias",
                        "energy_pressure",
                        "macro_confidence",
                        "macro_conflict",
                        "active_high_impact_events",
                        "news_lock_active",
                        "news_lock_reason",
                    }
                },
            }
            decision.update(status="opened", reason="", reserved_risk=current_reserved + actual_risk)
            max_open_positions = max(max_open_positions, len(active))
            max_reserved = max(max_reserved, _current_open_risk(active))
            if equity_before > 0:
                max_reserved_fraction = max(
                    max_reserved_fraction, _current_open_risk(active) / equity_before
                )

        # A bar is evaluated against stops known before this M1 bar. Stops
        # tightened with this bar's high/low are first active on the next M1.
        for pos_id in list(active):
            pos = active[pos_id]
            if (
                audit_window_utc is not None
                and audit_window_utc[0] <= now < audit_window_utc[1]
                and rollover
                and not isinstance(pos, BreakoutPosition)
                and pos.current_stop is None
                and pos_id in rollover_saved_stops
                and pos_id not in rollover_breach_seen
            ):
                saved_stop = rollover_saved_stops[pos_id]
                spread_price_for_audit = max(0.0, float(bar.spread)) * config.point
                saved_stop_hit = (
                    float(bar.low) <= saved_stop
                    if pos.direction == "long"
                    else float(bar.high) + spread_price_for_audit >= saved_stop
                )
                if saved_stop_hit:
                    rollover_breach_seen.add(pos_id)
                    audit_event_rows.append(
                        {
                            "timestamp_utc": now.isoformat(),
                            "timestamp_sk": local.isoformat(),
                            "event": "price_crossed_saved_stop_while_stop_removed",
                            "setup_id": pos_id,
                            "strategy": pos.strategy,
                            "position_type": "plan",
                            "direction": pos.direction,
                            "entry_time_utc": pos.entry_time.isoformat(),
                            "stop_before_rollover": saved_stop,
                            "stop_after_event": None,
                            "stop_moved_to_be": bool(pos.stop_moved_to_be),
                            "rollover_active": True,
                            "m1_open": float(bar.open),
                            "m1_high": float(bar.high),
                            "m1_low": float(bar.low),
                            "m1_close": float(bar.close),
                            "note": "Counterfactual stop-touch only; actual replay kept position open because current_stop was None.",
                        }
                    )
            if isinstance(pos, BreakoutPosition):
                is_entry_bar = pos.entry_idx == i
                if not is_entry_bar:
                    if pos.direction == "long":
                        stop_hit = float(bar.low) <= pos.current_stop
                        fill = min(float(bar.open), pos.current_stop) if stop_hit else None
                    else:
                        ask_open = float(bar.open) + float(bar.spread) * config.point
                        ask_high = float(bar.high) + float(bar.spread) * config.point
                        stop_hit = ask_high >= pos.current_stop
                        fill = max(ask_open, pos.current_stop) if stop_hit else None
                elif pos.direction == "long":
                    stop_hit = float(bar.low) <= pos.current_stop and (
                        float(bar.low) < float(bar.open) or pos.entry_price <= pos.current_stop
                    )
                    fill = min(float(bar.open), pos.current_stop) if stop_hit else None
                else:
                    ask_open = float(bar.open) + float(bar.spread) * config.point
                    ask_high = float(bar.high) + float(bar.spread) * config.point
                    stop_hit = ask_high >= pos.current_stop and (
                        ask_high > ask_open or pos.entry_price >= pos.current_stop
                    )
                    fill = max(ask_open, pos.current_stop) if stop_hit else None
                if stop_hit:
                    balance, record = _close_breakout(
                        pos,
                        timestamp=now,
                        price=float(fill),
                        reason="stop",
                        balance=balance,
                        cfg=config,
                        engine_cfg=engine_cfg,
                    )
                    total_commission_exit_usd += float(record.get("commission_exit_usd", 0.0))
                    trade_rows.append(record)
                    annotate_latest(pos_id, trade_rows[-1])
                    active.pop(pos_id)
                    meta.pop(pos_id)
                    breakout_active -= 1
                    continue
                if atr_at_m1[i] > 0 and math.isfinite(float(atr_at_m1[i])):
                    pos.extreme = (
                        max(pos.extreme, float(bar.high))
                        if pos.direction == "long"
                        else min(pos.extreme, float(bar.low))
                    )
                    tightened = trail_stop(
                        pos.direction,
                        pos.current_stop,
                        pos.extreme,
                        float(atr_at_m1[i]),
                        config.breakout_trail_atr,
                    )
                    if tightened != pos.current_stop:
                        pos.current_stop = tightened
                        pos.stop_updates += 1
            else:
                before = len(trade_rows)
                remaining_fraction_before = float(pos.remaining_fraction)
                balance, closed = _process_position_bar(
                    pos,
                    bar,
                    now,
                    cfg=engine_cfg,
                    balance=balance,
                    trade_rows=trade_rows,
                    entry_bar=pos.entry_time == now,
                )
                if config.commission_per_lot_round_trip is not None:
                    fraction_closed = max(
                        0.0, remaining_fraction_before - float(pos.remaining_fraction)
                    )
                    exit_commission = (
                        float(config.commission_per_lot_round_trip)
                        * 0.5
                        * pos.volume_lots
                        * fraction_closed
                    )
                    if exit_commission > 0:
                        balance -= exit_commission
                        pos.realized_costs += exit_commission
                        setattr(
                            pos,
                            "_flat_commission_exit_usd",
                            float(getattr(pos, "_flat_commission_exit_usd", 0.0))
                            + exit_commission,
                        )
                        total_commission_exit_usd += exit_commission
                        if closed and len(trade_rows) > before:
                            closed_row = trade_rows[-1]
                            closed_row["costs"] = float(closed_row.get("costs", 0.0)) + exit_commission
                            closed_row["pnl"] = float(closed_row.get("pnl", 0.0)) - exit_commission
                            closed_row["commission_entry_usd"] = float(
                                getattr(pos, "_flat_commission_entry_usd", 0.0)
                            )
                            closed_row["commission_exit_usd"] = float(
                                getattr(pos, "_flat_commission_exit_usd", 0.0)
                            )
                            closed_row["commission_total_usd"] = (
                                closed_row["commission_entry_usd"]
                                + closed_row["commission_exit_usd"]
                            )
                if closed:
                    annotate_latest(pos_id, trade_rows[-1])
                    trade_rows[-1]["intended_risk"] = meta[pos_id]["intended_risk"]
                    trade_rows[-1]["actual_risk"] = meta[pos_id]["actual_risk"]
                    trade_rows[-1]["reserved_risk"] = meta[pos_id]["reserved_risk"]
                    trade_rows[-1]["r_multiple"] = (
                        trade_rows[-1]["pnl"] / meta[pos_id]["actual_risk"]
                        if meta[pos_id]["actual_risk"]
                        else None
                    )
                    trade_rows[-1].update(meta[pos_id]["fundamental_context"])
                    active.pop(pos_id)
                    meta.pop(pos_id)
                elif len(trade_rows) > before:
                    raise RuntimeError("Portfolio position emitted an unexpected trade row")

        # Apply rollover costs only after stop/target execution for the final
        # pre-rollover M1 bar. The signed swap result affects balance immediately,
        # therefore it also affects next-entry sizing and every subsequent equity mark.
        for swap_event_time, swap_multiplier in swap_rollovers_by_bar.get(i, []):
            for pos_id, pos in list(active.items()):
                remaining_fraction = (
                    1.0 if isinstance(pos, BreakoutPosition) else float(pos.remaining_fraction)
                )
                exposed_lots = float(pos.volume_lots) * remaining_fraction
                if exposed_lots <= 0.0:
                    continue
                swap_points = (
                    float(config.swap_long_points)
                    if pos.direction == "long"
                    else float(config.swap_short_points)
                )
                point_value_usd_per_lot = config.contract_size * config.point
                swap_pnl_usd = (
                    swap_points * point_value_usd_per_lot * exposed_lots * swap_multiplier
                )
                balance += swap_pnl_usd
                total_swap_pnl_usd += swap_pnl_usd
                swap_pnl_this_bar_usd += swap_pnl_usd
                swap_positions_charged_this_bar += 1
                swap_position_charge_count += 1
                if swap_pnl_usd < 0:
                    total_swap_charges_usd += -swap_pnl_usd
                else:
                    total_swap_credits_usd += swap_pnl_usd
                meta[pos_id]["swap_pnl_usd"] = (
                    float(meta[pos_id].get("swap_pnl_usd", 0.0)) + swap_pnl_usd
                )
                if isinstance(pos, BreakoutPosition):
                    pos.costs -= swap_pnl_usd
                else:
                    pos.realized_costs -= swap_pnl_usd
                swap_audit_rows.append({
                    "rollover_timestamp_utc": swap_event_time.isoformat(),
                    "rollover_timestamp_new_york": swap_event_time.tz_convert(
                        config.swap_rollover_timezone
                    ).isoformat(),
                    "rollover_multiplier": int(swap_multiplier),
                    "applied_at_m1_bar_utc": now.isoformat(),
                    "setup_id": pos_id,
                    "strategy": BREAKOUT_NAME if isinstance(pos, BreakoutPosition) else pos.strategy,
                    "direction": pos.direction,
                    "volume_lots": float(pos.volume_lots),
                    "remaining_fraction": remaining_fraction,
                    "exposed_lots": exposed_lots,
                    "swap_mode": "points",
                    "swap_points_per_lot": swap_points,
                    "point_value_usd_per_lot": point_value_usd_per_lot,
                    "swap_pnl_usd": float(swap_pnl_usd),
                    "accounting_basis": (
                        "USD simulation; XAUUSD contract size 100, point 0.01, "
                        "profit currency USD; 1 USD per point per standard lot"
                    ),
                })

        swap_pnl_cumulative_usd += swap_pnl_this_bar_usd
        spread = max(0.0, float(bar.spread)) * config.point
        close_bid = float(bar.close)
        close_ask = close_bid + spread
        equity = _active_equity(balance, active, close_bid, close_ask, config)
        reserved = _current_open_risk(active)
        max_reserved = max(max_reserved, reserved)
        if equity > 0:
            max_reserved_fraction = max(max_reserved_fraction, reserved / equity)
        equity_rows.append(
            {
                "timestamp": now,
                "balance": balance,
                "equity": equity,
                "open_positions": len(active),
                "reserved_open_risk": reserved,
                "reserved_open_risk_fraction_of_marked_equity": (
                    reserved / equity if equity > 0 else None
                ),
                "reserved_open_risk_above_4pct": (
                    reserved / equity > RISK_CAP if equity > 0 else None
                ),
                "swap_pnl_this_bar_usd": swap_pnl_this_bar_usd,
                "cumulative_swap_pnl_usd": swap_pnl_cumulative_usd,
                "swap_positions_charged_this_bar": swap_positions_charged_this_bar,
            }
        )

        if (
            audit_window_utc is not None
            and audit_window_utc[0] <= now < audit_window_utc[1]
        ):
            audit_bar_rows.append(
                {
                    "timestamp_utc": now.isoformat(),
                    "timestamp_sk": local.isoformat(),
                    "local_hour_minute": local.strftime("%H:%M"),
                    "rollover_active": bool(rollover),
                    "m1_open": float(bar.open),
                    "m1_high": float(bar.high),
                    "m1_low": float(bar.low),
                    "m1_close": float(bar.close),
                    "spread_points": float(bar.spread),
                    "balance": float(balance),
                    "equity": float(equity),
                    "floating_pnl_at_close_mark": float(equity - balance),
                    "open_positions": int(len(active)),
                    "reserved_open_risk": float(reserved),
                    "reserved_open_risk_fraction": float(reserved / equity) if equity > 0 else None,
                }
            )
            for pos_id, pos in active.items():
                is_breakout = isinstance(pos, BreakoutPosition)
                direction = pos.direction
                entry_price = float(pos.entry_price)
                volume_lots = float(pos.volume_lots)
                mark_price = close_bid if direction == "long" else close_ask
                remaining_fraction = (
                    1.0 if is_breakout else float(pos.remaining_fraction)
                )
                floating_pnl = (
                    (mark_price - entry_price)
                    * (1 if direction == "long" else -1)
                    * config.contract_size
                    * volume_lots
                    * remaining_fraction
                )
                audit_position_rows.append(
                    {
                        "timestamp_utc": now.isoformat(),
                        "timestamp_sk": local.isoformat(),
                        "rollover_active": bool(rollover),
                        "setup_id": pos_id,
                        "strategy": BREAKOUT_NAME if is_breakout else pos.strategy,
                        "position_type": "breakout" if is_breakout else "plan",
                        "direction": direction,
                        "entry_time_utc": pos.entry_time.isoformat(),
                        "entry_price": entry_price,
                        "current_stop": (
                            float(pos.current_stop) if pos.current_stop is not None else None
                        ),
                        "saved_pre_rollover_stop": rollover_saved_stops.get(pos_id),
                        "stop_is_removed": bool(
                            not is_breakout
                            and rollover
                            and pos.current_stop is None
                            and pos_id in rollover_saved_stops
                        ),
                        "stop_moved_to_be": (
                            bool(pos.stop_moved_to_be) if not is_breakout else None
                        ),
                        "original_stop": (
                            float(pos.original_stop) if not is_breakout else float(pos.initial_stop)
                        ),
                        "volume_lots": volume_lots,
                        "actual_risk": (
                            float(pos.risk_amount) if not is_breakout else float(pos.actual_risk)
                        ),
                        "remaining_fraction": remaining_fraction,
                        "floating_pnl_at_close_mark": float(floating_pnl),
                        "float_mark_price": float(mark_price),
                    }
                )

    last_bar = bars.iloc[-1]
    last_time = _norm_ts(last_bar["timestamp"])
    last_spread = max(0.0, float(last_bar["spread"])) * config.point
    for pos_id, pos in active.items():
        if isinstance(pos, BreakoutPosition):
            close_mark = float(last_bar["close"]) if pos.direction == "long" else float(last_bar["close"]) + last_spread
            trade_rows.append(
                {
                    "setup_id": pos.setup_id,
                    "strategy": BREAKOUT_NAME,
                    "direction": pos.direction,
                    "status": "open_at_end",
                    "entry_time": pos.entry_time,
                    "exit_time": pd.NaT,
                    "entry_price": pos.entry_price,
                    "exit_price": None,
                    "initial_stop": pos.initial_stop,
                    "final_stop": pos.current_stop,
                    "stop_updates": pos.stop_updates,
                    "signal_atr": pos.signal_atr,
                    "volume_lots": pos.volume_lots,
                    "intended_risk": pos.intended_risk,
                    "actual_risk": pos.actual_risk,
                    "reserved_risk": pos.reserved_risk,
                    "gross_pnl": pos.gross_pnl,
                    "costs": pos.costs,
                    "commission_entry_usd": pos.entry_commission,
                    "commission_exit_usd": 0.0,
                    "commission_total_usd": pos.entry_commission,
                    "floating_pnl": (close_mark - pos.entry_price)
                    * (1 if pos.direction == "long" else -1)
                    * config.contract_size * pos.volume_lots,
                    "pnl": None,
                    **pos.fundamental_context,
                }
            )
            annotate_latest(pos_id, trade_rows[-1])
        else:
            trade_rows.append(
                _record_plan_trade(
                    pos,
                    exit_time=pd.NaT,
                    exit_price=None,
                    resolution="end_of_data",
                    status="open_at_end",
                    actual_risk=float(meta[pos_id]["actual_risk"]),
                )
            )
            trade_rows[-1]["intended_risk"] = meta[pos_id]["intended_risk"]
            trade_rows[-1]["reserved_risk"] = _risk_reservation(pos)
            trade_rows[-1]["floating_pnl"] = (
                (float(last_bar["close"]) - pos.entry_price)
                * (1 if pos.direction == "long" else -1)
                * pos.contract_size
                * pos.volume_lots
                * pos.remaining_fraction
            )
            trade_rows[-1].update(meta[pos_id]["fundamental_context"])
            annotate_latest(pos_id, trade_rows[-1])
    trades = pd.DataFrame(trade_rows)
    equity_frame = pd.DataFrame(equity_rows)
    result = {
        "status": "completed",
        "bars_simulated": len(bars),
        "first_m1_timestamp": str(bars["timestamp"].iloc[0]),
        "last_m1_timestamp": str(last_time),
        "requested_end_exclusive": END.isoformat(),
        "data_tail_shortfall": str(END - (last_time + pd.Timedelta(minutes=1))),
        "trades_opened": int(trades["status"].isin(["closed", "open_at_end"]).sum()),
        "max_open_positions_observed": int(max_open_positions),
        "max_actual_reserved_risk": float(max_reserved),
        "max_actual_reserved_risk_fraction_of_marked_equity": float(max_reserved_fraction),
        "risk_cap_rejections": int(risk_cap_rejections),
        "risk_cap_fraction": (
            float(config.max_total_open_risk)
            if config.max_total_open_risk is not None
            else None
        ),
        "aggregate_open_risk_cap_enabled": config.max_total_open_risk is not None,
        "m1_bars_above_4pct_reserved_risk": int(
            equity_frame["reserved_open_risk_fraction_of_marked_equity"].gt(RISK_CAP).sum()
        ),
        "breakout_max_concurrent_positions": (int(config.breakout_max_positions) if config.breakout_max_positions is not None else None),
        "strategy_order_same_timestamp": list(STRATEGY_ORDER),
        "breakout_reservation_rule": (
            "Reserve the full initial stop-loss plus estimated entry/stop commissions for the "
            "entire open breakout position. Do not release reservation when the 3x ATR trail "
            "tightens; release only on full close."
        ),
        "other_strategy_reservation_rule": (
            "Reserve the original stop risk including estimated entry/stop commissions, "
            "scaled only by remaining position fraction after partial exits. Tightening or "
            "moving a stop to break-even never releases risk reservation."
        ),
        "trailing_stop_timing": (
            "Use the latest completed H4 ATR available at the M1 timestamp; test the pre-existing "
            "stop against that M1 bar first, then ratchet from its high/low. A new stop is active "
            "from the next M1 bar."
        ),
        "end_of_data_open_positions": len(active),
        "swap_enabled": bool(config.swap_enabled),
        "swap_rollover_events_in_schedule": int(len(swap_schedule)),
        "swap_position_charge_count": int(swap_position_charge_count),
        "swap_total_pnl_usd": float(total_swap_pnl_usd),
        "swap_total_charged_usd": float(total_swap_charges_usd),
        "swap_total_credited_usd": float(total_swap_credits_usd),
        "commission_rate_override": config.commission_rate_override,
        "commission_model": (
            "fixed_usd_per_lot_round_trip"
            if config.commission_per_lot_round_trip is not None
            else (
                "disabled"
                if config.commission_rate_override == 0.0
                else (
                    "rate_override"
                    if config.commission_rate_override is not None
                    else "historical_rate_schedule"
                )
            )
        ),
        "commission_per_lot_round_trip_usd": config.commission_per_lot_round_trip,
        "commission_total_entry_usd": (
            float(total_commission_entry_usd)
            if config.commission_per_lot_round_trip is not None
            else (0.0 if config.commission_rate_override == 0.0 else None)
        ),
        "commission_total_exit_usd": (
            float(total_commission_exit_usd)
            if config.commission_per_lot_round_trip is not None
            else (0.0 if config.commission_rate_override == 0.0 else None)
        ),
        "commission_total_paid_usd": (
            float(total_commission_entry_usd + total_commission_exit_usd)
            if config.commission_per_lot_round_trip is not None
            else (0.0 if config.commission_rate_override == 0.0 else None)
        ),
    }
    if config.swap_enabled:
        result["_swap_audit"] = swap_audit_rows
    if audit_window_utc is not None:
        result["_rollover_audit"] = {
            "window_start_utc": audit_window_utc[0].isoformat(),
            "window_end_utc": audit_window_utc[1].isoformat(),
            "bars": audit_bar_rows,
            "positions": audit_position_rows,
            "events": audit_event_rows,
        }
    return equity_frame, trades, result


def _strategy_trade_summary(trades: pd.DataFrame, strategy: str) -> dict[str, Any]:
    sub = trades.loc[trades["strategy"].astype(str).eq(strategy)].copy()
    return sub


def _flatten_skips(metrics: dict[str, Any]) -> None:
    skips = metrics.get("skips_by_reason", {})
    metrics["skips_minimum_lot"] = int(
        sum(value for key, value in skips.items() if "minimum_lot" in key)
    )
    metrics["skips_risk_cap"] = int(
        sum(value for key, value in skips.items() if "max_total_open_risk" in key)
    )
    metrics["skips_news"] = int(sum(value for key, value in skips.items() if "news" in key))


def _combined_comparison_row(
    config_id: str,
    capital: float,
    risk: float,
    combined_metrics: dict[str, Any],
    standalone: dict[str, dict[str, Any]],
    contribution: dict[str, dict[str, Any]],
    run_result: dict[str, Any],
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "config_id": config_id,
        "initial_capital": capital,
        "risk_fraction": risk,
        "combined_net_pnl": combined_metrics["net_pnl"],
        "combined_closed_trades": combined_metrics["closed_trades"],
        "combined_win_rate": combined_metrics["win_rate"],
        "combined_profit_factor": combined_metrics["profit_factor"],
        "combined_expectancy_r": combined_metrics["expectancy_r"],
        "combined_return_on_initial_capital": combined_metrics["return_on_initial_capital"],
        "combined_max_drawdown_dollars": combined_metrics["max_drawdown_dollars"],
        "combined_max_drawdown_percent": combined_metrics["max_drawdown_percent"],
        "combined_max_drawdown_peak_equity": combined_metrics["max_drawdown_peak_equity"],
        "combined_max_drawdown_peak_timestamp": combined_metrics["max_drawdown_peak_timestamp"],
        "combined_max_drawdown_trough_equity": combined_metrics["max_drawdown_trough_equity"],
        "combined_max_drawdown_trough_timestamp": combined_metrics["max_drawdown_trough_timestamp"],
        "combined_max_drawdown_percent_peak_equity": combined_metrics[
            "max_drawdown_percent_peak_equity"
        ],
        "combined_max_drawdown_percent_peak_timestamp": combined_metrics[
            "max_drawdown_percent_peak_timestamp"
        ],
        "combined_max_drawdown_percent_trough_equity": combined_metrics[
            "max_drawdown_percent_trough_equity"
        ],
        "combined_max_drawdown_percent_trough_timestamp": combined_metrics[
            "max_drawdown_percent_trough_timestamp"
        ],
        "combined_final_marked_equity": combined_metrics["final_marked_equity"],
        "combined_final_realized_equity": combined_metrics["final_realized_equity"],
        "combined_realized_return_on_initial_capital": combined_metrics[
            "realized_return_on_initial_capital"
        ],
        "combined_open_positions_at_end": combined_metrics["open_positions_at_end"],
        "combined_total_trades_opened": combined_metrics["total_trades_opened"],
        "combined_total_skipped_setups": combined_metrics["skipped_setups"],
        "combined_maximum_actual_reserved_risk": run_result["max_actual_reserved_risk"],
        "combined_maximum_actual_reserved_risk_fraction": run_result[
            "max_actual_reserved_risk_fraction_of_marked_equity"
        ],
        "combined_skips_minimum_lot": combined_metrics["skips_minimum_lot"],
        "combined_skips_risk_cap": combined_metrics["skips_risk_cap"],
        "combined_skips_news": combined_metrics["skips_news"],
        "combined_skipped_setups": combined_metrics["skipped_setups"],
        "aggregate_open_risk_cap_enabled": run_result["aggregate_open_risk_cap_enabled"],
        "aggregate_open_risk_cap_fraction": run_result["risk_cap_fraction"],
        "m1_bars_above_4pct_reserved_risk": run_result["m1_bars_above_4pct_reserved_risk"],
    }
    for strategy, record in standalone.items():
        slug = STRATEGY_SLUGS[strategy]
        for field in (
            "net_pnl",
            "closed_trades",
            "win_rate",
            "profit_factor",
            "expectancy_r",
            "return_on_initial_capital",
            "max_drawdown_dollars",
            "max_drawdown_percent",
            "final_marked_equity",
            "open_positions_at_end",
            "skips_minimum_lot",
            "skips_risk_cap",
            "skips_news",
        ):
            row[f"standalone_{slug}_{field}"] = record.get(field)
    for strategy, record in contribution.items():
        slug = STRATEGY_SLUGS[strategy]
        for field in (
            "net_pnl",
            "closed_trades",
            "win_rate",
            "wins",
            "losses",
            "profit_factor",
            "expectancy_r",
            "skips_minimum_lot",
            "skips_risk_cap",
            "skips_news",
        ):
            row[f"combined_contribution_{slug}_{field}"] = record.get(field)
    return row


def _scenario_name(capital: float, risk: float) -> str:
    return f"capital_{int(capital)}_risk_{int(risk * 1000):02d}bp"


def _save_run(
    *,
    out: Path,
    run_id: str,
    run_dir: Path,
    equity: pd.DataFrame,
    trades: pd.DataFrame,
    metrics: dict[str, Any],
    result: dict[str, Any],
    manifest: dict[str, Any],
    code_hashes: dict[str, str],
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    _atomic_csv(run_dir / "trade_log.csv", trades)
    if not equity.empty:
        _atomic_csv(run_dir / "equity_curve_m1.csv", equity)
    _atomic_json(run_dir / "metrics.json", metrics)
    _atomic_json(run_dir / "engine_result.json", result)
    output_paths = sorted(p for p in run_dir.iterdir() if p.is_file())
    manifest["completed_runs"][run_id] = {
        "status": "complete",
        "code_hashes_used": code_hashes,
        "metrics": metrics,
        "result": result,
        "outputs": {str(p.relative_to(out)): sha256_file(p) for p in output_paths},
    }
    _atomic_json(out / "run_manifest.json", manifest)


def _validate_resume(out: Path, signature: str) -> dict[str, Any]:
    manifest_path = out / "run_manifest.json"
    if not manifest_path.exists():
        unexpected = [
            path
            for path in out.iterdir()
            if path.name != "00_canonical_10k_1pct_regression"
        ]
        if unexpected:
            raise RuntimeError(f"Refusing to overwrite unmanifested output directory: {out}")
        return {
            "status": "running",
            "run_signature": signature,
            "completed_runs": {},
            "created_utc": datetime.now(UTC).isoformat(),
        }
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("run_signature") != signature:
        raise RuntimeError("Existing output run does not match current inputs/code/config; cannot resume.")
    for run in manifest.get("completed_runs", {}).values():
        for rel, expected_hash in run.get("outputs", {}).items():
            path = out / rel
            if not path.is_file() or sha256_file(path) != expected_hash:
                raise RuntimeError(f"Completed run output is missing or changed: {path}")
    return manifest


def _write_aggregate_outputs(
    out: Path, manifest: dict[str, Any]
) -> None:
    monthly_rows: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    strategy_rows: list[dict[str, Any]] = []
    per_trade_rows: list[pd.DataFrame] = []
    skip_frames: list[pd.DataFrame] = []
    for scenario in EXPERIMENT_SCENARIOS:
        config_id = scenario["config_id"]
        run_id = f"{config_id}__combined"
        completed = manifest["completed_runs"].get(run_id)
        if not completed:
            continue
        metrics = completed["metrics"]
        result = completed["result"]
        performance = metrics["performance"]
        monthly_rows.extend(metrics.get("monthly_rows", []))
        comparisons.append(
            _combined_comparison_row(
                config_id,
                scenario["initial_capital"],
                scenario["risk_fraction"],
                performance,
                {},
                metrics["contributions"],
                result,
            )
        )
        for strategy, contribution in metrics["contributions"].items():
            strategy_rows.append(
                {
                    "config_id": config_id,
                    "initial_capital": scenario["initial_capital"],
                    "risk_policy": scenario["policy"],
                    "strategy": strategy,
                    **contribution,
                }
            )
        run_folder = out / config_id / "combined" / "all_strategies"
        per_trade = pd.read_csv(run_folder / "trade_log.csv")
        per_trade.insert(0, "config_id", config_id)
        per_trade.insert(1, "risk_policy", scenario["policy"])
        per_trade_rows.append(per_trade)
        if not per_trade.empty:
            skipped = per_trade.loc[per_trade["status"].astype(str).str.startswith("skipped_")].copy()
            if not skipped.empty:
                skip_frames.append(skipped)

    _atomic_csv(out / "monthly_performance.csv", pd.DataFrame(monthly_rows))
    _atomic_csv(out / "strategy_performance.csv", pd.DataFrame(strategy_rows))
    _atomic_csv(out / "scenario_comparison.csv", pd.DataFrame(comparisons))
    if per_trade_rows:
        combined_trade_log = pd.concat(per_trade_rows, ignore_index=True, sort=False)
        _atomic_csv(out / "per_trade_risk_and_sizing.csv", combined_trade_log)
    else:
        combined_trade_log = pd.DataFrame()
        _atomic_csv(out / "per_trade_risk_and_sizing.csv", combined_trade_log)
    if skip_frames:
        skips = pd.concat(skip_frames, ignore_index=True, sort=False)
        skip_report = (
            skips.groupby(
                ["config_id", "risk_policy", "strategy", "status", "reason"],
                dropna=False,
                as_index=False,
            )
            .size()
            .rename(columns={"size": "skipped_setups"})
        )
    else:
        skip_report = pd.DataFrame(
            columns=["config_id", "risk_policy", "strategy", "status", "reason", "skipped_setups"]
        )
    _atomic_csv(out / "skip_reason_report.csv", skip_report)

    if len(comparisons) == len(EXPERIMENT_SCENARIOS):
        ordered = pd.DataFrame(comparisons)
        best = ordered.loc[ordered["combined_net_pnl"].idxmax()]
        lowest_dd = ordered.loc[ordered["combined_max_drawdown_percent"].idxmax()]
        table_frame = ordered[
            [
                "config_id",
                "initial_capital",
                "risk_fraction",
                "combined_net_pnl",
                "combined_return_on_initial_capital",
                "combined_closed_trades",
                "combined_win_rate",
                "combined_profit_factor",
                "combined_expectancy_r",
                "combined_max_drawdown_dollars",
                "combined_max_drawdown_percent",
                "combined_final_marked_equity",
                "combined_open_positions_at_end",
                "combined_maximum_actual_reserved_risk_fraction",
                "combined_skips_minimum_lot",
                "combined_skips_risk_cap",
            ]
        ]
        table_columns = [str(column) for column in table_frame.columns]
        table_rows = [
            [
                "" if pd.isna(value) else (f"{value:.4f}" if isinstance(value, (float, np.floating)) else str(value))
                for value in row
            ]
            for row in table_frame.to_numpy()
        ]
        table = "\n".join(
            [
                "| " + " | ".join(table_columns) + " |",
                "| " + " | ".join("---" for _ in table_columns) + " |",
                *("| " + " | ".join(row) + " |" for row in table_rows),
            ]
        )
        adaptive = next(
            row for row in EXPERIMENT_SCENARIOS if row["policy"] == "minimum_lot_adaptive_risk_ladder"
        )
        adaptive_folder = out / adaptive["config_id"] / "combined" / "all_strategies"
        adaptive_curve = pd.read_csv(adaptive_folder / "equity_curve_m1.csv")
        adaptive_trades = combined_trade_log.loc[
            combined_trade_log["config_id"].eq(adaptive["config_id"])
            & combined_trade_log["status"].isin(["closed", "open_at_end"])
        ].copy()
        adaptive_tier_distribution = (
            adaptive_trades["selected_risk_tier_percent"].value_counts(dropna=False).sort_index()
            if not adaptive_trades.empty
            else pd.Series(dtype=int)
        )
        adaptive_actual_risk = pd.to_numeric(
            adaptive_trades["risk_pct_of_pre_entry_equity"], errors="coerce"
        ).dropna()
        tier_lines = (
            "\n".join(
                f"- {float(tier):g}% tier: {int(count)} trades"
                for tier, count in adaptive_tier_distribution.items()
                if pd.notna(tier)
            )
            or "- No adaptive trades executed."
        )
        risk_quantiles = {
            "median": float(adaptive_actual_risk.quantile(0.50)) if len(adaptive_actual_risk) else None,
            "p90": float(adaptive_actual_risk.quantile(0.90)) if len(adaptive_actual_risk) else None,
            "p95": float(adaptive_actual_risk.quantile(0.95)) if len(adaptive_actual_risk) else None,
            "max": float(adaptive_actual_risk.max()) if len(adaptive_actual_risk) else None,
        }
        adaptive_escalations = int(
            pd.to_numeric(
                adaptive_trades.get("risk_tier_escalations", pd.Series(dtype=float)),
                errors="coerce",
            ).fillna(0).gt(0).sum()
        )
        adaptive_over5 = int(
            combined_trade_log.loc[
                combined_trade_log["config_id"].eq(adaptive["config_id"]),
                "status",
            ]
            .astype(str)
            .eq("skipped_minimum_lot_risk_exceeds_5pct")
            .sum()
        )
        exposure_fraction = pd.to_numeric(
            adaptive_curve["reserved_open_risk_fraction_of_marked_equity"], errors="coerce"
        )
        exposure_peak_idx = int(exposure_fraction.idxmax()) if len(exposure_fraction) else 0
        exposure_peak = float(exposure_fraction.max()) if len(exposure_fraction) else 0.0
        exposure_peak_time = (
            str(adaptive_curve.loc[exposure_peak_idx, "timestamp"]) if len(adaptive_curve) else "unknown"
        )
        m1_bars_over_4 = int(exposure_fraction.gt(RISK_CAP).sum())
        quantile_text = ", ".join(
            f"{name}={value:.3f}%"
            for name, value in risk_quantiles.items()
            if value is not None
        )
        if skip_report.empty:
            skip_table = "No skipped setups."
        else:
            skip_columns = ["config_id", "strategy", "status", "reason", "skipped_setups"]
            skip_header = "| " + " | ".join(skip_columns) + " |"
            skip_rule = "|" + "|".join("---" for _ in skip_columns) + "|"
            skip_body = [
                "| " + " | ".join(str(value) for value in row) + " |"
                for row in skip_report[skip_columns].itertuples(index=False, name=None)
            ]
            skip_table = "\n".join([skip_header, skip_rule, *skip_body])
        summary = (
            "# Strict and adaptive risk experiment\n\n"
            f"Period: {START.isoformat()} through {END.isoformat()} (end exclusive), XAUUSD. "
            f"Effective final M1 bar: {manifest['missing_data']['m1_last_bar_before_requested_end']['last_available_timestamp']}.\n\n"
            "## Combined portfolio comparison\n\n"
            f"{table}\n\n"
            "## Key findings\n\n"
            f"- Highest combined closed-trade P/L: `{best['config_id']}` "
            f"(${best['combined_net_pnl']:,.2f}).\n"
            f"- Smallest percentage marked-equity drawdown: `{lowest_dd['config_id']}` "
            f"({lowest_dd['combined_max_drawdown_percent']:.2%}).\n"
            "- Both rows are genuine shared-account M1 replays. Cash and percentage drawdowns are "
            "calculated independently from the marked-equity curve, including floating P/L.\n"
            "- PA H1-origin REJECTION plans alone are excluded; DP plans and PA M15/M5 rejection "
            "confirmations/triggers are retained. The legacy Trendline strategy is not included.\n"
            "- Adaptive selected-tier trade counts:\n"
            f"{tier_lines}\n"
            f"- Adaptive trades escalated above 1%: {adaptive_escalations}; setups skipped above the "
            f"5% ceiling: {adaptive_over5}.\n"
            f"- Adaptive actual per-trade risk as a fraction of pre-entry equity: {quantile_text}.\n"
            f"- Adaptive max M1 reserved-risk exposure: {exposure_peak:.3%} on {exposure_peak_time}; "
            f"bars above 4%: {m1_bars_over_4:,}. Scenario B has no aggregate open-risk cap.\n"
            "- R is net realized trade P/L divided by modeled initial cash risk (including conservative "
            "entry/stop commission estimates); for adaptive trades, the denominator is that trade's "
            "selected tier's actual initial risk, not a fixed 1% budget.\n"
            "- Broker margin, margin calls, stop-out, and forced liquidation are not simulated.\n"
            "## Skipped setups\n\n"
            f"{skip_table}\n\n"
            "Research-only; production strategy and live-trading code are unchanged.\n"
        )
        (out / "00_executive_summary.md").write_text(summary, encoding="utf-8")
    aggregate_names = (
        "scenario_comparison.csv",
        "strategy_performance.csv",
        "monthly_performance.csv",
        "per_trade_risk_and_sizing.csv",
        "skip_reason_report.csv",
        "00_executive_summary.md",
    )
    manifest["aggregate_output_hashes"] = {
        name: sha256_file(out / name)
        for name in aggregate_names
        if (out / name).is_file()
    }


def _prepare_inputs(data_root: Path, plans_path: Path, lifecycle_path: Path) -> dict[str, Path]:
    return {
        "plans": plans_path,
        "lifecycle": lifecycle_path,
        "m1": data_root / Path("processed") / "live_mt5_reference_period" / "XAUUSD_M1.parquet",
        "d1": data_root / Path("processed") / "live_mt5_reference_period" / "XAUUSD_D1.parquet",
        "h4": data_root / Path("processed") / "live_mt5_reference_period" / "XAUUSD_H4.parquet",
        "h1": data_root / Path("processed") / "live_mt5_reference_period" / "XAUUSD_H1.parquet",
        "news": data_root / Path("processed") / "fundamental" / "news_events_true_replay.parquet",
        "daily_context": data_root / Path("processed") / "fundamental" / "gdelt_daily_context.parquet",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=ROOT.parents[1] / "trading_system_v1" / "data",
    )
    parser.add_argument(
        "--plans",
        type=Path,
        default=Path(r"C:\Users\kiret\Downloads\phase7_quality_export\phase7c_final_plans_annual.csv"),
    )
    parser.add_argument(
        "--lifecycle",
        type=Path,
        default=Path(r"C:\Users\kiret\Downloads\phase7_quality_export\phase7c_lifecycle_rows_annual.csv"),
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--canonical-regression", type=Path, default=None)
    args = parser.parse_args()
    out = (
        args.out.resolve()
        if args.out
        else ROOT
        / "outputs"
        / f"strict_adaptive_risk_experiment_{datetime.now(UTC):%Y%m%d_%H%M%S}"
    )
    out.mkdir(parents=True, exist_ok=True)
    _, regression_record = _resolve_canonical_regression(args.canonical_regression)
    data_root = args.data_root.resolve()
    paths = _prepare_inputs(data_root, args.plans.resolve(), args.lifecycle.resolve())
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required local inputs are missing: " + "; ".join(missing))
    code_hashes = {str(path): sha256_file(path) for path in HASHED_CODE_FILES}
    input_hashes = {
        name: {"path": str(path), "sha256": sha256_file(path)} for name, path in paths.items()
    }
    signature_data = {
        "inputs": input_hashes,
        "code": code_hashes,
        "period": {"start": START.isoformat(), "end_exclusive": END.isoformat()},
        "scenarios": EXPERIMENT_SCENARIOS,
        "commission_rate_override": None,
        "sizing_basis": "marked equity immediately before entry; per-scenario risk tiers",
        "canonical_regression": regression_record,
        "execution_parameters": {
            "entry_slippage_price": 0.02,
            "spread_points": (12, 13, 14),
            "aggregate_open_risk_caps": {
                scenario["config_id"]: scenario["max_total_open_risk"]
                for scenario in EXPERIMENT_SCENARIOS
            },
            "breakout_max_concurrent_positions": 1,
            "commission_rate_override": None,
        },
    }
    signature = hashlib.sha256(
        json.dumps(signature_data, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    manifest = _validate_resume(out, signature)
    manifest.update(
        {
            "created_utc": manifest.get("created_utc", datetime.now(UTC).isoformat()),
            "status": "running",
            "period": {"start": START.isoformat(), "end_exclusive": END.isoformat()},
            "git": {
                "commit": git_value("rev-parse", "HEAD"),
                "branch": git_value("branch", "--show-current"),
                "worktree_status_at_start": (git_value("status", "--short") or "").splitlines(),
            },
            "inputs": input_hashes,
            "code_hashes": code_hashes,
            "per_strategy_trade_log_files": {
                "price_action": "trade_log_pa.csv",
                "david_paul_reverse_divergence": "trade_log_dp.csv",
                "trend_following_breakout": "trade_log_tfb.csv",
            },
            "run_signature": signature,
            "canonical_regression": regression_record,
            "tested_configurations": EXPERIMENT_SCENARIOS,
            "sizing_basis": (
                "Common marked account equity at each M1 entry open. Scenario A uses fixed 0.40%; "
                "Scenario B selects the lowest executable tier in 1.00%-5.00%, independently per "
                "setup. Existing cost-aware sizing floors to 0.01 lots; no forced minimum lot."
            ),
            "risk_cap": {
                "by_scenario": {
                    scenario["config_id"]: {
                        "enabled": scenario["max_total_open_risk"] is not None,
                        "fraction": scenario["max_total_open_risk"],
                    }
                    for scenario in EXPERIMENT_SCENARIOS
                },
                "reservation_reference": (
                    "Marked equity immediately before each new entry; open risk includes "
                    "conservative entry/stop commission estimates."
                ),
                "breakout_max_concurrent_positions": 1,
                "breakout_reservation": (
                    "Full initial stop price risk plus conservative entry/stop commissions, retained "
                    "unchanged while the 3x ATR trail tightens."
                ),
                "other_strategies_reservation": (
                    "Initial stop price risk plus conservative entry/stop commissions, scaled only "
                    "by remaining fraction after partial exits; BE tightening does not release risk."
                ),
            },
            "execution_rules": {
                "spread": "standard_account_spread_points: deterministic 12/13/14 points",
                "entry_slippage_price_units": 0.02,
                "commission_rate_override": None,
                "commission_schedule": "historical portfolio schedule: 0.000005 before 2025-09-29 UTC, then 0.000007",
                "sizing_commission_assumption": MAX_COMMISSION_RATE,
                "scheduled_news_entry_lock": "system setup_reading_allowed, scheduled USD high-impact, T-15 to T+15",
                "scheduled_high_impact_exit": "force close all open strategies at T-3",
                "breaking_news": "context only; does not lock or force close",
                "session": "system weekday session restriction in Europe/Skopje",
                "rollover": "PA/DP stops suspended and restored per existing portfolio rule; breakout stop remains active per existing breakout rule",
                "weekend": "force close at existing Friday 22:45 Europe/Skopje cutoff",
                "same_m1_bar_stop_and_target": "STOP FIRST",
                "breakout_exit": "initial 2x signal H4 ATR stop; 3x latest available completed-H4 ATR ratchet; no TP",
                "entry_order": "M1 entry candidates sorted by strategy name, then setup ID",
            },
            "r_based_metrics": (
                "Net realized trade P/L divided by that trade's modeled initial cash risk "
                "(cost-aware sizing risk, using the selected per-trade tier for adaptive risk)."
            ),
            "margin_model": {
                "broker_margin": "not modeled",
                "stop_out_or_liquidation": "not modeled",
                "forced_margin_close": "not modeled",
            },
            "missing_data": {
                "daily_geopolitical_context": None,
                "m1_last_bar_before_requested_end": None,
            },
            "completed_runs": manifest.get("completed_runs", {}),
        }
    )
    _atomic_json(out / "run_manifest.json", manifest)

    print("Loading saved annual plan file")
    plans = pd.read_csv(paths["plans"])
    plans["setup_id"] = plans["setup_id"].astype(str)
    plans["strategy"] = plans["strategy"].astype(str).str.strip().str.lower()
    plans["entry_time"] = pd.to_datetime(plans["entry_time"], utc=True, errors="raise")
    if plans["setup_id"].duplicated().any():
        raise ValueError("Saved plans contain duplicate setup_id values")
    selected, origin_audit = classify_and_filter_pa_plans(
        plans,
        h1_path=paths["h1"],
        lifecycle_path=paths["lifecycle"],
    )
    if len(plans) != 2221 or int((plans["strategy"] == "price_action").sum()) != 1248:
        raise RuntimeError("Saved plan counts differ from the verified annual export; stop.")
    if int((plans["strategy"] == "david_paul_reverse_divergence").sum()) != 201:
        raise RuntimeError("Saved approved David Paul plan count changed; stop.")
    _atomic_csv(out / "pa_h1_origin_taxonomy.csv", origin_audit)
    _atomic_csv(
        out / "pa_h1_rejection_removed_plans.csv",
        plans.merge(
            origin_audit[["setup_id", "origin_pattern", "origin_time", "origin_direction"]],
            on="setup_id",
            how="inner",
            validate="one_to_one",
        ).query("strategy == 'price_action' and origin_pattern == 'REJECTION'"),
    )

    print("Loading price, news, and causal daily context")
    m1 = pd.read_parquet(paths["m1"])
    m1["timestamp"] = pd.to_datetime(m1["timestamp"], utc=True, errors="raise")
    m1 = m1.loc[(m1["timestamp"] >= START) & (m1["timestamp"] < END)].copy()
    m1["spread"] = standard_account_spread_points(m1["timestamp"])
    d1 = pd.read_parquet(paths["d1"])
    h4 = pd.read_parquet(paths["h4"])
    for frame in (d1, h4):
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="raise")
    d1 = d1.loc[d1["timestamp"] < END].copy()
    h4 = h4.loc[h4["timestamp"] < END].copy()
    news = prepare_news_events(pd.read_parquet(paths["news"]))
    daily = prepare_daily_context(pd.read_parquet(paths["daily_context"]))
    trend_cfg = TrendFollowingBreakoutConfig(
        initial_capital=10_000,
        risk_fraction=0.01,
        max_total_open_risk=RISK_CAP,
        max_open_positions=1,
        entry_locks_enabled=True,
        entry_slippage_price=0.02,
        commission_rate_override=None,
    )
    d1_table = d1_regime_table(d1, trend_cfg)
    h4_table = h4_breakout_table(h4, trend_cfg)
    breakout_signals, signal_stats = generate_signals(
        d1_table, h4_table, start=START, end=END
    )
    breakout_signals = attach_fundamental_context(
        breakout_signals,
        news,
        daily_context=daily,
        lookback_hours=72,
    )
    last_m1 = pd.Timestamp(m1["timestamp"].iloc[-1])
    manifest["missing_data"]["m1_last_bar_before_requested_end"] = {
        "last_available_timestamp": last_m1.isoformat(),
        "requested_end_exclusive": END.isoformat(),
        "shortfall_after_last_bar_open": str(END - last_m1),
    }
    manifest["data_counts"] = {
        "m1_in_period": len(m1),
        "d1_total_for_warmup": len(d1),
        "h4_total_for_warmup": len(h4),
        "news_events": len(news),
        "daily_context_rows": len(daily),
        "breakout_signals": len(breakout_signals),
        "breakout_signal_statistics": signal_stats,
        "plans_total": len(plans),
        "plans_selected_after_exact_pa_filter": len(selected),
        "pa_plans_removed_h1_rejection": 394,
        "david_paul_plans_retained": 201,
    }
    manifest["missing_data"]["m1_last_bar_before_requested_end"] = {
        "last_available_timestamp": pd.Timestamp(m1["timestamp"].iloc[-1]).isoformat(),
        "requested_end_exclusive": END.isoformat(),
        "shortfall_after_last_bar_open": str(
            END - pd.Timestamp(m1["timestamp"].iloc[-1])
        ),
    }
    manifest["status"] = "running"
    _atomic_json(out / "run_manifest.json", manifest)

    strategies = ("price_action", "david_paul_reverse_divergence", BREAKOUT_NAME)
    for scenario in EXPERIMENT_SCENARIOS:
        config_id = scenario["config_id"]
        run_id = f"{config_id}__combined"
        if run_id in manifest["completed_runs"]:
            print(f"RESUME_SKIP {run_id}")
            continue
        print(f"RUN_START {run_id}", flush=True)
        shared_cfg = SharedExecutionConfig(
            initial_capital=scenario["initial_capital"],
            risk_fraction=scenario["risk_fraction"],
            risk_tiers=tuple(scenario["risk_tiers"]),
            max_total_open_risk=scenario["max_total_open_risk"],
        )
        equity, trades, result = run_shared_replay(
            selected,
            breakout_signals,
            m1=m1,
            h4_atr=h4_table[["close_time", "atr"]],
            news_events=news,
            config=shared_cfg,
            strategies=set(strategies),
        )
        performance = _max_metrics(equity, trades, scenario["initial_capital"])
        _flatten_skips(performance)
        result.update(
            {
                "initial_capital": scenario["initial_capital"],
                "risk_fraction": scenario["risk_fraction"],
                "risk_tiers": list(scenario["risk_tiers"]),
                "risk_policy": scenario["policy"],
                "aggregate_open_risk_cap_enabled": scenario["max_total_open_risk"] is not None,
                "aggregate_open_risk_cap_fraction": scenario["max_total_open_risk"],
                "max_actual_reserved_risk_fraction_of_marked_equity": float(
                    equity["reserved_open_risk_fraction_of_marked_equity"].max()
                ),
                "max_actual_reserved_risk_fraction_timestamp": str(
                    equity.loc[
                        equity["reserved_open_risk_fraction_of_marked_equity"].idxmax(),
                        "timestamp",
                    ]
                ),
                "m1_bars_above_4pct_reserved_risk": int(
                    equity["reserved_open_risk_above_4pct"].fillna(False).sum()
                ),
                "strategy": "combined",
                "run_type": "combined",
            }
        )
        metrics: dict[str, Any] = {
            "config_id": config_id,
            "run_type": "combined",
            "strategy": "combined",
            "risk_fraction": scenario["risk_fraction"],
            "risk_tiers": list(scenario["risk_tiers"]),
            "risk_policy": scenario["policy"],
            "performance": performance,
            "contributions": {},
        }
        for each_strategy in strategies:
            contribution_trades = _strategy_trade_summary(trades, each_strategy)
            contribution_closed = contribution_trades.loc[
                contribution_trades["status"].eq("closed")
            ]
            contribution_pnl = pd.to_numeric(
                contribution_closed.get("pnl", pd.Series(dtype=float)),
                errors="coerce",
            ).fillna(0.0)
            contribution_risk = pd.to_numeric(
                contribution_closed.get("actual_risk", pd.Series(dtype=float)),
                errors="coerce",
            )
            contribution_r = (
                contribution_pnl.loc[contribution_risk.gt(0)]
                / contribution_risk.loc[contribution_risk.gt(0)]
                if len(contribution_risk)
                else pd.Series(dtype=float)
            )
            contribution_wins = contribution_pnl[contribution_pnl > 0]
            contribution_losses = contribution_pnl[contribution_pnl < 0]
            statuses = contribution_trades["status"].astype(str)
            metrics["contributions"][each_strategy] = {
                "net_pnl": float(contribution_pnl.sum()),
                "closed_trades": len(contribution_closed),
                "total_trades_opened": int(statuses.isin(["closed", "open_at_end"]).sum()),
                "wins": int((contribution_pnl > 0).sum()),
                "losses": int((contribution_pnl < 0).sum()),
                "win_rate": float((contribution_pnl > 0).mean())
                if len(contribution_pnl)
                else None,
                "profit_factor": (
                    float(contribution_wins.sum() / abs(contribution_losses.sum()))
                    if len(contribution_losses)
                    else (float("inf") if len(contribution_wins) else None)
                ),
                "expectancy_r": float(contribution_r.mean()) if len(contribution_r) else None,
                "skipped_setups": int(statuses.str.startswith("skipped_").sum()),
                "skips_minimum_lot": int(statuses.str.contains("minimum_lot", regex=False).sum()),
                "skips_risk_cap": int(statuses.str.contains("max_total_open_risk", regex=False).sum()),
                "skips_news": int(statuses.str.contains("news", regex=False).sum()),
            }
        monthly = _monthly_rows(
            trades,
            config_id=config_id,
            run_type="combined",
            strategy="combined",
        )
        for each_strategy in strategies:
            monthly.extend(
                _monthly_rows(
                    _strategy_trade_summary(trades, each_strategy),
                    config_id=config_id,
                    run_type="combined_contribution",
                    strategy=each_strategy,
                )
            )
        metrics["monthly_rows"] = monthly
        executed = trades.loc[trades["status"].isin(["closed", "open_at_end"])]
        metrics["risk_tier_distribution"] = {
            f"{float(tier):g}%": int(count)
            for tier, count in executed["selected_risk_tier_percent"].value_counts().items()
            if pd.notna(tier)
        }
        metrics["risk_tier_escalations_above_1pct"] = int(
            pd.to_numeric(
                executed.get("risk_tier_escalations", pd.Series(dtype=float)),
                errors="coerce",
            ).fillna(0).gt(0).sum()
        )
        run_dir = out / config_id / "combined" / "all_strategies"
        for each_strategy in strategies:
            filename = {
                "price_action": "trade_log_pa.csv",
                "david_paul_reverse_divergence": "trade_log_dp.csv",
                BREAKOUT_NAME: "trade_log_tfb.csv",
            }[each_strategy]
            _atomic_csv(
                run_dir / filename,
                trades.loc[trades["strategy"].eq(each_strategy)].copy(),
            )
        _save_run(
            out=out,
            run_id=run_id,
            run_dir=run_dir,
            equity=equity,
            trades=trades,
            metrics=metrics,
            result=result,
            manifest=manifest,
            code_hashes=code_hashes,
        )
        print(
            f"RUN_DONE {run_id}: closed={performance['closed_trades']} "
            f"net={performance['net_pnl']:.2f} "
            f"dd={performance['max_drawdown_percent']:.4f}",
            flush=True,
        )
        _write_aggregate_outputs(out, manifest)
        _atomic_json(out / "run_manifest.json", manifest)

    all_done = len(manifest["completed_runs"]) == len(EXPERIMENT_SCENARIOS)
    manifest["status"] = "completed" if all_done else "incomplete"
    _write_aggregate_outputs(out, manifest)
    _atomic_json(out / "run_manifest.json", manifest)
    return 0 if all_done else 4


if __name__ == "__main__":
    raise SystemExit(main())
