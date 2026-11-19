from __future__ import annotations

import argparse
import hashlib
import math
import sys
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
from scripts.dp_tfb_two_year_25k_0_5pct_open_risk_cap4_experiment import (
    deterministic_spread_points,
)
from trading_system.fundamental.replay import prepare_news_events
from trading_system.strategy_v33.trend_following_breakout import (
    TrendFollowingBreakoutConfig,
    h4_breakout_table,
)

DEFAULT_START = pd.Timestamp("2024-09-10T00:00:00Z")
DEFAULT_MID = pd.Timestamp("2025-09-10T00:00:00Z")
DEFAULT_END = pd.Timestamp("2026-09-10T00:00:00Z")
START = DEFAULT_START
MID = DEFAULT_MID
END = DEFAULT_END
INITIAL_CAPITAL = 1_000.0
RISK_FRACTION = 0.01
RISK_TIERS = tuple(value / 200 for value in range(2, 11))  # 1.0%, 1.5%, ... 5.0%
AGGREGATE_OPEN_RISK_CAP: float | None = None
# Captured from the connected IC Markets MT5 terminal (XAUUSD, swap_mode=POINTS).
# Rates are held constant over the replay because dated historical swap rates are unavailable.
IC_MARKETS_SWAP_LONG_POINTS = -53.312
IC_MARKETS_SWAP_SHORT_POINTS = 36.608
IC_MARKETS_SWAP_ROLLOVER_TIMEZONE = "America/New_York"
IC_MARKETS_SWAP_ROLLOVER_HOUR = 17
IC_MARKETS_SWAP_ROLLOVER_MINUTE = 0
IC_MARKETS_SWAP_TRIPLE_WEEKDAY = 2  # Wednesday; Python weekday Monday=0.
IC_MARKETS_SWAP_POINT_VALUE_USD_PER_LOT = 1.0  # contract 100 x point 0.01, USD profit currency
IC_MARKETS_SERVER = "ICMarketsSC-MT5-4"
IC_MARKETS_COMPANY = "Raw Trading Ltd"
IC_MARKETS_TERMINAL_ACCOUNT_CURRENCY = "EUR"
BREAKOUT_MAX_POSITIONS: int | None = None
ENTRY_SLIPPAGE_PRICE = 0.02
XAUUSD_POINT = 0.01
XAUUSD_CONTRACT_SIZE_OZ = 100.0
SWAP_POSITION_UNIT_LOTS = 0.01
SPREAD_SEED = 20261117
DP_STRATEGY = "david_paul_reverse_divergence"
TFB_STRATEGY = engine.BREAKOUT_NAME
STRATEGIES = (DP_STRATEGY, TFB_STRATEGY)
SAVED_ARTIFACT_DIRNAME = "continuous_saved_pa_dp_tfb_20240910_20260910_1pct_uncapped"
EXPERIMENT_ID = "dp_tfb_two_year_1k_adaptive_risk_1_to_5pct_no_open_cap_sl_active_20240910_20260910"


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


def build_execution_config(
    *,
    news_exit_pre_minutes: int = 3,
    force_close_on_high_impact_news: bool = True,
    force_close_on_weekend: bool = True,
    commission_rate_override: float | None = None,
    swap_long_usd_per_001_lot: float | None = None,
    swap_short_usd_per_001_lot: float | None = None,
    remove_stops_during_rollover: bool = False,
) -> engine.SharedExecutionConfig:
    """$1,000 account; try minimum-lot executable risk tiers from 1% through 5%; no open-risk cap."""
    if news_exit_pre_minutes < 0:
        raise ValueError("news_exit_pre_minutes must be non-negative.")
    if (swap_long_usd_per_001_lot is None) != (swap_short_usd_per_001_lot is None):
        raise ValueError("Both long and short USD swap rates must be supplied together.")
    if swap_long_usd_per_001_lot is None:
        swap_long_points = IC_MARKETS_SWAP_LONG_POINTS
        swap_short_points = IC_MARKETS_SWAP_SHORT_POINTS
    else:
        if not math.isfinite(swap_long_usd_per_001_lot) or not math.isfinite(
            swap_short_usd_per_001_lot
        ):
            raise ValueError("Swap rates must be finite.")
        usd_per_point_per_lot = XAUUSD_CONTRACT_SIZE_OZ * XAUUSD_POINT
        swap_long_points = swap_long_usd_per_001_lot / (
            SWAP_POSITION_UNIT_LOTS * usd_per_point_per_lot
        )
        swap_short_points = swap_short_usd_per_001_lot / (
            SWAP_POSITION_UNIT_LOTS * usd_per_point_per_lot
        )
    return engine.SharedExecutionConfig(
        initial_capital=INITIAL_CAPITAL,
        risk_fraction=RISK_FRACTION,
        risk_tiers=RISK_TIERS,
        max_total_open_risk=None,
        entry_slippage_price=ENTRY_SLIPPAGE_PRICE,
        point=XAUUSD_POINT,
        contract_size=XAUUSD_CONTRACT_SIZE_OZ,
        breakout_max_positions=BREAKOUT_MAX_POSITIONS,
        remove_stops_during_rollover=remove_stops_during_rollover,
        news_exit_pre_minutes=news_exit_pre_minutes,
        force_close_on_high_impact_news=force_close_on_high_impact_news,
        force_close_on_weekend=force_close_on_weekend,
        commission_rate_override=commission_rate_override,
        swap_enabled=True,
        swap_long_points=swap_long_points,
        swap_short_points=swap_short_points,
        swap_rollover_timezone=IC_MARKETS_SWAP_ROLLOVER_TIMEZONE,
        swap_rollover_hour=IC_MARKETS_SWAP_ROLLOVER_HOUR,
        swap_rollover_minute=IC_MARKETS_SWAP_ROLLOVER_MINUTE,
        swap_triple_weekday=IC_MARKETS_SWAP_TRIPLE_WEEKDAY,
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


def yearly_windows(
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    period_start = START if start is None else start
    period_end = END if end is None else end
    if period_start == DEFAULT_START and period_end == DEFAULT_END:
        return [
            ("year_1_2024-09-10_to_2025-09-10", period_start, DEFAULT_MID),
            ("year_2_2025-09-10_to_2026-09-10", DEFAULT_MID, period_end),
        ]
    return [
        (
            f"period_{period_start:%Y-%m-%d}_to_{period_end:%Y-%m-%d}",
            period_start,
            period_end,
        )
    ]



def build_daily_drawdown_analysis(
    equity_curve: pd.DataFrame,
    *,
    initial_capital: float = INITIAL_CAPITAL,
    threshold: float = 0.05,
) -> pd.DataFrame:
    """Measure UTC-calendar-day drawdown from day-opening equity and intraday peak."""
    required = {"timestamp", "equity"}
    missing = required - set(equity_curve.columns)
    if missing:
        raise ValueError(f"Equity curve is missing required columns: {sorted(missing)}")
    eq = equity_curve[["timestamp", "equity"]].copy()
    eq["timestamp"] = pd.to_datetime(eq["timestamp"], utc=True, errors="raise")
    eq["equity"] = pd.to_numeric(eq["equity"], errors="raise")
    eq = eq.loc[eq["timestamp"].ge(START) & eq["timestamp"].lt(END)]
    eq = eq.sort_values("timestamp").reset_index(drop=True)
    if eq.empty:
        raise ValueError("No equity rows are available for daily drawdown analysis.")

    rows: list[dict[str, Any]] = []
    prior_equity = float(initial_capital)
    prior_timestamp: Any = pd.NaT
    for day, group in eq.groupby(eq["timestamp"].dt.strftime("%Y-%m-%d"), sort=True):
        group = group.reset_index(drop=True)
        day_start_equity = prior_equity
        values = pd.Series(
            [day_start_equity, *group["equity"].astype(float).tolist()],
            dtype=float,
        )
        times = [prior_timestamp, *group["timestamp"].tolist()]
        running_peak = values.cummax()
        peak_to_trough = values.div(running_peak).sub(1.0)
        loss_idx = int(values.idxmin())
        trough_idx = int(peak_to_trough.idxmin())
        peak_idx = int(values.iloc[: trough_idx + 1].idxmax())
        min_equity = float(values.iloc[loss_idx])
        loss_from_day_start = (
            min(0.0, min_equity / day_start_equity - 1.0)
            if day_start_equity > 0
            else float("nan")
        )
        worst_peak_to_trough = float(peak_to_trough.iloc[trough_idx])
        day_start_loss_hit = loss_from_day_start <= -threshold
        intraday_hit = worst_peak_to_trough <= -threshold
        rows.append(
            {
                "date_utc": day,
                "day_start_reference_timestamp_utc": (
                    prior_timestamp.isoformat() if pd.notna(prior_timestamp) else None
                ),
                "first_m1_close_timestamp_utc": group["timestamp"].iloc[0].isoformat(),
                "last_m1_close_timestamp_utc": group["timestamp"].iloc[-1].isoformat(),
                "day_start_equity": day_start_equity,
                "day_max_observed_equity": float(values.max()),
                "day_min_observed_equity": min_equity,
                "worst_equity_timestamp_utc": (
                    times[loss_idx].isoformat() if pd.notna(times[loss_idx]) else None
                ),
                "daily_loss_from_start_dollars": min_equity - day_start_equity,
                "daily_loss_from_start_pct": loss_from_day_start,
                "intraday_peak_equity": float(values.iloc[peak_idx]),
                "intraday_peak_timestamp_utc": (
                    times[peak_idx].isoformat() if pd.notna(times[peak_idx]) else None
                ),
                "intraday_trough_equity": float(values.iloc[trough_idx]),
                "intraday_trough_timestamp_utc": (
                    times[trough_idx].isoformat() if pd.notna(times[trough_idx]) else None
                ),
                "max_intraday_peak_to_trough_dollars": float(
                    values.iloc[trough_idx] - values.iloc[peak_idx]
                ),
                "max_intraday_peak_to_trough_pct": worst_peak_to_trough,
                "day_start_loss_hit_5pct": bool(day_start_loss_hit),
                "intraday_drawdown_hit_5pct": bool(intraday_hit),
                "any_5pct_daily_drawdown_hit": bool(day_start_loss_hit or intraday_hit),
                "measurement_basis": "UTC M1-close-marked equity; opening reference is prior available M1 close",
            }
        )
        prior_equity = float(group["equity"].iloc[-1])
        prior_timestamp = pd.Timestamp(group["timestamp"].iloc[-1])
    return pd.DataFrame(rows)


def build_daily_balance_equity_summary(
    equity_curve: pd.DataFrame,
    *,
    initial_capital: float = INITIAL_CAPITAL,
    timezone_name: str = "Europe/Skopje",
) -> pd.DataFrame:
    """Summarize local-day opening balance/equity and closing balance/equity from M1 marks."""
    required = {"timestamp", "balance", "equity"}
    missing = required - set(equity_curve.columns)
    if missing:
        raise ValueError(f"Equity curve is missing required columns: {sorted(missing)}")
    eq = equity_curve[["timestamp", "balance", "equity"]].copy()
    eq["timestamp"] = pd.to_datetime(eq["timestamp"], utc=True, errors="raise")
    eq["balance"] = pd.to_numeric(eq["balance"], errors="raise")
    eq["equity"] = pd.to_numeric(eq["equity"], errors="raise")
    eq = eq.loc[eq["timestamp"].ge(START) & eq["timestamp"].lt(END)]
    eq = eq.sort_values("timestamp").reset_index(drop=True)
    if eq.empty:
        raise ValueError("No equity rows are available for daily balance/equity summary.")

    eq["timestamp_local"] = eq["timestamp"].dt.tz_convert(timezone_name)
    eq["date_local"] = eq["timestamp_local"].dt.strftime("%Y-%m-%d")
    rows: list[dict[str, Any]] = []
    prior_balance = float(initial_capital)
    prior_equity = float(initial_capital)
    prior_timestamp: Any = pd.NaT
    for day, group in eq.groupby("date_local", sort=True):
        group = group.reset_index(drop=True)
        opening_balance = prior_balance
        opening_equity = prior_equity
        closing_balance = float(group["balance"].iloc[-1])
        closing_equity = float(group["equity"].iloc[-1])
        values = pd.Series(
            [opening_equity, *group["equity"].astype(float).tolist()],
            dtype=float,
        )
        running_peak = values.cummax()
        drawdown = values.div(running_peak).sub(1.0)
        trough_idx = int(drawdown.idxmin())
        peak_idx = int(values.iloc[: trough_idx + 1].idxmax())
        first_local = pd.Timestamp(group["timestamp_local"].iloc[0])
        last_local = pd.Timestamp(group["timestamp_local"].iloc[-1])
        rows.append(
            {
                "date_local": day,
                "timezone": timezone_name,
                "opening_reference_timestamp_local": (
                    pd.Timestamp(prior_timestamp).tz_convert(timezone_name).isoformat()
                    if pd.notna(prior_timestamp)
                    else None
                ),
                "opening_reference_basis": (
                    "initial_capital" if pd.isna(prior_timestamp) else "prior_available_M1_close"
                ),
                "first_m1_close_timestamp_local": first_local.isoformat(),
                "last_m1_close_timestamp_local": last_local.isoformat(),
                "partial_day_at_period_start": bool(pd.isna(prior_timestamp)),
                "partial_day_at_period_end": bool(
                    last_local.hour * 60 + last_local.minute < 23 * 60 + 59
                ),
                "opening_balance": opening_balance,
                "closing_balance": closing_balance,
                "balance_change": closing_balance - opening_balance,
                "balance_return_pct": (
                    closing_balance / opening_balance - 1.0 if opening_balance > 0 else None
                ),
                "opening_equity": opening_equity,
                "closing_equity": closing_equity,
                "equity_change": closing_equity - opening_equity,
                "equity_return_pct": (
                    closing_equity / opening_equity - 1.0 if opening_equity > 0 else None
                ),
                "minimum_observed_equity": float(values.min()),
                "intraday_peak_equity": float(values.iloc[peak_idx]),
                "intraday_trough_equity": float(values.iloc[trough_idx]),
                "max_intraday_peak_to_trough_dollars": float(
                    values.iloc[trough_idx] - values.iloc[peak_idx]
                ),
                "max_intraday_peak_to_trough_pct": float(drawdown.iloc[trough_idx]),
                "measurement_basis": (
                    "Europe/Skopje calendar days; opening reference is initial capital or prior available M1 close; "
                    "balance/equity snapshots use M1-close marks"
                ),
            }
        )
        prior_balance = closing_balance
        prior_equity = closing_equity
        prior_timestamp = pd.Timestamp(group["timestamp"].iloc[-1])
    return pd.DataFrame(rows)


def build_monthly_account_performance(
    equity_curve: pd.DataFrame,
    trades: pd.DataFrame,
    daily_drawdowns: pd.DataFrame,
    *,
    initial_capital: float = INITIAL_CAPITAL,
) -> pd.DataFrame:
    """Combine realized closed-trade stats with marked-equity/monthly and daily-DD metrics."""
    eq = equity_curve[["timestamp", "equity"]].copy()
    eq["timestamp"] = pd.to_datetime(eq["timestamp"], utc=True, errors="raise")
    eq["equity"] = pd.to_numeric(eq["equity"], errors="raise")
    eq = eq.loc[eq["timestamp"].ge(START) & eq["timestamp"].lt(END)]
    eq = eq.sort_values("timestamp").reset_index(drop=True)

    closed = trades.loc[trades["status"].eq("closed")].copy() if not trades.empty else pd.DataFrame()
    if closed.empty:
        closed = pd.DataFrame(columns=["exit_time", "pnl"])
    closed["exit_time"] = pd.to_datetime(closed["exit_time"], utc=True, errors="coerce")
    closed["pnl"] = pd.to_numeric(closed["pnl"], errors="coerce").fillna(0.0)

    first_period = START.tz_localize(None).to_period("M")
    last_period = (END - pd.Timedelta(nanoseconds=1)).tz_localize(None).to_period("M")
    periods = pd.period_range(first_period, last_period, freq="M")
    rows: list[dict[str, Any]] = []
    for period in periods:
        period_start = pd.Timestamp(period.start_time).tz_localize("UTC")
        period_end = pd.Timestamp((period + 1).start_time).tz_localize("UTC")
        lower = max(period_start, START)
        upper = min(period_end, END)
        observed = eq.loc[eq["timestamp"].ge(lower) & eq["timestamp"].lt(upper)].copy()
        before = eq.loc[eq["timestamp"].lt(lower)]
        opening_equity = (
            float(before["equity"].iloc[-1]) if not before.empty else float(initial_capital)
        )
        opening_time = (
            pd.Timestamp(before["timestamp"].iloc[-1]).isoformat()
            if not before.empty
            else None
        )
        closing_equity = (
            float(observed["equity"].iloc[-1]) if not observed.empty else opening_equity
        )
        values = pd.Series(
            [opening_equity, *observed["equity"].astype(float).tolist()],
            dtype=float,
        )
        month_drawdown = float((values / values.cummax() - 1.0).min())
        month_trades = closed.loc[
            closed["exit_time"].ge(lower) & closed["exit_time"].lt(upper)
        ]
        pnl = month_trades["pnl"]
        daily_month = daily_drawdowns.loc[
            daily_drawdowns["date_utc"].astype(str).str.startswith(str(period))
        ]
        rows.append(
            {
                "month": str(period),
                "period_start_utc": lower.isoformat(),
                "period_end_exclusive_utc": upper.isoformat(),
                "day_count_with_market_bars": int(observed["timestamp"].dt.strftime("%Y-%m-%d").nunique()),
                "monthly_opening_equity_reference": opening_equity,
                "opening_reference_timestamp_utc": opening_time,
                "monthly_closing_marked_equity": closing_equity,
                "marked_equity_change_dollars": closing_equity - opening_equity,
                "marked_equity_return_pct": (
                    closing_equity / opening_equity - 1.0 if opening_equity > 0 else None
                ),
                "monthly_max_drawdown_pct": month_drawdown,
                "closed_trades": int(len(month_trades)),
                "wins": int(pnl.gt(0).sum()),
                "losses": int(pnl.lt(0).sum()),
                "win_rate": float(pnl.gt(0).mean()) if len(pnl) else None,
                "realized_closed_trade_net_pnl": float(pnl.sum()),
                "worst_daily_loss_from_start_pct": (
                    float(daily_month["daily_loss_from_start_pct"].min())
                    if not daily_month.empty else None
                ),
                "worst_intraday_peak_to_trough_pct": (
                    float(daily_month["max_intraday_peak_to_trough_pct"].min())
                    if not daily_month.empty else None
                ),
                "days_with_5pct_daily_drawdown": int(
                    daily_month["any_5pct_daily_drawdown_hit"].sum()
                ) if not daily_month.empty else 0,
            }
        )
    return pd.DataFrame(rows)


def summarize_daily_drawdowns(
    daily_drawdowns: pd.DataFrame, *, threshold: float = 0.05
) -> dict[str, Any]:
    """Return worst daily loss measures and whether any UTC day crossed the threshold."""
    if daily_drawdowns.empty:
        raise ValueError("Daily drawdown analysis produced no daily rows.")
    day_start_idx = daily_drawdowns["daily_loss_from_start_pct"].idxmin()
    intraday_idx = daily_drawdowns["max_intraday_peak_to_trough_pct"].idxmin()
    hit_rows = daily_drawdowns.loc[daily_drawdowns["any_5pct_daily_drawdown_hit"]]
    return {
        "threshold_fraction": threshold,
        "calendar_days_analyzed": int(len(daily_drawdowns)),
        "days_at_or_beyond_threshold_by_day_start_loss": int(
            daily_drawdowns["day_start_loss_hit_5pct"].sum()
        ),
        "days_at_or_beyond_threshold_by_intraday_peak_to_trough": int(
            daily_drawdowns["intraday_drawdown_hit_5pct"].sum()
        ),
        "days_at_or_beyond_threshold_by_either_measure": int(
            daily_drawdowns["any_5pct_daily_drawdown_hit"].sum()
        ),
        "any_day_hit_5pct": bool(not hit_rows.empty),
        "first_day_hit_5pct": (
            str(hit_rows["date_utc"].iloc[0]) if not hit_rows.empty else None
        ),
        "worst_daily_loss_from_start_pct": float(
            daily_drawdowns.loc[day_start_idx, "daily_loss_from_start_pct"]
        ),
        "worst_daily_loss_from_start_dollars": float(
            daily_drawdowns.loc[day_start_idx, "daily_loss_from_start_dollars"]
        ),
        "worst_daily_loss_date_utc": str(daily_drawdowns.loc[day_start_idx, "date_utc"]),
        "worst_intraday_peak_to_trough_pct": float(
            daily_drawdowns.loc[intraday_idx, "max_intraday_peak_to_trough_pct"]
        ),
        "worst_intraday_peak_to_trough_dollars": float(
            daily_drawdowns.loc[intraday_idx, "max_intraday_peak_to_trough_dollars"]
        ),
        "worst_intraday_peak_to_trough_date_utc": str(
            daily_drawdowns.loc[intraday_idx, "date_utc"]
        ),
        "measurement_basis": "UTC calendar days; equity marked at M1 closes, includes overnight open-position equity changes at first available bar",
    }



def build_rollover_audit_summary(
    audit_bundle: dict[str, Any],
    daily_drawdowns: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    target_date_utc: str,
) -> dict[str, Any]:
    """Summarize the target day's M1 equity peak/trough and rollover stop events."""
    date_text = pd.Timestamp(target_date_utc).strftime("%Y-%m-%d")
    day_rows = daily_drawdowns.loc[daily_drawdowns["date_utc"].astype(str).eq(date_text)]
    if day_rows.empty:
        raise ValueError(f"No daily equity row exists for {date_text}.")
    day = day_rows.iloc[0]

    bars = pd.DataFrame(audit_bundle.get("bars", []))
    positions = pd.DataFrame(audit_bundle.get("positions", []))
    events = pd.DataFrame(audit_bundle.get("events", []))
    if bars.empty:
        raise ValueError("The selected rollover audit window has no M1 bars.")

    peak_time = pd.Timestamp(day["intraday_peak_timestamp_utc"])
    trough_time = pd.Timestamp(day["intraday_trough_timestamp_utc"])
    peak_iso, trough_iso = peak_time.isoformat(), trough_time.isoformat()

    def bar_at(ts_text: str) -> dict[str, Any]:
        if bars.empty:
            return {}
        stamps = pd.to_datetime(bars["timestamp_utc"], utc=True, errors="coerce")
        rows = bars.loc[stamps.eq(pd.Timestamp(ts_text))]
        if rows.empty:
            return {}
        row = rows.iloc[0]
        return {
            "timestamp_utc": str(row["timestamp_utc"]),
            "timestamp_sk": str(row["timestamp_sk"]),
            "rollover_active": bool(row["rollover_active"]),
            "balance": float(row["balance"]),
            "equity": float(row["equity"]),
            "floating_pnl_at_close_mark": float(row["floating_pnl_at_close_mark"]),
            "open_positions": int(row["open_positions"]),
        }

    def positions_at(ts_text: str) -> pd.DataFrame:
        if positions.empty:
            return pd.DataFrame()
        stamps = pd.to_datetime(positions["timestamp_utc"], utc=True, errors="coerce")
        return positions.loc[stamps.eq(pd.Timestamp(ts_text))].copy()

    peak_positions, trough_positions = positions_at(peak_iso), positions_at(trough_iso)

    def floating_sum(frame: pd.DataFrame) -> float:
        if frame.empty:
            return 0.0
        return float(pd.to_numeric(frame["floating_pnl_at_close_mark"], errors="coerce").fillna(0).sum())

    def grouped_positions(frame: pd.DataFrame) -> list[dict[str, Any]]:
        if frame.empty:
            return []
        out = []
        for strategy, group in frame.groupby("strategy", dropna=False):
            out.append({
                "strategy": str(strategy),
                "position_count": int(len(group)),
                "floating_pnl_at_close_mark": float(
                    pd.to_numeric(group["floating_pnl_at_close_mark"], errors="coerce").fillna(0).sum()
                ),
            })
        return out

    # Per-position marked-PnL changes reveal whether one trade dominates the drawdown.
    position_moves: list[dict[str, Any]] = []
    if not peak_positions.empty or not trough_positions.empty:
        peak_cols = peak_positions[
            ["setup_id", "strategy", "direction", "entry_time_utc", "entry_price", "volume_lots",
             "floating_pnl_at_close_mark", "stop_is_removed", "current_stop", "saved_pre_rollover_stop"]
        ].rename(columns={
            "floating_pnl_at_close_mark": "floating_pnl_at_peak",
            "stop_is_removed": "stop_removed_at_peak",
            "current_stop": "current_stop_at_peak",
            "saved_pre_rollover_stop": "saved_stop_at_peak",
        }) if not peak_positions.empty else pd.DataFrame(
            columns=["setup_id", "strategy", "direction", "entry_time_utc", "entry_price", "volume_lots",
                     "floating_pnl_at_peak", "stop_removed_at_peak", "current_stop_at_peak", "saved_stop_at_peak"]
        )
        trough_cols = trough_positions[
            ["setup_id", "strategy", "direction", "entry_time_utc", "entry_price", "volume_lots",
             "floating_pnl_at_close_mark", "stop_is_removed", "current_stop", "saved_pre_rollover_stop"]
        ].rename(columns={
            "floating_pnl_at_close_mark": "floating_pnl_at_trough",
            "stop_is_removed": "stop_removed_at_trough",
            "current_stop": "current_stop_at_trough",
            "saved_pre_rollover_stop": "saved_stop_at_trough",
        }) if not trough_positions.empty else pd.DataFrame(
            columns=["setup_id", "strategy", "direction", "entry_time_utc", "entry_price", "volume_lots",
                     "floating_pnl_at_trough", "stop_removed_at_trough", "current_stop_at_trough", "saved_stop_at_trough"]
        )
        merged = peak_cols.merge(
            trough_cols,
            on=["setup_id", "strategy", "direction", "entry_time_utc", "entry_price", "volume_lots"],
            how="inner",
        )
        for col in ("floating_pnl_at_peak", "floating_pnl_at_trough"):
            merged[col] = pd.to_numeric(merged[col], errors="coerce")
        merged["floating_pnl_delta"] = (
            merged["floating_pnl_at_trough"].fillna(0.0)
            - merged["floating_pnl_at_peak"].fillna(0.0)
        )
        merged = merged.sort_values("floating_pnl_delta")
        for row in merged.head(25).to_dict("records"):
            position_moves.append({
                "setup_id": str(row.get("setup_id")),
                "strategy": str(row.get("strategy")),
                "direction": str(row.get("direction")),
                "entry_time_utc": str(row.get("entry_time_utc")),
                "entry_price": float(row["entry_price"]),
                "volume_lots": float(row["volume_lots"]),
                "floating_pnl_at_peak": float(row["floating_pnl_at_peak"]) if pd.notna(row.get("floating_pnl_at_peak")) else None,
                "floating_pnl_at_trough": float(row["floating_pnl_at_trough"]) if pd.notna(row.get("floating_pnl_at_trough")) else None,
                "floating_pnl_delta": float(row["floating_pnl_delta"]),
                "stop_removed_at_peak": bool(row["stop_removed_at_peak"]) if pd.notna(row.get("stop_removed_at_peak")) else False,
                "stop_removed_at_trough": bool(row["stop_removed_at_trough"]) if pd.notna(row.get("stop_removed_at_trough")) else False,
                "current_stop_at_peak": float(row["current_stop_at_peak"]) if pd.notna(row.get("current_stop_at_peak")) else None,
                "current_stop_at_trough": float(row["current_stop_at_trough"]) if pd.notna(row.get("current_stop_at_trough")) else None,
                "saved_stop_at_peak": float(row["saved_stop_at_peak"]) if pd.notna(row.get("saved_stop_at_peak")) else None,
                "saved_stop_at_trough": float(row["saved_stop_at_trough"]) if pd.notna(row.get("saved_stop_at_trough")) else None,
            })

    closed_between: list[dict[str, Any]] = []
    if not trades.empty:
        work = trades.copy()
        work["_exit_ts"] = pd.to_datetime(work.get("exit_time"), utc=True, errors="coerce")
        work["_entry_ts"] = pd.to_datetime(work.get("entry_time"), utc=True, errors="coerce")
        status = work.get("status", pd.Series("", index=work.index)).astype(str)
        subset = work.loc[
            status.eq("closed") & work["_exit_ts"].gt(peak_time) & work["_exit_ts"].le(trough_time)
        ].sort_values("_exit_ts")
        for row in subset.to_dict("records"):
            closed_between.append({
                "setup_id": str(row.get("setup_id")),
                "strategy": str(row.get("strategy")),
                "direction": str(row.get("direction")),
                "entry_time_utc": row["_entry_ts"].isoformat() if pd.notna(row["_entry_ts"]) else None,
                "exit_time_utc": row["_exit_ts"].isoformat() if pd.notna(row["_exit_ts"]) else None,
                "exit_reason": str(row.get("resolution", row.get("reason", ""))),
                "pnl": float(row["pnl"]) if pd.notna(row.get("pnl")) else None,
                "initial_stop": float(row["initial_stop"]) if pd.notna(row.get("initial_stop")) else None,
                "final_stop": float(row["final_stop"]) if pd.notna(row.get("final_stop")) else None,
                "stop_updates": int(row["stop_updates"]) if pd.notna(row.get("stop_updates")) else None,
            })

    stop_crosses: list[dict[str, Any]] = []
    if not events.empty and "event" in events:
        crosses = events.loc[
            events["event"].eq("price_crossed_saved_stop_while_stop_removed")
        ].copy()
        crosses["_event_ts"] = pd.to_datetime(crosses["timestamp_utc"], utc=True, errors="coerce")
        crosses.sort_values("_event_ts", inplace=True)
        for row in crosses.to_dict("records"):
            stop_crosses.append({
                "timestamp_utc": str(row["timestamp_utc"]),
                "timestamp_sk": str(row["timestamp_sk"]),
                "setup_id": str(row["setup_id"]),
                "strategy": str(row["strategy"]),
                "direction": str(row["direction"]),
                "entry_time_utc": str(row["entry_time_utc"]),
                "stop_before_rollover": float(row["stop_before_rollover"]),
                "m1_open": float(row["m1_open"]),
                "m1_high": float(row["m1_high"]),
                "m1_low": float(row["m1_low"]),
                "m1_close": float(row["m1_close"]),
            })

    peak_bar, trough_bar = bar_at(peak_iso), bar_at(trough_iso)
    peak_to_trough_bars = bars.copy()
    peak_to_trough_bars["_ts"] = pd.to_datetime(peak_to_trough_bars["timestamp_utc"], utc=True, errors="coerce")
    peak_to_trough_bars = peak_to_trough_bars.loc[
        peak_to_trough_bars["_ts"].ge(peak_time) & peak_to_trough_bars["_ts"].le(trough_time)
    ]
    crosses_between = [
        event for event in stop_crosses
        if peak_time <= pd.Timestamp(event["timestamp_utc"]) <= trough_time
    ]
    return {
        "target_date_utc": date_text,
        "audit_window_start_utc": str(audit_bundle.get("window_start_utc")),
        "audit_window_end_exclusive_utc": str(audit_bundle.get("window_end_utc")),
        "equity_metric_basis": "M1 close-marked equity",
        "daily_intraday_peak_to_trough_pct": float(day["max_intraday_peak_to_trough_pct"]),
        "daily_intraday_peak_to_trough_dollars": float(day["max_intraday_peak_to_trough_dollars"]),
        "peak_timestamp_utc": peak_iso,
        "peak_equity": float(day["intraday_peak_equity"]),
        "peak_timestamp_sk": peak_bar.get("timestamp_sk"),
        "peak_rollover_active": peak_bar.get("rollover_active"),
        "trough_timestamp_utc": trough_iso,
        "trough_equity": float(day["intraday_trough_equity"]),
        "trough_timestamp_sk": trough_bar.get("timestamp_sk"),
        "trough_rollover_active": trough_bar.get("rollover_active"),
        "equity_change_peak_to_trough": float(day["intraday_trough_equity"] - day["intraday_peak_equity"]),
        "peak_balance": peak_bar.get("balance"),
        "trough_balance": trough_bar.get("balance"),
        "peak_floating_pnl": peak_bar.get("floating_pnl_at_close_mark"),
        "trough_floating_pnl": trough_bar.get("floating_pnl_at_close_mark"),
        "balance_change_peak_to_trough": (
            float(trough_bar["balance"]) - float(peak_bar["balance"]) if peak_bar and trough_bar else None
        ),
        "floating_pnl_change_peak_to_trough": (
            float(trough_bar["floating_pnl_at_close_mark"]) - float(peak_bar["floating_pnl_at_close_mark"])
            if peak_bar and trough_bar else None
        ),
        "peak_open_position_count": int(len(peak_positions)),
        "trough_open_position_count": int(len(trough_positions)),
        "peak_open_positions_floating_pnl_total": floating_sum(peak_positions),
        "trough_open_positions_floating_pnl_total": floating_sum(trough_positions),
        "peak_positions_by_strategy": grouped_positions(peak_positions),
        "trough_positions_by_strategy": grouped_positions(trough_positions),
        "positions_with_largest_peak_to_trough_floating_pnl_drops": position_moves,
        "closed_trade_count_between_peak_and_trough": int(len(closed_between)),
        "closed_trades_between_peak_and_trough": closed_between,
        "rollover_bars_in_audit_window": int(bars["rollover_active"].astype(bool).sum()),
        "rollover_overlaps_peak_to_trough_window": bool(
            not peak_to_trough_bars.empty and peak_to_trough_bars["rollover_active"].astype(bool).any()
        ),
        "saved_stop_cross_event_count_in_audit_window": int(len(stop_crosses)),
        "saved_stop_cross_count_between_peak_and_trough": int(len(crosses_between)),
        "saved_stop_cross_events_between_peak_and_trough": crosses_between,
        "rollover_events": events.to_dict("records") if not events.empty else [],
        "note": (
            "A saved-stop cross is a counterfactual level touch while the plan-position stop was removed, "
            "not an actual fill. Equity marks are from M1 closes, not tick-level prices."
        ),
    }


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
            "Replay selected periods using saved David Paul plans and TFB signals, with USD 1,000 starting equity, "
            "a minimum-lot adaptive 1%-to-5% risk ladder, and no aggregate open-risk cap."
        )
    )
    parser.add_argument("--data-root", type=Path, default=data_root)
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
    parser.add_argument(
        "--rollover-audit",
        action="store_true",
        help="Enable forensic snapshots around --audit-date without changing trade execution rules.",
    )
    parser.add_argument(
        "--audit-date",
        default="2025-10-09",
        help="UTC date to investigate (default: 2025-10-09); only used with --rollover-audit.",
    )
    parser.add_argument(
        "--period-start",
        default=None,
        help="UTC start of this replay, inclusive; must be supplied with --period-end.",
    )
    parser.add_argument(
        "--period-end",
        default=None,
        help="UTC end of this replay, exclusive; must be supplied with --period-start.",
    )
    parser.add_argument("--no-commissions", action="store_true")
    parser.add_argument("--news-force-close-minutes-before", type=int, default=3)
    parser.add_argument("--disable-news-force-close", action="store_true")
    parser.add_argument("--disable-weekend-force-close", action="store_true")
    parser.add_argument("--spread-min-points", type=int, default=None)
    parser.add_argument("--spread-max-points", type=int, default=None)
    parser.add_argument("--spread-seed", type=int, default=SPREAD_SEED)
    parser.add_argument("--swap-long-usd-per-001-lot", type=float, default=None)
    parser.add_argument("--swap-short-usd-per-001-lot", type=float, default=None)
    parser.add_argument("--remove-stops-during-rollover", action="store_true")
    args = parser.parse_args()
    if args.news_force_close_minutes_before < 0:
        parser.error("--news-force-close-minutes-before must be non-negative.")
    if (args.spread_min_points is None) != (args.spread_max_points is None):
        parser.error("--spread-min-points and --spread-max-points must be specified together.")
    if args.spread_min_points is not None and (
        args.spread_min_points <= 0 or args.spread_max_points < args.spread_min_points
    ):
        parser.error("Spread bounds must be positive and maximum must be >= minimum.")
    if (args.swap_long_usd_per_001_lot is None) != (
        args.swap_short_usd_per_001_lot is None
    ):
        parser.error("Both long and short USD swap rates must be supplied together.")
    if (args.period_start is None) != (args.period_end is None):
        parser.error("--period-start and --period-end must be specified together.")
    if args.period_start is not None:
        try:
            period_start = pd.Timestamp(args.period_start)
            period_end = pd.Timestamp(args.period_end)
        except (TypeError, ValueError) as exc:
            parser.error(f"Invalid period bounds: {exc}")
        period_start = (
            period_start.tz_localize("UTC")
            if period_start.tzinfo is None
            else period_start.tz_convert("UTC")
        )
        period_end = (
            period_end.tz_localize("UTC")
            if period_end.tzinfo is None
            else period_end.tz_convert("UTC")
        )
        if period_start >= period_end:
            parser.error("--period-start must be earlier than --period-end.")
        if period_start < DEFAULT_START or period_end > DEFAULT_END:
            parser.error(
                f"Period must stay within {DEFAULT_START.isoformat()} to {DEFAULT_END.isoformat()}."
            )
        args.period_start = period_start
        args.period_end = period_end
    return args


def main() -> int:
    global START, END
    args = _parse_args()
    if args.period_start is not None:
        START = args.period_start
        END = args.period_end
    audit_date_utc: pd.Timestamp | None = None
    audit_window_utc: tuple[pd.Timestamp, pd.Timestamp] | None = None
    if args.rollover_audit:
        audit_date_utc = pd.Timestamp(args.audit_date)
        audit_date_utc = (
            audit_date_utc.tz_localize("UTC")
            if audit_date_utc.tzinfo is None
            else audit_date_utc.tz_convert("UTC")
        ).normalize()
        audit_window_utc = (
            audit_date_utc - pd.Timedelta(days=1),
            audit_date_utc + pd.Timedelta(days=2),
        )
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

    scenario_tags = []
    if args.period_start is not None:
        scenario_tags.append(f"p{START:%Y%m%d}_{END:%Y%m%d}")
    if args.no_commissions:
        scenario_tags.append("nocomm")
    if args.disable_news_force_close:
        scenario_tags.append("nonewsfc")
    if args.disable_weekend_force_close:
        scenario_tags.append("noweekendfc")
    if args.news_force_close_minutes_before != 3:
        scenario_tags.append(f"newsfc{args.news_force_close_minutes_before}")
    if args.spread_min_points is not None:
        scenario_tags.append(f"spr{args.spread_min_points}_{args.spread_max_points}")
    if args.swap_long_usd_per_001_lot is not None:
        scenario_tags.append("userswap")
    if args.remove_stops_during_rollover:
        scenario_tags.append("rmrollsl")
    active_experiment_id = EXPERIMENT_ID + (
        "_" + "_".join(scenario_tags) if scenario_tags else ""
    )
    output_name_prefix = (
        "dp_tfb1k_" + "_".join(scenario_tags)
        if scenario_tags
        else active_experiment_id
    )
    out_root = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else ROOT
        / "outputs"
        / f"{output_name_prefix}_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}"
    )
    if out_root.exists():
        raise FileExistsError(
            f"Output directory already exists: {out_root}. Choose another --output-dir; "
            "this runner never overwrites a previous experiment."
        )
    out_root.mkdir(parents=True, exist_ok=False)

    print("Loading saved annual DP plans; retaining only DP rows.", flush=True)
    saved_plans = pd.read_parquet(saved_plans_path)
    dp_plans = select_david_paul_plans(saved_plans, start=START, end=END)
    dp_counts = {
        label: int(
            (dp_plans["entry_time"].ge(start) & dp_plans["entry_time"].lt(end)).sum()
        )
        for label, start, end in yearly_windows()
    }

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
    if args.spread_min_points is None:
        spread_model = "standard-12-14"
        m1["spread"] = engine.standard_account_spread_points(m1["timestamp"])
    else:
        spread_model = (
            f"seeded-uniform-{args.spread_min_points}-{args.spread_max_points}"
            f"-seed-{args.spread_seed}"
        )
        m1["spread"] = deterministic_spread_points(
            m1["timestamp"],
            minimum=args.spread_min_points,
            maximum=args.spread_max_points,
            seed=args.spread_seed,
        )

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
    execution_config = build_execution_config(
        news_exit_pre_minutes=args.news_force_close_minutes_before,
        force_close_on_high_impact_news=not args.disable_news_force_close,
        force_close_on_weekend=not args.disable_weekend_force_close,
        commission_rate_override=0.0 if args.no_commissions else None,
        swap_long_usd_per_001_lot=args.swap_long_usd_per_001_lot,
        swap_short_usd_per_001_lot=args.swap_short_usd_per_001_lot,
        remove_stops_during_rollover=args.remove_stops_during_rollover,
    )

    print("Running M1 portfolio replay using the saved DP plans and saved TFB signals.", flush=True)
    equity, trades, replay_result = engine.run_shared_replay(
        dp_plans,
        tfb_signals,
        m1=m1,
        h4_atr=h4_atr,
        news_events=news,
        config=execution_config,
        strategies=set(STRATEGIES),
        audit_window_utc=audit_window_utc,
    )
    rollover_audit = replay_result.pop("_rollover_audit", None)
    swap_audit = replay_result.pop("_swap_audit", [])
    closed_trades = trades.loc[trades["status"].astype(str).eq("closed")]
    exit_reason_counts = {
        str(reason): int(count)
        for reason, count in closed_trades["resolution"].fillna("unknown").value_counts().items()
    }
    portfolio_metrics = engine._max_metrics(equity, trades, INITIAL_CAPITAL)
    engine._flatten_skips(portfolio_metrics)
    portfolio_metrics.update(
        {
            "initial_capital": INITIAL_CAPITAL,
            "risk_fraction_per_trade": RISK_FRACTION,
            "risk_tiers": list(RISK_TIERS),
            "risk_policy": "minimum_lot_adaptive_risk_ladder",
            "aggregate_open_risk_cap_fraction": None,
            "breakout_max_concurrent_positions": BREAKOUT_MAX_POSITIONS,
            "strategies_in_test": list(STRATEGIES),
            "swap_enabled": True,
            "swap_long_points": execution_config.swap_long_points,
            "swap_short_points": execution_config.swap_short_points,
            "swap_total_pnl_usd": replay_result.get("swap_total_pnl_usd", 0.0),
            "swap_total_charged_usd": replay_result.get("swap_total_charged_usd", 0.0),
            "swap_total_credited_usd": replay_result.get("swap_total_credited_usd", 0.0),
            "swap_position_charge_count": replay_result.get("swap_position_charge_count", 0),
        }
    )

    strategy_metrics = _strategy_rows(trades)
    monthly_rows = engine._monthly_rows(
        trades,
        config_id=active_experiment_id,
        run_type="combined",
        strategy="combined",
    )
    for strategy in STRATEGIES:
        monthly_rows.extend(
            engine._monthly_rows(
                trades.loc[trades["strategy"].astype(str).eq(strategy)].copy(),
                config_id=active_experiment_id,
                run_type="combined_contribution",
                strategy=strategy,
            )
        )
    yearly_metrics = _yearly_rows(trades)
    daily_drawdowns = build_daily_drawdown_analysis(equity, initial_capital=INITIAL_CAPITAL)
    daily_drawdown_summary = summarize_daily_drawdowns(daily_drawdowns)
    daily_balance_equity = build_daily_balance_equity_summary(
        equity, initial_capital=INITIAL_CAPITAL
    )
    monthly_account_rows = build_monthly_account_performance(
        equity, trades, daily_drawdowns, initial_capital=INITIAL_CAPITAL
    )
    rollover_audit_summary: dict[str, Any] | None = None
    if args.rollover_audit:
        if rollover_audit is None or audit_window_utc is None or audit_date_utc is None:
            raise RuntimeError("Rollover forensic audit requested but no audit snapshots were returned.")
        rollover_audit_summary = build_rollover_audit_summary(
            rollover_audit,
            daily_drawdowns,
            trades,
            target_date_utc=str(audit_date_utc.date()),
        )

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
    engine._atomic_csv(out_root / "daily_drawdown_analysis.csv", daily_drawdowns)
    engine._atomic_csv(out_root / "daily_balance_equity_summary.csv", daily_balance_equity)
    engine._atomic_csv(out_root / "monthly_account_performance.csv", monthly_account_rows)
    engine._atomic_csv(out_root / "swap_rollover_audit.csv", pd.DataFrame(swap_audit))
    if rollover_audit is not None and rollover_audit_summary is not None and audit_window_utc is not None:
        audit_bars_frame = pd.DataFrame(rollover_audit.get("bars", []))
        audit_positions_frame = pd.DataFrame(rollover_audit.get("positions", []))
        audit_events_frame = pd.DataFrame(rollover_audit.get("events", []))
        engine._atomic_csv(out_root / "rollover_audit_bars.csv", audit_bars_frame)
        engine._atomic_csv(out_root / "rollover_audit_positions.csv", audit_positions_frame)
        engine._atomic_csv(out_root / "rollover_audit_events.csv", audit_events_frame)

        audit_start, audit_end = audit_window_utc
        entry_times = pd.to_datetime(trades.get("entry_time"), utc=True, errors="coerce")
        exit_times = pd.to_datetime(trades.get("exit_time"), utc=True, errors="coerce")
        audited_ids = set(audit_positions_frame["setup_id"].astype(str)) if not audit_positions_frame.empty else set()
        time_mask = (
            (entry_times.ge(audit_start) & entry_times.lt(audit_end))
            | (exit_times.ge(audit_start) & exit_times.lt(audit_end))
        )
        audit_trades = trades.loc[
            trades["setup_id"].astype(str).isin(audited_ids) | time_mask
        ].copy()
        engine._atomic_csv(out_root / "rollover_audit_trades.csv", audit_trades)

        peak_iso = rollover_audit_summary["peak_timestamp_utc"]
        trough_iso = rollover_audit_summary["trough_timestamp_utc"]
        peak_rows = audit_positions_frame.loc[
            pd.to_datetime(audit_positions_frame["timestamp_utc"], utc=True, errors="coerce").eq(pd.Timestamp(peak_iso))
        ].copy() if not audit_positions_frame.empty else pd.DataFrame()
        trough_rows = audit_positions_frame.loc[
            pd.to_datetime(audit_positions_frame["timestamp_utc"], utc=True, errors="coerce").eq(pd.Timestamp(trough_iso))
        ].copy() if not audit_positions_frame.empty else pd.DataFrame()
        if not peak_rows.empty:
            peak_rows["equity_point"] = "daily_peak"
        if not trough_rows.empty:
            trough_rows["equity_point"] = "daily_trough"
        engine._atomic_csv(
            out_root / "rollover_audit_peak_trough_positions.csv",
            pd.concat([peak_rows, trough_rows], ignore_index=True, sort=False),
        )
        engine._atomic_json(out_root / "rollover_audit_summary.json", rollover_audit_summary)

    input_paths = {
        "saved_pa_dp_plan_source": saved_plans_path,
        "saved_tfb_signal_source": tfb_signals_path,
        "m1": m1_path,
        "h4": h4_path,
        "news_2024_2025": early_news_path,
        "news_2025_2026": current_news_path,
    }
    code_paths = (
        Path(__file__),
        ROOT / "scripts" / "combined_pa_no_h1_rejection_dp_tfb_experiment.py",
        ROOT / "src" / "trading_system" / "backtesting" / "portfolio.py",
        ROOT / "src" / "trading_system" / "strategy_v33" / "trend_following_breakout.py",
        ROOT / "src" / "trading_system" / "fundamental" / "replay.py",
    )
    manifest: dict[str, Any] = {
        "experiment_id": active_experiment_id,
        "status": "completed",
        "period": {"start_inclusive": START.isoformat(), "end_exclusive": END.isoformat()},
        "annual_slices": [
            {
                "label": label,
                "start_inclusive": start.isoformat(),
                "end_exclusive": end.isoformat(),
                "dp_plan_count": dp_counts[label],
                "tfb_signal_count": tfb_counts[label],
                "account_resets": False,
            }
            for label, start, end in yearly_windows()
        ],
        "configuration": {
            "symbol": "XAUUSD",
            "initial_capital": INITIAL_CAPITAL,
            "risk_fraction_per_trade": RISK_FRACTION,
            "risk_tiers": list(RISK_TIERS),
            "risk_policy": "minimum_lot_adaptive_risk_ladder",
            "aggregate_open_risk_cap": None,
            "breakout_max_concurrent_positions": BREAKOUT_MAX_POSITIONS,
            "high_impact_news_force_close": execution_config.force_close_on_high_impact_news,
            "high_impact_news_force_close_minutes_before": (
                execution_config.news_exit_pre_minutes
                if execution_config.force_close_on_high_impact_news
                else None
            ),
            "high_impact_news_entry_lock_minutes_before": execution_config.pre_news_minutes,
            "high_impact_news_entry_lock_minutes_after": execution_config.post_news_minutes,
            "weekend_force_close": execution_config.force_close_on_weekend,
            "weekend_entry_and_session_restrictions": True,
            "keep_stops_during_rollover": not execution_config.remove_stops_during_rollover,
            "stop_during_rollover_policy": (
                "remove_and_restore_existing_plan_stops"
                if execution_config.remove_stops_during_rollover
                else "keep_existing_plan_stops_active"
            ),
            "swap": {
                "enabled": True,
                "broker_company": IC_MARKETS_COMPANY,
                "server": IC_MARKETS_SERVER,
                "terminal_account_currency": IC_MARKETS_TERMINAL_ACCOUNT_CURRENCY,
                "symbol": "XAUUSD",
                "swap_mode": "SYMBOL_SWAP_MODE_POINTS",
                "swap_mode_value": 1,
                "swap_long_points_per_lot_per_rollover": execution_config.swap_long_points,
                "swap_short_points_per_lot_per_rollover": execution_config.swap_short_points,
                "swap_long_usd_per_0_01_lot_per_rollover": (
                    execution_config.swap_long_points
                    * XAUUSD_POINT
                    * XAUUSD_CONTRACT_SIZE_OZ
                    * SWAP_POSITION_UNIT_LOTS
                ),
                "swap_short_usd_per_0_01_lot_per_rollover": (
                    execution_config.swap_short_points
                    * XAUUSD_POINT
                    * XAUUSD_CONTRACT_SIZE_OZ
                    * SWAP_POSITION_UNIT_LOTS
                ),
                "rollover_timezone": IC_MARKETS_SWAP_ROLLOVER_TIMEZONE,
                "rollover_local_time": "17:00 America/New_York, equivalent to 00:00 IC Markets server time",
                "triple_swap_weekday": "Wednesday",
                "triple_swap_multiplier": 3,
                "point_value_usd_per_lot": IC_MARKETS_SWAP_POINT_VALUE_USD_PER_LOT,
                "point_value_basis": "100 oz contract x 0.01 point = USD 1 per point per lot in this USD-denominated replay",
                "rate_source": (
                    "user-provided USD rates per 0.01 lot"
                    if args.swap_long_usd_per_001_lot is not None
                    else "current XAUUSD symbol properties read from user's connected MT5 terminal"
                ),
                "rates_held_constant_over_full_period": True,
                "historical_rate_limitation": (
                    "Historical daily swap rates were not available; the configured rates are held constant across "
                    f"{START.date()} to {END.date()}."
                ),
                "holiday_adjustments_modeled": False,
                "holiday_limitation": "Broker-specific holiday rollovers or non-standard swap multipliers are not reconstructed from historical specifications.",
                "currency_limitation": "Live MT5 account currency is EUR, while this experiment's capital/PnL is USD. Swap points are converted to the symbol's USD profit currency; this is not a full EUR-account equity simulation.",
            },
            "strategies_in_test": list(STRATEGIES),
            "price_action_included": False,
            "trendline_break_included": False,
            "spread_model": spread_model,
            "spread_min_points": (
                args.spread_min_points if args.spread_min_points is not None else 12
            ),
            "spread_max_points": (
                args.spread_max_points if args.spread_max_points is not None else 14
            ),
            "spread_seed": args.spread_seed if args.spread_min_points is not None else None,
            "entry_slippage_price": ENTRY_SLIPPAGE_PRICE,
            "commission_rate_override": (
                0.0 if args.no_commissions else None
            ),
            "commission_schedule": (
                "disabled" if args.no_commissions else "existing historical portfolio schedule"
            ),
            "sizing_basis": "marked equity immediately before each entry; choose the lowest executable tier from 1.0%, 1.5%, ..., 5.0%; skip if 0.01 lot is not executable at 5.0%",
            "annual_metrics_basis": (
                "closed trades grouped by exit_time; one continuous account within this independent replay"
            ),
        },
        "data_coverage": data_coverage,
        "input_counts": {
            "saved_plan_source_rows": int(len(saved_plans)),
            "david_paul_plans_used": int(len(dp_plans)),
            "non_dp_plan_rows_excluded": int(len(saved_plans) - len(dp_plans)),
            "david_paul_plan_counts_by_year": dp_counts,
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
        "daily_drawdown_summary": daily_drawdown_summary,
        "monthly_account_performance_rows": int(len(monthly_account_rows)),
        "rollover_forensic_audit": rollover_audit_summary,
        "swap_accounting": {
            "enabled": True,
            "swap_long_points_per_lot_per_rollover": IC_MARKETS_SWAP_LONG_POINTS,
            "swap_short_points_per_lot_per_rollover": IC_MARKETS_SWAP_SHORT_POINTS,
            "total_net_swap_pnl_usd": replay_result.get("swap_total_pnl_usd", 0.0),
            "total_negative_swap_charges_usd": replay_result.get("swap_total_charged_usd", 0.0),
            "total_positive_swap_credits_usd": replay_result.get("swap_total_credited_usd", 0.0),
            "position_rollover_charge_count": replay_result.get("swap_position_charge_count", 0),
            "audit_rows": len(swap_audit),
        },
        "outputs": [
            "equity_curve_m1.csv",
            "trade_log.csv",
            "trade_log_dp.csv",
            "trade_log_tfb.csv",
            "strategy_metrics.csv",
            "monthly_performance.csv",
            "monthly_account_performance.csv",
            "daily_drawdown_analysis.csv",
            "daily_balance_equity_summary.csv",
            "yearly_performance.csv",
            "swap_rollover_audit.csv",
            "report.md",
            "run_manifest.json",
        ],
    }
    if rollover_audit_summary is not None:
        manifest["outputs"].extend([
            "rollover_audit_bars.csv",
            "rollover_audit_positions.csv",
            "rollover_audit_events.csv",
            "rollover_audit_trades.csv",
            "rollover_audit_peak_trough_positions.csv",
            "rollover_audit_summary.json",
        ])
    engine._atomic_json(out_root / "run_manifest.json", manifest)

    report = [
        f"# {'Two-year' if START == DEFAULT_START and END == DEFAULT_END else 'Independent-period'} DP + TFB portfolio experiment ($1,000 capital; adaptive minimum-lot risk 1%-5%; no aggregate open-risk cap)",
        "",
        f"- Period: {START.isoformat()} to {END.isoformat()} (end exclusive).",
        f"- Initial capital: USD {INITIAL_CAPITAL:,.2f}.",
        "- Risk policy: start at 1.0%; if the 0.01-lot minimum is not executable within that risk budget, try 1.5%, 2.0%, 2.5%, 3.0%, 3.5%, 4.0%, 4.5%, then 5.0%; skip the setup if it still cannot support 0.01 lot.",
        "- Aggregate open-risk limit: disabled; multiple open positions are not blocked by a portfolio-wide risk cap.",
        (
            "- Rollover policy: existing plan SL is removed and restored across rollover; "
            "TFB trailing stops remain active."
            if execution_config.remove_stops_during_rollover
            else "- Rollover policy: existing plan SL remains active during rollover; TFB trailing stops remain active."
        ),
        f"- Costs and execution: commissions {'disabled' if args.no_commissions else 'use the historical schedule'}; spread {spread_model}; slippage {ENTRY_SLIPPAGE_PRICE:.2f}.",
        (
            f"- High-impact news: force-close {execution_config.news_exit_pre_minutes} minutes before; "
            f"entries locked {execution_config.pre_news_minutes} minutes before and "
            f"{execution_config.post_news_minutes} minutes after."
            if execution_config.force_close_on_high_impact_news
            else (
                "- High-impact news: force-close disabled; entries remain locked "
                f"{execution_config.pre_news_minutes} minutes before and "
                f"{execution_config.post_news_minutes} minutes after."
            )
        ),
        (
            "- Weekend force-close enabled."
            if execution_config.force_close_on_weekend
            else "- Weekend force-close disabled; normal weekend and session entry restrictions remain."
        ),
        "- TFB concurrent-position cap: none, matching the prior saved DP + TFB replay.",
        "- Strategies: David Paul Reverse Divergence + Trend Following Breakout only.",
        "- PA and Trendline Break trades are excluded from the measured portfolio.",
        "- Reuses the previously saved DP plans and TFB signal file; does not rerun M5 causal signal generation.",
        (
            "- The account runs continuously across both annual slices; capital is not reset at the year boundary."
            if START == DEFAULT_START and END == DEFAULT_END
            else "- This replay starts independently with USD 1,000 at the beginning of the selected period."
        ),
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
        f"| Net swap P/L | USD {replay_result.get('swap_total_pnl_usd', 0.0):,.2f} |",
        f"| Negative swap charges | USD {replay_result.get('swap_total_charged_usd', 0.0):,.2f} |",
        f"| Positive swap credits | USD {replay_result.get('swap_total_credited_usd', 0.0):,.2f} |",
        f"| Position-rollover charges | {replay_result.get('swap_position_charge_count', 0):,} |",
        f"| Skipped by aggregate risk cap | {portfolio_metrics.get('skips_risk_cap', 0):,} |",
        f"| Skipped because minimum lot exceeds the 5% risk ceiling | {portfolio_metrics.get('skips_minimum_lot', 0):,} |",
        "",
        "## Closed-trade exit reasons",
        "",
        "| Exit reason | Closed trades |",
        "|---|---:|",
        *[
            f"| {reason} | {count:,} |"
            for reason, count in sorted(exit_reason_counts.items())
        ],
        "",
        "",
    ]
    report.extend(
        [
            "",
            "## Daily drawdown check (5% threshold)",
            "",
            f"- Any UTC day reached 5% daily drawdown: {'YES' if daily_drawdown_summary['any_day_hit_5pct'] else 'NO'}.",
            f"- Days at or beyond 5% from day-opening reference equity: {daily_drawdown_summary['days_at_or_beyond_threshold_by_day_start_loss']}.",
            f"- Days at or beyond 5% intraday peak-to-trough: {daily_drawdown_summary['days_at_or_beyond_threshold_by_intraday_peak_to_trough']}.",
            f"- Worst loss from day-opening reference: {daily_drawdown_summary['worst_daily_loss_from_start_pct']:.2%} on {daily_drawdown_summary['worst_daily_loss_date_utc']} (USD {daily_drawdown_summary['worst_daily_loss_from_start_dollars']:,.2f}).",
            f"- Worst intraday peak-to-trough: {daily_drawdown_summary['worst_intraday_peak_to_trough_pct']:.2%} on {daily_drawdown_summary['worst_intraday_peak_to_trough_date_utc']} (USD {daily_drawdown_summary['worst_intraday_peak_to_trough_dollars']:,.2f}).",
            "- Basis: UTC calendar day, M1-close-marked equity. These are close-sampled estimates, not tick-level/intraminute worst-case equity.",
            "",
            "## Month-by-month account performance",
            "",
            "| Month | Closed trades | Realized P/L | Marked equity change | Marked return | Month max DD | Worst daily loss | Worst intraday DD | Days reaching 5% |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for month_row in monthly_account_rows.to_dict("records"):
        daily_loss_value = month_row["worst_daily_loss_from_start_pct"]
        intraday_dd_value = month_row["worst_intraday_peak_to_trough_pct"]
        monthly_return_value = month_row["marked_equity_return_pct"]
        monthly_return_text = f"{monthly_return_value:.2%}" if monthly_return_value is not None else "n/a"
        daily_loss_text = f"{daily_loss_value:.2%}" if daily_loss_value is not None else "n/a"
        intraday_dd_text = f"{intraday_dd_value:.2%}" if intraday_dd_value is not None else "n/a"
        report.append(
            f"| {month_row['month']} | {month_row['closed_trades']:,} | "
            f"USD {month_row['realized_closed_trade_net_pnl']:,.2f} | "
            f"USD {month_row['marked_equity_change_dollars']:,.2f} | "
            f"{monthly_return_text} | "
            f"{month_row['monthly_max_drawdown_pct']:.2%} | "
            f"{daily_loss_text} | "
            f"{intraday_dd_text} | "
            f"{month_row['days_with_5pct_daily_drawdown']} |"
        )
    report.extend(["", "## Strategy contribution", "", "| Strategy | Closed trades | Net P/L | Win rate | Profit factor | Expectancy (R) |", "|---|---:|---:|---:|---:|---:|"])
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
            (
                "See yearly_performance.csv. These are exit-time attribution slices of one continuous account."
                if START == DEFAULT_START and END == DEFAULT_END
                else "See yearly_performance.csv for the selected independent period."
            ),
            "",
            "## Notes",
            "",
            "- The saved plan source contains PA and DP plans; this run filters and passes DP plans only.",
            "- TFB signals are loaded from the exact saved signal file listed in the manifest. Only H4 ATR values needed for trailing-stop management are recalculated from H4 bars.",
            "- Both news datasets from the previous continuous replay are merged and overlapping events are deduplicated before normalization.",
            f"- Commissions are {'disabled' if args.no_commissions else 'charged by the historical schedule'}; scheduled-news locks and T-{execution_config.news_exit_pre_minutes} exits, session restrictions, weekend exits, slippage, and minimum-lot constraints are retained.",
            "- No aggregate open-risk cap is applied. Risk-tier escalation is only used when the 0.01-lot minimum cannot be executed at the next-lower tier.",
            "- daily_balance_equity_summary.csv reports Europe/Skopje local-day opening balance/equity, closing balance/equity, and M1-close marked changes; partial period days are flagged.",
            f"- Swap is enabled at {execution_config.swap_long_points:g} long and {execution_config.swap_short_points:g} short points per lot per rollover (USD {execution_config.swap_long_points * XAUUSD_POINT * XAUUSD_CONTRACT_SIZE_OZ * SWAP_POSITION_UNIT_LOTS:.5f}/USD {execution_config.swap_short_points * XAUUSD_POINT * XAUUSD_CONTRACT_SIZE_OZ * SWAP_POSITION_UNIT_LOTS:.5f} per 0.01 lot); Wednesday is charged triple.",
            "- Rollover is modeled at 17:00 America/New_York, with DST-aware timestamps; swaps are charged only to positions remaining open after the final pre-rollover M1 bar is processed.",
            "- Swap rates are held constant over the historical period; historical daily rates and holiday-specific adjustments are not reconstructed.",
            "- The replay is USD-denominated and does not model conversion to the connected terminal's EUR account currency.",
            "- Broker margin/stop-out is not modeled by the reused research engine.",
            "",
            f"Output directory: {out_root.resolve()}",
            "",
        ]
    )
    (out_root / "report.md").write_text("\n".join(report), encoding="utf-8")

    period_label = (
        "TWO-YEAR"
        if START == DEFAULT_START and END == DEFAULT_END
        else "INDEPENDENT-PERIOD"
    )
    print(
        f"\n=== {period_label} DP + TFB RESULTS "
        "($1,000 CAPITAL; ADAPTIVE 1%-5% RISK LADDER; NO OPEN-RISK CAP) ==="
    )
    print(f"PERIOD={START.isoformat()} -> {END.isoformat()} (end-exclusive)")
    print(f"INITIAL_CAPITAL=USD {INITIAL_CAPITAL:,.2f}")
    print(f"RISK_TIERS={[round(tier * 100, 2) for tier in RISK_TIERS]}; AGGREGATE_OPEN_RISK_CAP=None; TFB_CONCURRENT_POSITION_CAP=None")
    print(
        "ROLLOVER_SL_POLICY="
        + ("REMOVE_AND_RESTORE" if execution_config.remove_stops_during_rollover else "KEEP_ACTIVE")
    )
    print(
        f"XAUUSD_SWAP=LONG:{execution_config.swap_long_points}pt, "
        f"SHORT:{execution_config.swap_short_points}pt, MODE=POINTS, "
        f"ROLLOVER=17:00 America/New_York, TRIPLE=Wednesday, "
        f"TOTAL_SWAP_PNL_USD={replay_result.get('swap_total_pnl_usd', 0.0):.2f}, "
        f"CHARGED_USD={replay_result.get('swap_total_charged_usd', 0.0):.2f}, "
        f"CREDITED_USD={replay_result.get('swap_total_credited_usd', 0.0):.2f}, "
        f"POSITION_CHARGES={replay_result.get('swap_position_charge_count', 0)}"
    )
    print(f"SWAP_AUDIT_CSV={out_root / 'swap_rollover_audit.csv'}")
    print(f"EXIT_REASON_COUNTS={exit_reason_counts}")
    print(
        "SKIPPED_MINIMUM_LOT="
        f"{portfolio_metrics.get('skips_minimum_lot', 0):,}; "
        f"SKIPPED_OPEN_RISK_CAP={portfolio_metrics.get('skips_risk_cap', 0):,}"
    )
    print(f"DP_PLANS={len(dp_plans):,}; SAVED_TFB_SIGNALS={len(tfb_signals):,}; NEWS_ROWS={len(news):,}")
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
    print("\n=== DAILY DRAWDOWN CHECK (UTC, M1-CLOSE MARKED EQUITY) ===")
    print(
        f"ANY_DAY_HIT_5PCT={daily_drawdown_summary['any_day_hit_5pct']}; "
        f"FIRST_HIT={daily_drawdown_summary['first_day_hit_5pct']}; "
        f"DAYS_AT_OR_BEYOND_5PCT={daily_drawdown_summary['days_at_or_beyond_threshold_by_either_measure']}"
    )
    print(
        f"WORST_DAILY_LOSS_FROM_DAY_START={daily_drawdown_summary['worst_daily_loss_from_start_pct']:.2%} "
        f"on {daily_drawdown_summary['worst_daily_loss_date_utc']} "
        f"(USD {daily_drawdown_summary['worst_daily_loss_from_start_dollars']:,.2f})"
    )
    print(
        f"WORST_INTRADAY_PEAK_TO_TROUGH={daily_drawdown_summary['worst_intraday_peak_to_trough_pct']:.2%} "
        f"on {daily_drawdown_summary['worst_intraday_peak_to_trough_date_utc']} "
        f"(USD {daily_drawdown_summary['worst_intraday_peak_to_trough_dollars']:,.2f})"
    )
    print("\n=== MONTH-BY-MONTH PERFORMANCE ===")
    print("MONTH | TRADES | REALIZED_PNL | EQUITY_CHANGE | EQUITY_RETURN | MONTH_MAX_DD | WORST_DAILY_LOSS | WORST_INTRADAY_DD | DAYS_5PCT")
    for _, month_row in monthly_account_rows.iterrows():
        daily_loss_value = month_row["worst_daily_loss_from_start_pct"]
        intraday_dd_value = month_row["worst_intraday_peak_to_trough_pct"]
        monthly_return_value = month_row["marked_equity_return_pct"]
        monthly_return_text = f"{monthly_return_value:.2%}" if monthly_return_value is not None else "n/a"
        daily_loss_text = f"{daily_loss_value:.2%}" if daily_loss_value is not None else "n/a"
        intraday_dd_text = f"{intraday_dd_value:.2%}" if intraday_dd_value is not None else "n/a"
        print(
            f"{month_row['month']} | {month_row['closed_trades']} | "
            f"{month_row['realized_closed_trade_net_pnl']:.2f} | "
            f"{month_row['marked_equity_change_dollars']:.2f} | "
            f"{monthly_return_text} | "
            f"{month_row['monthly_max_drawdown_pct']:.2%} | "
            f"{daily_loss_text} | "
            f"{intraday_dd_text} | "
            f"{month_row['days_with_5pct_daily_drawdown']}"
        )
    print(f"DAILY_DRAWDOWN_CSV={out_root / 'daily_drawdown_analysis.csv'}")
    print(f"DAILY_BALANCE_EQUITY_CSV={out_root / 'daily_balance_equity_summary.csv'}")
    print(f"MONTHLY_ACCOUNT_CSV={out_root / 'monthly_account_performance.csv'}")
    if rollover_audit_summary is not None:
        print("\n=== ROLLOVER FORENSIC AUDIT ===")
        print(
            f"TARGET_DATE_UTC={rollover_audit_summary['target_date_utc']}; "
            f"PEAK={rollover_audit_summary['peak_timestamp_utc']} ({rollover_audit_summary['peak_equity']:.2f}); "
            f"TROUGH={rollover_audit_summary['trough_timestamp_utc']} ({rollover_audit_summary['trough_equity']:.2f}); "
            f"DD={rollover_audit_summary['daily_intraday_peak_to_trough_pct']:.2%}"
        )
        print(
            f"PEAK_LOCAL={rollover_audit_summary['peak_timestamp_sk']}; "
            f"TROUGH_LOCAL={rollover_audit_summary['trough_timestamp_sk']}; "
            f"ROLLOVER_OVERLAPS_PEAK_TO_TROUGH={rollover_audit_summary['rollover_overlaps_peak_to_trough_window']}"
        )
        print(
            f"OPEN_POSITIONS_PEAK={rollover_audit_summary['peak_open_position_count']}; "
            f"OPEN_POSITIONS_TROUGH={rollover_audit_summary['trough_open_position_count']}; "
            f"BALANCE_CHANGE={rollover_audit_summary['balance_change_peak_to_trough']}; "
            f"FLOATING_PNL_CHANGE={rollover_audit_summary['floating_pnl_change_peak_to_trough']}"
        )
        print(
            f"STOP_CROSSES_WHILE_REMOVED={rollover_audit_summary['saved_stop_cross_event_count_in_audit_window']}; "
            f"STOP_CROSSES_BETWEEN_PEAK_TROUGH={rollover_audit_summary['saved_stop_cross_count_between_peak_and_trough']}"
        )
        print(
            f"PEAK_POSITION_FLOATING_PNL={rollover_audit_summary['peak_open_positions_floating_pnl_total']:.2f}; "
            f"TROUGH_POSITION_FLOATING_PNL={rollover_audit_summary['trough_open_positions_floating_pnl_total']:.2f}"
        )
        for event in rollover_audit_summary["saved_stop_cross_events_between_peak_and_trough"][:10]:
            print(
                f"STOP_TOUCH_DURING_ROLLOVER: {event['timestamp_sk']} "
                f"{event['strategy']} {event['direction']} setup={event['setup_id']} "
                f"saved_SL={event['stop_before_rollover']:.2f} "
                f"M1_OHLC={event['m1_open']:.2f}/{event['m1_high']:.2f}/"
                f"{event['m1_low']:.2f}/{event['m1_close']:.2f}"
            )
        for move in rollover_audit_summary["positions_with_largest_peak_to_trough_floating_pnl_drops"][:10]:
            print(
                f"POSITION_PNL_MOVE: {move['strategy']} {move['direction']} "
                f"setup={move['setup_id']} delta={move['floating_pnl_delta']:.2f} "
                f"peak={move['floating_pnl_at_peak']} trough={move['floating_pnl_at_trough']} "
                f"SL_removed_at_trough={move['stop_removed_at_trough']}"
            )
        for closed_trade in rollover_audit_summary["closed_trades_between_peak_and_trough"][:10]:
            print(
                f"TRADE_EXIT_BETWEEN_PEAK_TROUGH: {closed_trade['strategy']} "
                f"setup={closed_trade['setup_id']} exit={closed_trade['exit_time_utc']} "
                f"reason={closed_trade['exit_reason']} pnl={closed_trade['pnl']}"
            )
        print(f"ROLLOVER_AUDIT_SUMMARY={out_root / 'rollover_audit_summary.json'}")
        print(f"ROLLOVER_AUDIT_EVENTS={out_root / 'rollover_audit_events.csv'}")
        print(f"ROLLOVER_AUDIT_POSITIONS={out_root / 'rollover_audit_peak_trough_positions.csv'}")
        print(f"ROLLOVER_AUDIT_TRADES={out_root / 'rollover_audit_trades.csv'}")
    print(f"OUTPUT_DIR={out_root.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
