from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import pandas as pd

from trading_system.backtesting.portfolio import (
    PortfolioBacktestConfig,
    simulate_portfolio_backtest,
)
from trading_system.fundamental.replay import (
    prepare_daily_context,
    prepare_news_events,
    setup_reading_allowed,
    snapshot_at,
)
from trading_system.live_mt5.features import build_live_feature_layers
from trading_system.live_mt5.market_data import MarketDataConfig
from trading_system.strategy_v33.orchestrator import StrategyOrchestratorV33


PRODUCTION = (
    "price_action",
    "trendline_break",
    "david_paul_reverse_divergence",
)

LIVE_COUNTS = MarketDataConfig().resolved_counts()

TF_MINUTES = {
    "M5": 5,
    "M15": 15,
    "H1": 60,
    "H4": 240,
    "D1": 1440,
}


def _load_frames(input_dir: Path) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for tf in ("M1", "M5", "M15", "H1", "H4", "D1"):
        path = input_dir / f"XAUUSD_{tf}.parquet"
        if not path.exists():
            raise SystemExit(f"Missing required historical MT5 frame: {path}")
        frame = pd.read_parquet(path).copy()
        if "timestamp" not in frame.columns:
            raise SystemExit(f"Missing timestamp column in {path}")
        frame["timestamp"] = pd.to_datetime(
            frame["timestamp"], utc=True, errors="raise"
        )
        frame = (
            frame.sort_values("timestamp")
            .drop_duplicates("timestamp", keep="last")
            .reset_index(drop=True)
        )
        frames[tf] = frame
        print(
            f"LOAD_{tf}: rows={len(frame):,} "
            f"range={frame['timestamp'].min()}->{frame['timestamp'].max()}"
        )
    return frames


def _causal_closed_window(
    frame: pd.DataFrame,
    *,
    observation_time: pd.Timestamp,
    timeframe: str,
    max_bars: int,
) -> pd.DataFrame:
    if frame.empty:
        return frame.iloc[0:0].copy()
    duration = pd.Timedelta(minutes=TF_MINUTES[timeframe])
    cutoff = observation_time - duration
    idx = frame["timestamp"].searchsorted(cutoff, side="right")
    start = max(0, int(idx) - int(max_bars))
    # Feature/strategy helpers use positional .iloc access. Reset the sliced
    # window index so reusing already-normalized frames is safe.
    return frame.iloc[start:int(idx)].reset_index(drop=True)


def _production_plans_at_cycle(
    frames: dict[str, pd.DataFrame],
    observation_time: pd.Timestamp,
    *,
    risk_fraction: float,
) -> list:
    windows = {
        tf: _causal_closed_window(
            frames[tf],
            observation_time=observation_time,
            timeframe=tf,
            max_bars=LIVE_COUNTS[tf],
        )
        for tf in ("D1", "H4", "H1", "M15", "M5")
    }
    if any(windows[tf].empty for tf in windows):
        return []

    features = build_live_feature_layers(windows)
    orchestrator = StrategyOrchestratorV33(
        risk_fraction=risk_fraction,
        default_reward_r=2.0,
    )

    plans = []
    _, pa = orchestrator.price_action(
        windows["H1"], windows["M15"], windows["M5"],
        d1=windows["D1"], h4=windows["H4"],
        pa_h1=features.get("price_action_H1"),
        pa_m15=features.get("price_action_M15"),
        pa_m5=features.get("price_action_M5"),
        trend_h1=features.get("trendlines_H1"),
        zones_h1=features.get("supply_demand_H1"),
    )
    plans.extend(pa)

    _, tl = orchestrator.trendline_break(
        windows["H1"], windows["M15"], windows["M5"],
        d1=windows["D1"], h4=windows["H4"],
        trend_h1=features.get("trendlines_H1"),
        trend_m15=features.get("trendlines_M15"),
        pa_m15=features.get("price_action_M15"),
        pa_m5=features.get("price_action_M5"),
        smc_m15=features.get("smc_M15"),
        smc_m5=features.get("smc_M5"),
        structure_m15=features.get("structure_M15"),
        structure_m5=features.get("structure_M5"),
    )
    plans.extend(tl)

    _, dp = orchestrator.david_paul(
        windows["M15"], windows["M5"],
        d1=windows["D1"], h4=windows["H4"], h1=windows["H1"],
    )
    plans.extend(dp)

    latest_m5 = windows["M5"]["timestamp"].max()
    return [
        plan
        for plan in plans
        if plan.strategy in PRODUCTION
        and pd.Timestamp(plan.entry_time) == latest_m5
    ]


def _attach_execution_and_fundamental_context(
    plans: list,
    *,
    signal_time: pd.Timestamp,
    execution_time: pd.Timestamp,
    news: pd.DataFrame,
    daily_context: pd.DataFrame,
    execution_mark_price: float | None,
) -> list[dict]:
    rows: list[dict] = []
    for plan in plans:
        signal_allowed, signal_reason = setup_reading_allowed(signal_time, news)
        execution_allowed, execution_reason = setup_reading_allowed(
            execution_time, news
        )
        if not signal_allowed or not execution_allowed:
            continue

        snap = snapshot_at(
            news,
            execution_time,
            daily_context=daily_context,
        )
        row = dict(plan.__dict__)
        row["signal_time"] = pd.Timestamp(signal_time)
        row["live_execution_time"] = pd.Timestamp(execution_time)

        # Preserve the production strategy entry model exactly. The M1 open
        # is retained only as an execution-time observation/audit field; it is
        # NOT used to replace plan.entry_price or to re-size the trade.
        row["execution_mark_price_m1_open"] = (
            float(execution_mark_price)
            if execution_mark_price is not None
            else None
        )

        # The portfolio replay uses the execution timestamp for chronological
        # processing, while the strategy-produced entry_price remains unchanged.
        row["entry_time"] = pd.Timestamp(execution_time)
        row["signal_gate_reason"] = signal_reason
        row["execution_gate_reason"] = execution_reason
        row.update(
            {
                "fundamental_available": bool(snap.available),
                "gold_bias": snap.gold_bias,
                "usd_bias": snap.usd_bias,
                "geopolitical_risk": snap.geopolitical_risk,
                "inflation_pressure": snap.inflation_pressure,
                "monetary_policy_bias": snap.monetary_policy_bias,
                "energy_pressure": snap.energy_pressure,
                "macro_confidence": float(snap.macro_confidence),
                "macro_conflict": bool(snap.macro_conflict),
                "active_high_impact_events": int(snap.active_high_impact_events),
                "news_lock_active": bool(snap.news_lock_active),
                "news_lock_reason": snap.news_lock_reason,
            }
        )
        rows.append(row)
    return rows


def _m1_open_at(frames: dict[str, pd.DataFrame], ts: pd.Timestamp) -> float | None:
    m1 = frames["M1"]
    row = m1.loc[m1["timestamp"] == ts, "open"]
    return float(row.iloc[0]) if not row.empty else None


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Final causal historical replay of the production Python V33 "
            "execution path: M5-cycle technical reconstruction, causal "
            "scheduled + breaking fundamentals, daily macro context, "
            "live execution-time alignment, and chronological M1 portfolio execution."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/processed/live_mt5_reference_period"),
    )
    parser.add_argument("--start", default="2025-09-10T00:00:00Z")
    parser.add_argument("--end", default="2026-09-10T00:00:00Z")
    parser.add_argument(
        "--news-path",
        type=Path,
        default=Path("data/processed/fundamental/news_events_true_replay.parquet"),
    )
    parser.add_argument(
        "--daily-context-path",
        type=Path,
        default=Path("data/processed/fundamental/gdelt_daily_context.parquet"),
    )
    parser.add_argument("--initial-capital", type=float, default=100_000.0)
    parser.add_argument("--risk-fraction", type=float, default=0.005)
    parser.add_argument("--max-total-open-risk", type=float, default=0.04)
    parser.add_argument(
        "--entry-slippage",
        type=float,
        default=0.02,
        help="Adverse entry slippage in XAUUSD price units; does not delay entry.",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--progress-every", type=int, default=500)
    args = parser.parse_args()

    start = pd.Timestamp(args.start)
    end = pd.Timestamp(args.end)
    if start.tzinfo is None or end.tzinfo is None:
        raise SystemExit("--start and --end must be timezone-aware.")
    start = start.tz_convert("UTC")
    end = end.tz_convert("UTC")
    if start >= end:
        raise SystemExit("--start must be before --end.")

    output_dir = args.output_dir or (
        args.input_dir
        / f"final_causal_replay_{start.strftime('%Y%m%d')}_{end.strftime('%Y%m%d')}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = _load_frames(args.input_dir)

    if not args.news_path.exists():
        raise SystemExit(
            f"Final causal news dataset missing: {args.news_path}. "
            "Run scripts/build_true_replay_fundamentals.py first."
        )
    news = prepare_news_events(pd.read_parquet(args.news_path))
    if news.empty:
        raise SystemExit(f"Final causal news dataset is empty: {args.news_path}")

    if not args.daily_context_path.exists():
        raise SystemExit(
            f"Daily context missing: {args.daily_context_path}"
        )
    daily_context = prepare_daily_context(
        pd.read_parquet(args.daily_context_path)
    )
    if daily_context.empty:
        raise SystemExit(f"Daily context is empty: {args.daily_context_path}")

    m5_labels = frames["M5"].loc[
        (frames["M5"]["timestamp"] >= start)
        & (frames["M5"]["timestamp"] < end),
        "timestamp",
    ].tolist()
    if not m5_labels:
        raise SystemExit("No M5 cycles exist in the requested period.")

    scheduled_count = int(
        news["scheduled"].fillna(False).astype(bool).sum()
    )
    breaking_count = int(
        (~news["scheduled"].fillna(False).astype(bool)).sum()
    )

    print(f"FINAL_CAUSAL_REPLAY_WINDOW={start.isoformat()}->{end.isoformat()}")
    print(
        "LIVE_WINDOW_COUNTS="
        + ";".join(f"{k}={v}" for k, v in LIVE_COUNTS.items())
    )
    print(
        f"FUNDAMENTAL_DATASET={args.news_path.resolve()} "
        f"scheduled={scheduled_count:,} breaking={breaking_count:,}"
    )
    print(f"DAILY_CONTEXT_ROWS={len(daily_context):,}")
    print(f"M5_CYCLES_TO_PROCESS={len(m5_labels):,}")

    generated_rows: list[dict] = []
    blocked_cycles = 0
    cycle_count = 0
    t_signal_start = perf_counter()

    for i, label in enumerate(m5_labels, start=1):
        signal_time = pd.Timestamp(label)
        execution_time = signal_time + pd.Timedelta(minutes=5)

        allowed, _ = setup_reading_allowed(execution_time, news)
        if not allowed:
            blocked_cycles += 1
            cycle_count += 1
            continue

        plans = _production_plans_at_cycle(
            frames,
            execution_time,
            risk_fraction=float(args.risk_fraction),
        )
        mark_price = _m1_open_at(frames, execution_time)
        generated_rows.extend(
            _attach_execution_and_fundamental_context(
                plans,
                signal_time=signal_time,
                execution_time=execution_time,
                news=news,
                daily_context=daily_context,
                execution_mark_price=mark_price,
            )
        )
        cycle_count += 1

        if i % max(1, int(args.progress_every)) == 0:
            elapsed = perf_counter() - t_signal_start
            rate = i / elapsed if elapsed > 0 else 0.0
            print(
                f"PROGRESS cycles={i:,}/{len(m5_labels):,} "
                f"plans={len(generated_rows):,} "
                f"blocked={blocked_cycles:,} "
                f"elapsed_s={elapsed:.1f} "
                f"rate_cycles_s={rate:.2f}"
            )

    signal_elapsed = perf_counter() - t_signal_start
    plans = pd.DataFrame(generated_rows)
    if plans.empty:
        raise SystemExit(
            "Final causal replay produced no production plans."
        )

    plans = (
        plans.sort_values(["entry_time", "strategy", "setup_id"])
        .drop_duplicates("setup_id", keep="last")
        .reset_index(drop=True)
    )

    # Causal invariants: plans cannot execute before the candle closes, and
    # the fundamental snapshot is taken at the same logical moment as live
    # execution. The raw signal candle timestamp remains preserved separately.
    execution_ok = plans["live_execution_time"] > plans["signal_time"]
    if not bool(execution_ok.all()):
        raise SystemExit("Causal execution invariant failed.")
    snapshot_times = pd.to_datetime(
        plans["live_execution_time"], utc=True
    )
    if snapshot_times.lt(pd.to_datetime(plans["signal_time"], utc=True)).any():
        raise SystemExit("Fundamental snapshot timestamp is not causal.")

    plans_path = output_dir / "generated_production_trade_plans.parquet"
    fundamentals_path = output_dir / "fundamental_replay_audit.parquet"
    plans.to_parquet(plans_path, index=False)

    audit_cols = [
        "setup_id", "strategy", "direction", "signal_time",
        "live_execution_time", "execution_mark_price_m1_open",
        "fundamental_available", "gold_bias",
        "usd_bias", "geopolitical_risk", "inflation_pressure",
        "monetary_policy_bias", "energy_pressure", "macro_confidence",
        "macro_conflict", "active_high_impact_events",
        "news_lock_active", "news_lock_reason",
    ]
    plans.loc[:, [c for c in audit_cols if c in plans.columns]].to_parquet(
        fundamentals_path,
        index=False,
    )

    config = PortfolioBacktestConfig(
        initial_capital=float(args.initial_capital),
        risk_fraction=float(args.risk_fraction),
        max_total_open_risk=float(args.max_total_open_risk),
        entry_slippage_price=float(args.entry_slippage),
    )

    t_portfolio = perf_counter()
    equity, trade_log, result = simulate_portfolio_backtest(
        plans,
        m1=frames["M1"],
        news_events=news,
        config=config,
    )
    portfolio_elapsed = perf_counter() - t_portfolio
    total_elapsed = perf_counter() - t_signal_start

    result = {
        **result,
        "final_causal_replay": True,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "m5_cycles": int(cycle_count),
        "blocked_cycles": int(blocked_cycles),
        "fundamental_scheduled_events": scheduled_count,
        "fundamental_breaking_events": breaking_count,
        "daily_context_rows": int(len(daily_context)),
        "entry_slippage_price": float(args.entry_slippage),
        "signal_generation_elapsed_seconds": float(signal_elapsed),
        "portfolio_execution_elapsed_seconds": float(portfolio_elapsed),
        "total_replay_elapsed_seconds": float(total_elapsed),
        "runtime_cycles_per_second": float(
            cycle_count / signal_elapsed if signal_elapsed > 0 else 0.0
        ),
    }

    equity_path = output_dir / "equity_curve.parquet"
    trade_log_path = output_dir / "trade_log.parquet"
    report_path = output_dir / "report.json"
    equity.to_parquet(equity_path, index=False)
    trade_log.to_parquet(trade_log_path, index=False)
    report_path.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print(f"STATUS={result['status']}")
    print(f"FINAL_CAUSAL_REPLAY={result['final_causal_replay']}")
    print(f"M5_CYCLES={result['m5_cycles']:,}")
    print(f"BLOCKED_CYCLES={result['blocked_cycles']:,}")
    print(f"FUNDAMENTAL_SCHEDULED={scheduled_count:,}")
    print(f"FUNDAMENTAL_BREAKING={breaking_count:,}")
    print(f"ENTRY_SLIPPAGE_PRICE={float(args.entry_slippage):.4f}")
    print(f"PRODUCTION_PLANS={result['plans_considered']:,}")
    print(f"TRADES_OPENED={result['trades_opened']:,}")
    print(f"TRADES_SKIPPED={result['trades_skipped']:,}")
    print(f"OPEN_POSITIONS_AT_END={result['open_positions_at_end']:,}")
    print(f"FINAL_BALANCE={result['final_balance']:.2f}")
    print(f"FINAL_EQUITY={result['final_equity']:.2f}")
    print(
        f"MAX_DRAWDOWN={result['max_drawdown_amount']:.2f} "
        f"({result['max_drawdown_fraction']:.4%})"
    )
    print(
        f"MAX_DAILY_DRAWDOWN={result['max_daily_drawdown_amount']:.2f} "
        f"({result['max_daily_drawdown_fraction_of_initial']:.4%})"
    )
    print(f"SIGNAL_REPLAY_TIME_S={signal_elapsed:.2f}")
    print(f"PORTFOLIO_EXECUTION_TIME_S={portfolio_elapsed:.2f}")
    print(f"TOTAL_REPLAY_TIME_S={total_elapsed:.2f}")
    print(f"SIGNAL_REPLAY_RATE_CYCLES_S={result['runtime_cycles_per_second']:.2f}")
    print(f"PLANS_FILE={plans_path.resolve()}")
    print(f"FUNDAMENTAL_AUDIT={fundamentals_path.resolve()}")
    print(f"EQUITY_CURVE={equity_path.resolve()}")
    print(f"TRADE_LOG={trade_log_path.resolve()}")
    print(f"REPORT={report_path.resolve()}")


if __name__ == "__main__":
    main()
