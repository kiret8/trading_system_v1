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
    prepare_news_events,
    setup_reading_allowed,
)
from trading_system.live_mt5.features import build_live_feature_layers
from trading_system.live_mt5.market_data import MarketDataConfig
from trading_system.strategy_v33.orchestrator import StrategyOrchestratorV33


PRODUCTION = (
    "price_action",
    "trendline_break",
    "david_paul_reverse_divergence",
)

# These are the exact rolling counts used by the live market-data adapter.
LIVE_COUNTS = MarketDataConfig().resolved_counts()

# Historical bars are timestamped at their opening time. A strategy cycle at
# observation_time may consume a bar only when that bar has fully closed.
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
    """Return only bars whose full candle was closed at observation_time."""
    if frame.empty:
        return frame.iloc[0:0].copy()

    duration = pd.Timedelta(minutes=TF_MINUTES[timeframe])
    cutoff = observation_time - duration
    idx = frame["timestamp"].searchsorted(cutoff, side="right")
    start = max(0, int(idx) - int(max_bars))
    return frame.iloc[start:int(idx)].copy()


def _production_plans_at_cycle(
    frames: dict[str, pd.DataFrame],
    observation_time: pd.Timestamp,
    *,
    risk_fraction: float,
) -> list:
    """Run the three production strategy flows using only data available now."""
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
        windows["H1"],
        windows["M15"],
        windows["M5"],
        d1=windows["D1"],
        h4=windows["H4"],
        pa_h1=features.get("price_action_H1"),
        pa_m15=features.get("price_action_M15"),
        pa_m5=features.get("price_action_M5"),
        trend_h1=features.get("trendlines_H1"),
        zones_h1=features.get("supply_demand_H1"),
    )
    plans.extend(pa)

    _, tl = orchestrator.trendline_break(
        windows["H1"],
        windows["M15"],
        windows["M5"],
        d1=windows["D1"],
        h4=windows["H4"],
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
        windows["M15"],
        windows["M5"],
        d1=windows["D1"],
        h4=windows["H4"],
        h1=windows["H1"],
    )
    plans.extend(dp)

    # A live strategy cycle may only emit a plan whose execution/trigger
    # timestamp is the latest completed M5 bar available to that cycle.
    latest_m5 = windows["M5"]["timestamp"].max()
    return [
        plan
        for plan in plans
        if plan.strategy in PRODUCTION
        and pd.Timestamp(plan.entry_time) == latest_m5
    ]


def _plans_to_frame(plans: list) -> pd.DataFrame:
    if not plans:
        return pd.DataFrame()
    out = pd.DataFrame([plan.__dict__ for plan in plans])
    out["entry_time"] = pd.to_datetime(
        out["entry_time"], utc=True, errors="raise"
    )
    return (
        out.sort_values(["entry_time", "strategy", "setup_id"])
        .drop_duplicates("setup_id", keep="last")
        .reset_index(drop=True)
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Literal chronological/candle-by-candle historical replay of the "
            "production Python strategy flows. Each completed M5 cycle builds "
            "the same finite historical windows available to the live bridge, "
            "then feeds accepted plans to the chronological portfolio executor."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/processed/live_mt5_reference_period"),
    )
    parser.add_argument(
        "--start",
        type=str,
        default="2025-09-10T00:00:00Z",
    )
    parser.add_argument(
        "--end",
        type=str,
        default="2026-09-10T00:00:00Z",
    )
    parser.add_argument("--initial-capital", type=float, default=100_000.0)
    parser.add_argument("--risk-fraction", type=float, default=0.005)
    parser.add_argument("--max-total-open-risk", type=float, default=0.04)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--progress-every",
        type=int,
        default=500,
        help="Print progress after this many completed M5 cycles.",
    )
    args = parser.parse_args()

    start = pd.Timestamp(args.start)
    end = pd.Timestamp(args.end)
    if start.tzinfo is None or end.tzinfo is None:
        raise SystemExit("--start and --end must be timezone-aware ISO timestamps.")
    start = start.tz_convert("UTC")
    end = end.tz_convert("UTC")
    if start >= end:
        raise SystemExit("--start must be before --end.")

    input_dir = args.input_dir
    output_dir = args.output_dir or (
        input_dir
        / f"true_from_scratch_{start.strftime('%Y%m%d')}_{end.strftime('%Y%m%d')}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = _load_frames(input_dir)

    news_path = Path("data/processed/fundamental/news_events.parquet")
    if not news_path.exists():
        raise SystemExit(
            f"Historical news file missing: {news_path}. "
            "The live setup/news gate cannot be replayed without it."
        )
    news = prepare_news_events(pd.read_parquet(news_path))
    if news.empty:
        raise SystemExit(
            f"Historical news file is empty: {news_path}. "
            "The live setup/news gate cannot be replayed without it."
        )

    m5_all = frames["M5"]
    m5_cycle_labels = m5_all.loc[
        (m5_all["timestamp"] >= start)
        & (m5_all["timestamp"] < end),
        "timestamp",
    ].tolist()

    if not m5_cycle_labels:
        raise SystemExit("No M5 cycles exist in the requested period.")

    print(
        f"TRUE_REPLAY_WINDOW={start.isoformat()}->{end.isoformat()}"
    )
    print(
        "LIVE_WINDOW_COUNTS="
        + ";".join(f"{k}={v}" for k, v in LIVE_COUNTS.items())
    )
    print(f"M5_CYCLES_TO_PROCESS={len(m5_cycle_labels):,}")

    generated: list = []
    cycle_count = 0
    blocked_cycles = 0
    cycle_errors = 0
    t0 = perf_counter()

    for i, label in enumerate(m5_cycle_labels, start=1):
        # The M5 label is the candle open. The live bot can only see it after
        # the five-minute candle has closed.
        observation_time = pd.Timestamp(label) + pd.Timedelta(minutes=5)

        allowed, _ = setup_reading_allowed(observation_time, news)
        if not allowed:
            blocked_cycles += 1
            cycle_count += 1
            continue

        try:
            plans = _production_plans_at_cycle(
                frames,
                observation_time,
                risk_fraction=float(args.risk_fraction),
            )
            if plans:
                generated.extend(plans)
        except Exception as exc:
            cycle_errors += 1
            print(
                f"REPLAY_CYCLE_ERROR index={i:,} "
                f"m5={label} error={type(exc).__name__}: {exc}"
            )
            raise

        cycle_count += 1

        if i % max(1, int(args.progress_every)) == 0:
            elapsed = perf_counter() - t0
            rate = i / elapsed if elapsed > 0 else 0.0
            print(
                f"PROGRESS cycles={i:,}/{len(m5_cycle_labels):,} "
                f"plans={len(generated):,} "
                f"blocked={blocked_cycles:,} "
                f"elapsed_s={elapsed:.1f} rate_cycles_s={rate:.2f}"
            )

    signal_generation_elapsed = perf_counter() - t0

    generated_frame = _plans_to_frame(generated)
    if generated_frame.empty:
        raise SystemExit(
            "TRUE_REPLAY produced no production plans in the requested period."
        )

    # Reapply the plan-time gate as a final invariant check. The cycle gate above
    # prevents premature strategy generation, while this check guarantees that
    # an emitted plan itself is still inside the allowed setup-reading window.
    plan_allowed = [
        setup_reading_allowed(pd.Timestamp(ts), news)[0]
        for ts in generated_frame["entry_time"]
    ]
    generated_frame = generated_frame.loc[plan_allowed].reset_index(drop=True)

    print(
        f"PRODUCTION_PLANS_TRUE_FROM_SCRATCH={len(generated_frame):,}"
    )
    print(
        "PRODUCTION_PLANS_BY_STRATEGY="
        + ";".join(
            f"{k}={v:,}"
            for k, v in generated_frame["strategy"]
            .value_counts()
            .sort_index()
            .items()
        )
    )

    plans_path = output_dir / "generated_production_trade_plans.parquet"
    generated_frame.to_parquet(plans_path, index=False)

    config = PortfolioBacktestConfig(
        initial_capital=float(args.initial_capital),
        risk_fraction=float(args.risk_fraction),
        max_total_open_risk=float(args.max_total_open_risk),
    )

    equity, trade_log, result = simulate_portfolio_backtest(
        generated_frame,
        m1=frames["M1"],
        news_events=news,
        config=config,
    )

    portfolio_elapsed = perf_counter() - t0 - signal_generation_elapsed
    elapsed_total = perf_counter() - t0
    result = {
        **result,
        "true_replay": True,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "m5_cycles": int(cycle_count),
        "blocked_cycles": int(blocked_cycles),
        "cycle_errors": int(cycle_errors),
        "signal_generation_elapsed_seconds": float(signal_generation_elapsed),
        "portfolio_execution_elapsed_seconds": float(max(0.0, portfolio_elapsed)),
        "total_replay_elapsed_seconds": float(elapsed_total),
        "runtime_cycles_per_second": float(
            cycle_count / signal_generation_elapsed
            if signal_generation_elapsed > 0
            else 0.0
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
    print(f"TRUE_REPLAY={result['true_replay']}")
    print(f"M5_CYCLES={result['m5_cycles']:,}")
    print(f"BLOCKED_CYCLES={result['blocked_cycles']:,}")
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
    print(
        f"SIGNAL_REPLAY_TIME_S={result['signal_generation_elapsed_seconds']:.2f}"
    )
    print(
        f"PORTFOLIO_EXECUTION_TIME_S={result['portfolio_execution_elapsed_seconds']:.2f}"
    )
    print(
        f"TOTAL_REPLAY_TIME_S={result['total_replay_elapsed_seconds']:.2f}"
    )
    print(
        f"SIGNAL_REPLAY_RATE_CYCLES_S={result['runtime_cycles_per_second']:.2f}"
    )
    print(f"PLANS_FILE={plans_path.resolve()}")
    print(f"EQUITY_CURVE={equity_path.resolve()}")
    print(f"TRADE_LOG={trade_log_path.resolve()}")
    print(f"REPORT={report_path.resolve()}")


if __name__ == "__main__":
    main()
