from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from trading_system.fundamental.replay import prepare_news_events, setup_reading_allowed
from trading_system.live_mt5.features import build_live_feature_layers
from trading_system.strategy_v33.orchestrator import StrategyOrchestratorV33
from trading_system.backtesting.portfolio import (
    PortfolioBacktestConfig,
    simulate_portfolio_backtest,
)


PRODUCTION = (
    "price_action",
    "trendline_break",
    "david_paul_reverse_divergence",
)
TIMEFRAMES = ("M1", "M5", "M15", "H1", "H4", "D1")


def _load_frames(input_dir: Path) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for tf in TIMEFRAMES:
        path = input_dir / f"XAUUSD_{tf}.parquet"
        if not path.exists():
            raise SystemExit(f"Missing required historical MT5 frame: {path}")
        frame = pd.read_parquet(path)
        if "timestamp" not in frame.columns:
            raise SystemExit(f"Missing timestamp column in {path}")
        frame = frame.copy()
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="raise")
        frames[tf] = frame.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
        print(
            f"LOAD_{tf}: rows={len(frames[tf]):,} "
            f"range={frames[tf]['timestamp'].min()}->{frames[tf]['timestamp'].max()}"
        )
    return frames


def _generate_production_plans(
    frames: dict[str, pd.DataFrame],
    features: dict[str, pd.DataFrame],
    *,
    risk_fraction: float,
) -> pd.DataFrame:
    """Generate live production signals directly from raw historical candles.

    Only the three production strategy methods are called. SMC is not invoked
    as a trade generator; its existing event layer can still be consumed by the
    Trendline Break confirmation path, matching the live runner.
    """
    orchestrator = StrategyOrchestratorV33(
        risk_fraction=risk_fraction,
        default_reward_r=2.0,
    )

    _, pa = orchestrator.price_action(
        frames["H1"],
        frames["M15"],
        frames["M5"],
        d1=frames["D1"],
        h4=frames["H4"],
        pa_h1=features.get("price_action_H1"),
        pa_m15=features.get("price_action_M15"),
        pa_m5=features.get("price_action_M5"),
        trend_h1=features.get("trendlines_H1"),
        zones_h1=features.get("supply_demand_H1"),
    )

    _, tl = orchestrator.trendline_break(
        frames["H1"],
        frames["M15"],
        frames["M5"],
        d1=frames["D1"],
        h4=frames["H4"],
        trend_h1=features.get("trendlines_H1"),
        trend_m15=features.get("trendlines_M15"),
        pa_m15=features.get("price_action_M15"),
        pa_m5=features.get("price_action_M5"),
        smc_m15=features.get("smc_M15"),
        smc_m5=features.get("smc_M5"),
        structure_m15=features.get("structure_M15"),
        structure_m5=features.get("structure_M5"),
    )

    _, dp = orchestrator.david_paul(
        frames["M15"],
        frames["M5"],
        d1=frames["D1"],
        h4=frames["H4"],
        h1=frames["H1"],
    )

    plans = [
        plan
        for plan in [*pa, *tl, *dp]
        if plan.strategy in PRODUCTION
    ]
    if not plans:
        return pd.DataFrame()

    out = pd.DataFrame([plan.__dict__ for plan in plans])
    out["entry_time"] = pd.to_datetime(out["entry_time"], utc=True, errors="raise")
    return (
        out.sort_values(["entry_time", "strategy", "setup_id"])
        .drop_duplicates("setup_id", keep="last")
        .reset_index(drop=True)
    )


def _apply_live_entry_gate(
    plans: pd.DataFrame,
    news_events: pd.DataFrame,
) -> pd.DataFrame:
    if plans.empty:
        return plans
    allowed = [
        setup_reading_allowed(pd.Timestamp(ts), news_events)[0]
        for ts in plans["entry_time"]
    ]
    return plans.loc[allowed].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Causal from-scratch historical portfolio backtest. "
            "Generates the three production strategies directly from raw MT5 "
            "candles, applies the live setup/news/session gates, then replays "
            "execution chronologically on M1 with concurrent open positions."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/processed/live_mt5_reference_period"),
    )
    parser.add_argument("--initial-capital", type=float, default=100_000.0)
    parser.add_argument("--risk-fraction", type=float, default=0.005)
    parser.add_argument("--max-total-open-risk", type=float, default=0.04)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir or (input_dir / "from_scratch_portfolio_backtest")
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = _load_frames(input_dir)
    features = build_live_feature_layers(
        {k: frames[k] for k in ("D1", "H4", "H1", "M15", "M5")}
    )
    print(
        "FEATURE_ROWS="
        + ";".join(f"{k}={len(v):,}" for k, v in sorted(features.items()))
    )

    news_path = Path("data/processed/fundamental/news_events.parquet")
    news = (
        prepare_news_events(pd.read_parquet(news_path))
        if news_path.exists()
        else pd.DataFrame()
    )
    if news.empty:
        raise SystemExit(
            f"Historical news file missing or empty: {news_path}. "
            "The live session/news gate cannot be replayed without it."
        )

    raw_plans = _generate_production_plans(
        frames,
        features,
        risk_fraction=float(args.risk_fraction),
    )
    print(f"PRODUCTION_PLANS_FROM_SCRATCH_RAW={len(raw_plans):,}")
    if not raw_plans.empty:
        print(
            "PRODUCTION_PLANS_FROM_SCRATCH_BY_STRATEGY="
            + ";".join(
                f"{k}={v:,}"
                for k, v in raw_plans["strategy"].value_counts().sort_index().items()
            )
        )

    gated_plans = _apply_live_entry_gate(raw_plans, news)
    print(f"PRODUCTION_PLANS_AFTER_LIVE_GATES={len(gated_plans):,}")
    gated_plans.to_parquet(
        output_dir / "generated_production_trade_plans.parquet",
        index=False,
    )

    config = PortfolioBacktestConfig(
        initial_capital=float(args.initial_capital),
        risk_fraction=float(args.risk_fraction),
        max_total_open_risk=float(args.max_total_open_risk),
    )
    equity, trade_log, result = simulate_portfolio_backtest(
        gated_plans,
        m1=frames["M1"],
        news_events=news,
        config=config,
    )

    equity_path = output_dir / "equity_curve.parquet"
    trade_log_path = output_dir / "trade_log.parquet"
    report_path = output_dir / "report.json"
    equity.to_parquet(equity_path, index=False)
    trade_log.to_parquet(trade_log_path, index=False)
    report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"STATUS={result['status']}")
    print(f"PLANS_CONSIDERED={result['plans_considered']:,}")
    print(f"TRADES_OPENED={result['trades_opened']:,}")
    print(f"TRADES_SKIPPED={result['trades_skipped']:,}")
    print(
        "TRADES_SKIPPED_MAX_TOTAL_OPEN_RISK="
        f"{result['trades_skipped_max_total_open_risk']:,}"
    )
    print(f"TRADING_DAYS_WITH_ENTRIES={result['trading_days']:,}")
    print(f"FINAL_BALANCE={result['final_balance']:.2f}")
    print(f"FINAL_EQUITY={result['final_equity']:.2f}")
    print(f"OPEN_POSITIONS_AT_END={result['open_positions_at_end']:,}")
    print(f"PEAK_EQUITY={result['peak_equity']:.2f}")
    print(f"MIN_EQUITY={result['min_equity']:.2f}")
    print(
        f"MAX_DRAWDOWN={result['max_drawdown_amount']:.2f} "
        f"({result['max_drawdown_fraction']:.4%})"
    )
    print(
        f"MAX_DAILY_DRAWDOWN={result['max_daily_drawdown_amount']:.2f} "
        f"({result['max_daily_drawdown_fraction_of_initial']:.4%})"
    )
    print(f"TOTAL_CLOSED_PNL={result['total_closed_pnl']:.2f}")
    print(f"EQUITY_CURVE={equity_path.resolve()}")
    print(f"TRADE_LOG={trade_log_path.resolve()}")
    print(f"REPORT={report_path.resolve()}")


if __name__ == "__main__":
    main()
