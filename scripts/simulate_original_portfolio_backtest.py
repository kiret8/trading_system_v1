from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from trading_system.backtesting.portfolio import (
    PortfolioBacktestConfig,
    simulate_portfolio_backtest,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "True chronological portfolio backtest from MT5 M1 data. "
            "Keeps multiple positions open concurrently and does not reuse "
            "pre-resolved per-trade outcomes."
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
    output_dir = args.output_dir or (input_dir / "original_portfolio_backtest")
    output_dir.mkdir(parents=True, exist_ok=True)

    plans_path = input_dir / "production_trade_plans.parquet"
    m1_path = input_dir / "XAUUSD_M1.parquet"
    news_path = Path("data/processed/fundamental/news_events.parquet")

    for path in (plans_path, m1_path):
        if not path.exists():
            raise SystemExit(f"Missing required input: {path}")

    plans = pd.read_parquet(plans_path)
    m1 = pd.read_parquet(m1_path)
    news = pd.read_parquet(news_path) if news_path.exists() else pd.DataFrame()

    config = PortfolioBacktestConfig(
        initial_capital=float(args.initial_capital),
        risk_fraction=float(args.risk_fraction),
        max_total_open_risk=float(args.max_total_open_risk),
    )

    equity, trade_log, result = simulate_portfolio_backtest(
        plans,
        m1=m1,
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
    print(f"FAIL_REASON={result['fail_reason']}")
    print(f"PLANS_CONSIDERED={result['plans_considered']:,}")
    print(f"TRADES_OPENED={result['trades_opened']:,}")
    print(f"TRADES_SKIPPED={result['trades_skipped']:,}")
    print(f"TRADES_SKIPPED_MAX_TOTAL_OPEN_RISK={result['trades_skipped_max_total_open_risk']:,}")
    print(f"TRADING_DAYS={result['trading_days']:,}")
    print(f"FINAL_BALANCE={result['final_balance']:.2f}")
    print(f"FINAL_EQUITY={result['final_equity']:.2f}")
    print(f"PEAK_EQUITY={result['peak_equity']:.2f}")
    print(f"MIN_EQUITY={result['min_equity']:.2f}")
    print(f"MAX_DRAWDOWN={result['max_drawdown_amount']:.2f} ({result['max_drawdown_fraction']:.4%})")
    print(f"MAX_DAILY_DRAWDOWN={result['max_daily_drawdown_amount']:.2f} ({result['max_daily_drawdown_fraction_of_initial']:.4%})")
    print(f"PASS_TIME={result['pass_time']}")
    print(f"FIRST_BREACH_TIME={result['first_breach_time']}")
    print(f"EQUITY_CURVE={equity_path.resolve()}")
    print(f"TRADE_LOG={trade_log_path.resolve()}")
    print(f"REPORT={report_path.resolve()}")


if __name__ == "__main__":
    main()
