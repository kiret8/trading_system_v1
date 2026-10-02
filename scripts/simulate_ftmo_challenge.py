from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from trading_system.analysis.ftmo import FTMOConfig, simulate_ftmo_challenge


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Simulate an FTMO 2-Step Challenge against the historical MT5 "
            "reference-period backtest."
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
    parser.add_argument("--profit-target", type=float, default=0.10)
    parser.add_argument("--max-daily-loss", type=float, default=0.05)
    parser.add_argument("--max-loss", type=float, default=0.10)
    parser.add_argument("--min-trading-days", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir or (input_dir / "ftmo_challenge")
    output_dir.mkdir(parents=True, exist_ok=True)

    trades_path = input_dir / "backtest_trades.parquet"
    plans_path = input_dir / "production_trade_plans.parquet"
    m1_path = input_dir / "XAUUSD_M1.parquet"
    m5_path = input_dir / "XAUUSD_M5.parquet"

    for path in (trades_path, m1_path):
        if not path.exists():
            raise SystemExit(f"Missing required input: {path}")

    trades = pd.read_parquet(trades_path)
    plans = pd.read_parquet(plans_path) if plans_path.exists() else pd.DataFrame()
    m1 = pd.read_parquet(m1_path)
    m5 = pd.read_parquet(m5_path) if m5_path.exists() else pd.DataFrame()

    config = FTMOConfig(
        initial_capital=float(args.initial_capital),
        risk_fraction=float(args.risk_fraction),
        max_total_open_risk=float(args.max_total_open_risk),
        profit_target=float(args.profit_target),
        max_daily_loss=float(args.max_daily_loss),
        max_loss=float(args.max_loss),
        min_trading_days=int(args.min_trading_days),
        timezone="Europe/Skopje",
    )

    equity, trade_log, result = simulate_ftmo_challenge(
        trades,
        m1=m1,
        plans=plans,
        m5=m5,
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
    print(f"TRADES_CONSIDERED={result['trades_considered']:,}")
    print(f"TRADES_OPENED={result['trades_opened']:,}")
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
