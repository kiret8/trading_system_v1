from __future__ import annotations

import argparse
from pathlib import Path

from .connection import MT5Connection
from .runner import LiveConfig, LiveMT5Runner


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Demo-only MT5 bridge for TrendFollowingBreakout and David Paul Reverse."
        )
    )
    parser.add_argument("--symbol", default="XAUUSD")
    parser.add_argument("--mt5-path", default=None)
    parser.add_argument("--login", type=int, default=None)
    parser.add_argument("--password", default=None)
    parser.add_argument("--server", default=None)
    parser.add_argument("--risk-fraction", type=float, default=0.005)
    parser.add_argument("--expected-initial-balance", type=float, default=25000.0)
    parser.add_argument("--balance-tolerance", type=float, default=1.0)
    parser.add_argument("--max-total-open-risk", type=float, default=0.04)
    parser.add_argument("--magic", type=int, default=332000)
    parser.add_argument("--deviation-points", type=int, default=50)
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    parser.add_argument("--news-events", type=Path, default=Path(
        "data/processed/fundamental/news_events.parquet"
    ))
    parser.add_argument("--news-max-age-minutes", type=int, default=30)
    parser.add_argument(
        "--daily-context",
        type=Path,
        default=Path("data/processed/fundamental/gdelt_daily_context.parquet"),
    )
    parser.add_argument(
        "--mt5-server-timezone",
        default="ICMarkets",
        help="Broker server timezone profile (ICMarkets follows broker GMT+2/GMT+3 DST).",
    )
    parser.add_argument("--state-path", type=Path, default=Path(
        "data/live_mt5/state.json"
    ))
    parser.add_argument("--audit-path", type=Path, default=Path(
        "data/live_mt5/audit.jsonl"
    ))
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run exactly one controlled cycle and exit.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Actually submit MT5 orders. Default is dry-run.",
    )
    args = parser.parse_args()

    connection = MT5Connection(
        path=args.mt5_path,
        login=args.login,
        password=args.password,
        server=args.server,
    )
    config = LiveConfig(
        symbol=args.symbol,
        risk_fraction=args.risk_fraction,
        max_total_open_risk=args.max_total_open_risk,
        expected_initial_balance=args.expected_initial_balance,
        balance_tolerance=args.balance_tolerance,
        magic=args.magic,
        deviation_points=args.deviation_points,
        poll_seconds=args.poll_seconds,
        news_events_path=args.news_events,
        news_max_age_minutes=args.news_max_age_minutes,
        daily_context_path=args.daily_context,
        mt5_server_timezone=args.mt5_server_timezone,
        state_path=args.state_path,
        audit_path=args.audit_path,
        dry_run=not args.live,
    )

    runner = LiveMT5Runner(connection, config)
    try:
        runner.start()
        if args.once:
            runner.run_once()
        else:
            runner.run_forever()
    finally:
        connection.shutdown()


if __name__ == "__main__":
    main()
