from __future__ import annotations

import argparse
from pathlib import Path

from .connection import MT5Connection
from .runner import LiveConfig, LiveMT5Runner


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "MT5 bridge for TrendFollowingBreakout and David Paul Reverse."
        )
    )
    parser.add_argument("--symbol", default="XAUUSD")
    parser.add_argument(
        "--account-profile",
        choices=("demo", "live", "funded"),
        default="demo",
        help="Operator-selected account profile; defaults to demo for compatibility.",
    )
    parser.add_argument(
        "--auto-gold-symbol",
        action="store_true",
        help="Resolve one unambiguous, metadata-confirmed tradable XAU/USD symbol.",
    )
    parser.add_argument("--mt5-path", default=None)
    parser.add_argument("--login", type=int, default=None)
    parser.add_argument("--password", default=None)
    parser.add_argument("--server", default=None)
    parser.add_argument("--risk-fraction", type=float, default=0.005)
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
        help=(
            "Broker timezone used only with broker_wall_clock timestamps; "
            "use ICMarkets or an IANA name such as Europe/Athens."
        ),
    )
    parser.add_argument(
        "--mt5-timestamp-mode",
        choices=("broker_wall_clock", "utc_epoch"),
        default="broker_wall_clock",
        help=(
            "How MT5 numeric tick/bar/position timestamps are interpreted. "
            "The default preserves the established IC Markets behavior."
        ),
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
        account_profile=args.account_profile,
        auto_resolve_gold_symbol=args.auto_gold_symbol,
        risk_fraction=args.risk_fraction,
        max_total_open_risk=args.max_total_open_risk,
        magic=args.magic,
        deviation_points=args.deviation_points,
        poll_seconds=args.poll_seconds,
        news_events_path=args.news_events,
        news_max_age_minutes=args.news_max_age_minutes,
        daily_context_path=args.daily_context,
        mt5_server_timezone=args.mt5_server_timezone,
        mt5_timestamp_mode=args.mt5_timestamp_mode,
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
