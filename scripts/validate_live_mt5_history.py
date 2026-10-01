from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from trading_system.backtesting.engine import BacktestConfig, summarize_backtest
from trading_system.backtesting.v33 import run_v33_backtest
from trading_system.data.validator import validate_ohlc
from trading_system.fundamental.replay import (
    prepare_daily_context,
    prepare_news_events,
    setup_reading_allowed,
    snapshot_at,
)
from trading_system.live_mt5.connection import MT5Connection
from trading_system.live_mt5.features import build_live_feature_layers
from trading_system.live_mt5.market_data import MT5MarketData, MarketDataConfig
from trading_system.strategy_v33.orchestrator import StrategyOrchestratorV33


PRODUCTION = (
    "price_action",
    "trendline_break",
    "david_paul_reverse_divergence",
)
TIMEFRAMES = ("M1", "M5", "M15", "H1", "H4", "D1")


def _parse_utc(value: str) -> datetime:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts.to_pydatetime()


def _drop_forming_bars(frame: pd.DataFrame, now: pd.Timestamp, minutes: int) -> pd.DataFrame:
    if frame.empty:
        return frame
    cutoff = now.floor(f"{minutes}min")
    return frame[pd.to_datetime(frame["timestamp"], utc=True) < cutoff].copy().reset_index(drop=True)


def _frames_from_mt5(
    market_data: MT5MarketData,
    start: datetime,
    end: datetime,
) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for tf in ("M5", "M15", "H1", "H4", "D1"):
        frame = market_data.fetch_range(tf, start, end)
        step = {"M5": 5, "M15": 15, "H1": 60, "H4": 240, "D1": 1440}[tf]
        frames[tf] = _drop_forming_bars(frame, pd.Timestamp.now(tz="UTC"), step)
        print(
            f"MT5_{tf}: rows={len(frames[tf]):,} "
            f"range={frames[tf]['timestamp'].min() if not frames[tf].empty else None}"
            f"->{frames[tf]['timestamp'].max() if not frames[tf].empty else None}"
        )
    return frames


def _generate_production_plans(
    frames: dict[str, pd.DataFrame],
    features: dict[str, pd.DataFrame],
    *,
    risk_fraction: float,
) -> pd.DataFrame:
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
        return pd.DataFrame(
            columns=[
                "setup_id",
                "strategy",
                "direction",
                "entry_time",
                "entry_price",
                "stop_price",
                "target_price",
                "reward_r",
                "stop_basis",
                "target_basis",
                "metadata",
            ]
        )

    out = pd.DataFrame([plan.__dict__ for plan in plans])
    out["entry_time"] = pd.to_datetime(out["entry_time"], utc=True, errors="raise")
    out = (
        out.sort_values(["entry_time", "strategy", "setup_id"])
        .drop_duplicates("setup_id", keep="last")
        .reset_index(drop=True)
    )
    return out


def _apply_live_gates(
    plans: pd.DataFrame,
    news_events: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if plans.empty:
        return plans, pd.DataFrame()

    allowed_rows: list[bool] = []
    reasons: Counter[str] = Counter()
    for ts in plans["entry_time"]:
        allowed, reason = setup_reading_allowed(pd.Timestamp(ts), news_events)
        allowed_rows.append(bool(allowed))
        if not allowed:
            reasons[reason] += 1

    gated = plans.loc[allowed_rows].reset_index(drop=True).copy()
    gate_audit = pd.DataFrame(
        [{"reason": reason, "blocked_plans": count} for reason, count in sorted(reasons.items())]
    )
    return gated, gate_audit


def _fundamental_audit(
    plans: pd.DataFrame,
    news_events: pd.DataFrame,
    daily_context: pd.DataFrame,
) -> pd.DataFrame:
    if plans.empty:
        return pd.DataFrame()

    cache: dict[pd.Timestamp, Any] = {}
    rows: list[dict[str, Any]] = []
    for row in plans.itertuples(index=False):
        ts = pd.Timestamp(row.entry_time)
        snap = cache.get(ts)
        if snap is None:
            snap = snapshot_at(
                news_events,
                ts,
                daily_context=daily_context,
            )
            cache[ts] = snap

        direction = str(row.direction).lower()
        alignment = (
            "supportive"
            if (
                (direction == "bullish" and snap.gold_bias == "bullish")
                or (direction == "bearish" and snap.gold_bias == "bearish")
                or (direction == "long" and snap.gold_bias == "bullish")
                or (direction == "short" and snap.gold_bias == "bearish")
            )
            else "conflicting"
            if (
                (direction == "bullish" and snap.gold_bias == "bearish")
                or (direction == "bearish" and snap.gold_bias == "bullish")
                or (direction == "long" and snap.gold_bias == "bearish")
                or (direction == "short" and snap.gold_bias == "bullish")
            )
            else "neutral"
        )
        rows.append(
            {
                "setup_id": row.setup_id,
                "strategy": row.strategy,
                "entry_time": ts,
                "gold_bias": snap.gold_bias,
                "usd_bias": snap.usd_bias,
                "geopolitical_risk": snap.geopolitical_risk,
                "inflation_pressure": snap.inflation_pressure,
                "monetary_policy_bias": snap.monetary_policy_bias,
                "energy_pressure": snap.energy_pressure,
                "macro_confidence": float(snap.macro_confidence),
                "macro_conflict": bool(snap.macro_conflict),
                "gold_score": float(snap.gold_score),
                "active_high_impact_events": int(snap.active_high_impact_events),
                "news_lock_active": bool(snap.news_lock_active),
                "news_lock_reason": snap.news_lock_reason,
                "fundamental_available": bool(snap.available),
                "fundamental_alignment": alignment,
                "lookback_hours": int(snap.lookback_hours),
            }
        )
    return pd.DataFrame(rows)


def _print_fundamental_summary(audit: pd.DataFrame) -> None:
    if audit.empty:
        print("FUNDAMENTAL_AUDIT_ROWS=0")
        return

    print(f"FUNDAMENTAL_AUDIT_ROWS={len(audit):,}")
    print(
        "FUNDAMENTAL_AVAILABLE="
        f"{int(audit['fundamental_available'].sum()):,}/"
        f"{len(audit):,}"
    )
    print(
        "FUNDAMENTAL_ALIGNMENT="
        + ";".join(
            f"{k}={v:,}"
            for k, v in audit["fundamental_alignment"].value_counts().sort_index().items()
        )
    )
    print(
        "GOLD_BIAS="
        + ";".join(
            f"{k}={v:,}"
            for k, v in audit["gold_bias"].value_counts().sort_index().items()
        )
    )
    print(
        "USD_BIAS="
        + ";".join(
            f"{k}={v:,}"
            for k, v in audit["usd_bias"].value_counts().sort_index().items()
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "End-to-end historical validation of the live MT5 Python bridge. "
            "Uses direct MT5 historical bars, the live feature builder, only the "
            "three production strategy methods, historical news/fundamental replay, "
            "and the causal V33 backtest engine."
        )
    )
    parser.add_argument("--start", required=True, help="UTC start, e.g. 2023-09-01T00:00:00Z")
    parser.add_argument("--end", required=True, help="UTC end, e.g. 2026-10-01T00:00:00Z")
    parser.add_argument("--symbol", default="XAUUSD")
    parser.add_argument("--risk-fraction", type=float, default=0.005)
    parser.add_argument(
        "--news-events",
        type=Path,
        default=Path("data/processed/fundamental/news_events.parquet"),
    )
    parser.add_argument(
        "--daily-context",
        type=Path,
        default=Path("data/processed/fundamental/gdelt_daily_context.parquet"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/live_mt5_historical_validation"),
    )
    parser.add_argument(
        "--same-bar-policy",
        choices=("stop_first", "target_first", "ambiguous"),
        default="stop_first",
    )
    args = parser.parse_args()

    start = _parse_utc(args.start)
    end = _parse_utc(args.end)
    if start >= end:
        raise SystemExit("--start must be before --end")
    if not 0 < args.risk_fraction <= 0.01:
        raise SystemExit("--risk-fraction must be > 0 and <= 0.01")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    connection = MT5Connection()
    try:
        connection.ensure()
        market_data = MT5MarketData(
            connection.mt5,
            symbol=args.symbol,
            config=MarketDataConfig(server_timezone="Europe/Athens"),
        )

        print(f"REQUEST_START_UTC={pd.Timestamp(start)}")
        print(f"REQUEST_END_UTC={pd.Timestamp(end)}")
        print("MT5_SERVER_TIMEZONE=Europe/Athens")

        m1 = market_data.fetch_range("M1", start, end)
        m1 = _drop_forming_bars(m1, pd.Timestamp.now(tz="UTC"), 1)
        print(
            f"MT5_M1: rows={len(m1):,} "
            f"range={m1['timestamp'].min() if not m1.empty else None}"
            f"->{m1['timestamp'].max() if not m1.empty else None}"
        )
        if m1.empty:
            raise SystemExit("MT5 returned no M1 history for the requested range.")

        validation = validate_ohlc(m1)
        print(
            "M1_VALIDATION="
            f"valid={validation.is_valid};rows={validation.rows:,};"
            f"duplicates={validation.duplicates:,};"
            f"unexpected_gaps={validation.unexpected_gaps:,};"
            f"bad_ohlc={validation.bad_ohlc_rows:,}"
        )
        m1.to_parquet(args.output_dir / f"{args.symbol}_M1.parquet", index=False)

        frames = _frames_from_mt5(market_data, start, end)
        for tf, frame in frames.items():
            if frame.empty:
                raise SystemExit(f"MT5 returned no {tf} history for the requested range.")
            frame.to_parquet(args.output_dir / f"{args.symbol}_{tf}.parquet", index=False)

        features = build_live_feature_layers(frames)
        feature_sizes = {name: int(len(value)) for name, value in features.items()}
        print("FEATURE_ROWS=" + ";".join(f"{k}={v:,}" for k, v in sorted(feature_sizes.items())))

        plans = _generate_production_plans(
            frames,
            features,
            risk_fraction=args.risk_fraction,
        )
        print(f"PRODUCTION_PLANS_RAW={len(plans):,}")
        if not plans.empty:
            print(
                "PRODUCTION_PLANS_BY_STRATEGY="
                + ";".join(
                    f"{k}={v:,}"
                    for k, v in plans["strategy"].value_counts().sort_index().items()
                )
            )

        if not args.news_events.exists():
            raise SystemExit(
                f"Historical news file missing: {args.news_events}. "
                "Run the historical fundamental builder before claiming a full fundamental validation."
            )
        news = prepare_news_events(pd.read_parquet(args.news_events))

        daily_context = pd.DataFrame()
        if args.daily_context.exists():
            daily_context = prepare_daily_context(pd.read_parquet(args.daily_context))
        else:
            print(f"WARNING:DAILY_CONTEXT_MISSING={args.daily_context}")

        if news.empty:
            raise SystemExit("Historical news file is empty; full fundamental/news validation cannot be claimed.")

        print(
            f"NEWS_EVENTS={len(news):,};"
            f"news_range={news['published_at'].min()}->{news['published_at'].max()}"
        )
        print(
            f"DAILY_CONTEXT_ROWS={len(daily_context):,};"
            f"context_range={daily_context['published_at'].min() if not daily_context.empty else None}"
            f"->{daily_context['published_at'].max() if not daily_context.empty else None}"
        )

        gated, gate_audit = _apply_live_gates(plans, news)
        print(f"PRODUCTION_PLANS_AFTER_LIVE_GATES={len(gated):,}")
        if not gate_audit.empty:
            print("GATE_BLOCKS=" + ";".join(
                f"{row.reason}={int(row.blocked_plans):,}"
                for row in gate_audit.itertuples(index=False)
            ))

        fundamental = _fundamental_audit(gated, news, daily_context)
        _print_fundamental_summary(fundamental)

        gated.to_parquet(args.output_dir / "production_trade_plans.parquet", index=False)
        fundamental.to_parquet(args.output_dir / "production_fundamental_audit.parquet", index=False)

        # Precision M1 bars are passed into the same causal backtest engine used
        # by the existing V33 research CLI, so scheduled T-3 news exits can use
        # the M1 OPEN instead of leaking the containing M5 CLOSE.
        trades, summary = run_v33_backtest(
            bars=frames["M5"],
            trade_plans=gated,
            config=BacktestConfig(
                point=0.01,
                slippage_points_per_side=0.0,
                same_bar_policy=args.same_bar_policy,
                news_events=news,
                news_bars=m1,
            ),
        )
        print(f"BACKTEST_TRADES={len(trades):,}")
        if not summary.empty:
            print("\nBACKTEST_SUMMARY:")
            print(summary.to_string(index=False))

            trade_fund = fundamental.drop_duplicates("setup_id")
            if not trade_fund.empty and not trades.empty:
                trades = trades.merge(
                    trade_fund[
                        [
                            "setup_id",
                            "gold_bias",
                            "usd_bias",
                            "macro_confidence",
                            "macro_conflict",
                            "fundamental_alignment",
                            "news_lock_active",
                        ]
                    ],
                    left_on="trade_event_id",
                    right_on="setup_id",
                    how="left",
                    validate="one_to_one",
                ).drop(columns=["setup_id"])

            by_fund = []
            if not trades.empty and "fundamental_alignment" in trades.columns:
                for alignment, group in trades.groupby("fundamental_alignment", dropna=False):
                    valid = pd.to_numeric(group["net_r"], errors="coerce").dropna()
                    by_fund.append(
                        {
                            "fundamental_alignment": alignment,
                            "trades": int(len(group)),
                            "resolved": int(len(valid)),
                            "win_rate": float((valid > 0).mean()) if len(valid) else None,
                            "avg_net_r": float(valid.mean()) if len(valid) else None,
                            "total_net_r": float(valid.sum()) if len(valid) else None,
                        }
                    )
            fund_summary = pd.DataFrame(by_fund)
        else:
            fund_summary = pd.DataFrame()

        trades.to_parquet(args.output_dir / "backtest_trades.parquet", index=False)
        summary.to_parquet(args.output_dir / "backtest_summary.parquet", index=False)
        fund_summary.to_parquet(args.output_dir / "backtest_by_fundamental_alignment.parquet", index=False)

        report = {
            "requested_start_utc": pd.Timestamp(start).isoformat(),
            "requested_end_utc": pd.Timestamp(end).isoformat(),
            "mt5_server_timezone": "Europe/Athens",
            "m1_rows": int(len(m1)),
            "m1_valid": bool(validation.is_valid),
            "production_plans_raw": int(len(plans)),
            "production_plans_after_live_gates": int(len(gated)),
            "production_strategies": list(PRODUCTION),
            "news_events": int(len(news)),
            "daily_context_rows": int(len(daily_context)),
            "fundamental_audit_rows": int(len(fundamental)),
            "fundamental_available_rows": int(
                fundamental["fundamental_available"].sum()
            ) if not fundamental.empty else 0,
            "backtest_trades": int(len(trades)),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        (args.output_dir / "validation_report.json").write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

        print(f"OUTPUT_DIR={args.output_dir.resolve()}")
        print(f"REPORT={args.output_dir / 'validation_report.json'}")
    finally:
        connection.shutdown()


if __name__ == "__main__":
    main()
