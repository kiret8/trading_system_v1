from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from .engine import BacktestConfig, backtest_trade_plans, summarize_backtest


REQUIRED_V33_COLUMNS = (
    "setup_id",
    "strategy",
    "direction",
    "entry_time",
    "entry_price",
    "stop_price",
    "target_price",
)


def _metadata_value(value: Any, key: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(key, default)
    return default


def adapt_v33_trade_plans(plans: pd.DataFrame) -> pd.DataFrame:
    """Adapt V33 TradePlanV33 parquet rows to the generic backtest contract."""
    if plans is None or plans.empty:
        return pd.DataFrame()

    missing = [c for c in REQUIRED_V33_COLUMNS if c not in plans.columns]
    if missing:
        raise ValueError(f"V33 trade-plan file is missing required columns: {missing}")

    x = plans.copy()
    x["entry_time"] = pd.to_datetime(x["entry_time"], utc=True, errors="raise")
    x = x.sort_values("entry_time").reset_index(drop=True)

    direction = x["direction"].astype(str).str.lower()
    if not direction.isin({"bullish", "bearish"}).all():
        bad = sorted(direction.loc[~direction.isin({"bullish", "bearish"})].unique().tolist())
        raise ValueError(f"Unsupported V33 direction values: {bad}")

    out = pd.DataFrame(index=x.index)
    out["trade_event_id"] = x["setup_id"].astype(str)
    out["setup_instance_id"] = x["setup_id"].astype(str)
    out["strategy_id"] = x["strategy"].astype(str)
    out["direction"] = direction.map({"bullish": "long", "bearish": "short"})
    # V33 entries are executed on M5 by the lifecycle contract.
    out["timeframe"] = "M5"
    out["event_timestamp"] = x["entry_time"]
    out["entry_price"] = pd.to_numeric(x["entry_price"], errors="raise").astype(float)
    out["stop_price"] = pd.to_numeric(x["stop_price"], errors="raise").astype(float)
    out["target_price"] = pd.to_numeric(x["target_price"], errors="raise").astype(float)
    out["target_r"] = pd.to_numeric(
        x["reward_r"] if "reward_r" in x.columns else pd.Series(2.0, index=x.index),
        errors="coerce",
    ).fillna(2.0).astype(float)

    if "target1_price" in x.columns:
        out["target1_price"] = pd.to_numeric(x["target1_price"], errors="coerce")
        out["target2_price"] = pd.to_numeric(x.get("target2_price"), errors="coerce")
        out["target3_price"] = pd.to_numeric(x.get("target3_price"), errors="coerce")
        out["target1_r"] = pd.to_numeric(x.get("target1_r"), errors="coerce")
        out["target2_r"] = pd.to_numeric(x.get("target2_r"), errors="coerce")
        out["target3_r"] = pd.to_numeric(x.get("target3_r"), errors="coerce")
        out["target1_fraction"] = pd.to_numeric(x.get("target1_fraction"), errors="coerce")
        out["target2_fraction"] = pd.to_numeric(x.get("target2_fraction"), errors="coerce")
        out["target3_fraction"] = pd.to_numeric(x.get("target3_fraction"), errors="coerce")
        if "move_stop_to_break_even_at_target1" in x.columns:
            out["move_stop_to_break_even_at_target1"] = x["move_stop_to_break_even_at_target1"].fillna(False).astype(bool)
        else:
            out["move_stop_to_break_even_at_target1"] = True

    risk_default = 0.01
    if "metadata" in x.columns:
        out["risk_fraction"] = [
            float(_metadata_value(v, "risk_fraction", risk_default) or risk_default)
            for v in x["metadata"]
        ]
    else:
        out["risk_fraction"] = risk_default

    # Keep V33-native fields available for audit/reporting after the engine run.
    out["v33_setup_id"] = x["setup_id"].astype(str).values
    out["v33_strategy"] = x["strategy"].astype(str).values
    out["v33_direction"] = direction.values
    out["v33_entry_time"] = x["entry_time"].values

    return out.reset_index(drop=True)


def run_v33_backtest(
    *,
    bars: pd.DataFrame,
    trade_plans: pd.DataFrame,
    news_events: pd.DataFrame | None = None,
    news_bars: pd.DataFrame | None = None,
    config: BacktestConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the V33 plans through the common causal bar-by-bar engine."""
    adapted = adapt_v33_trade_plans(trade_plans)
    if adapted.empty or bars is None or bars.empty:
        return pd.DataFrame(), pd.DataFrame()

    cfg = config or BacktestConfig(news_events=news_events, news_bars=news_bars)
    if config is not None and (news_events is not None and cfg.news_events is None or news_bars is not None and cfg.news_bars is None):
        cfg = BacktestConfig(
            point=cfg.point,
            slippage_points_per_side=cfg.slippage_points_per_side,
            same_bar_policy=cfg.same_bar_policy,
            max_bars=cfg.max_bars,
            news_events=news_events,
            news_bars=news_bars,
            rollover_start_minute_sk=cfg.rollover_start_minute_sk,
            rollover_restore_minute_sk=cfg.rollover_restore_minute_sk,
        )

    trades = backtest_trade_plans(bars, adapted, cfg)
    if trades.empty:
        return trades, pd.DataFrame()

    audit_cols = [
        "trade_event_id",
        "v33_setup_id",
        "v33_strategy",
        "v33_direction",
        "v33_entry_time",
    ]
    audit = adapted[audit_cols].drop_duplicates("trade_event_id")
    trades = trades.merge(audit, on="trade_event_id", how="left", validate="one_to_one")
    summary = summarize_backtest(trades)
    return trades, summary


def main() -> None:
    p = argparse.ArgumentParser(
        description="V33.20 causal research backtest using M5 market bars, historical news, rollover SL handling, and multi-target execution."
    )
    p.add_argument("--m5", type=Path, required=True, help="XAUUSD M5 parquet")
    p.add_argument("--m1", type=Path, default=None, help="Optional XAUUSD M1 parquet for causal sub-M5 news exits")
    p.add_argument("--trade-plans", type=Path, required=True, help="V33 trade_plans.parquet")
    p.add_argument("--news-events", type=Path, default=Path("data/processed/fundamental/news_events.parquet"))
    p.add_argument("--output-dir", type=Path, default=Path("data/processed/v33_20_backtest"))
    p.add_argument("--point", type=float, default=0.01)
    p.add_argument("--slippage-points", type=float, default=0.0)
    p.add_argument("--same-bar-policy", choices=("stop_first", "target_first", "ambiguous"), default="stop_first")
    p.add_argument("--max-bars", type=int, default=None)
    args = p.parse_args()

    bars = pd.read_parquet(args.m5)
    precision_bars = pd.read_parquet(args.m1) if args.m1 and args.m1.exists() else pd.DataFrame()
    plans = pd.read_parquet(args.trade_plans)
    news = pd.read_parquet(args.news_events) if args.news_events.exists() else pd.DataFrame()

    print(f"M5_BARS={len(bars):,}")
    print(f"V33_TRADE_PLANS={len(plans):,}")
    if news.empty:
        print(f"NEWS_EVENTS=0 (missing or empty: {args.news_events})")
    else:
        print(f"NEWS_EVENTS={len(news):,}")
    print(f"NEWS_PRECISION_BARS={len(precision_bars):,}")

    cfg = BacktestConfig(
        point=args.point,
        slippage_points_per_side=args.slippage_points,
        same_bar_policy=args.same_bar_policy,
        max_bars=args.max_bars,
        news_events=news,
        news_bars=precision_bars,
    )
    trades, summary = run_v33_backtest(bars=bars, trade_plans=plans, config=cfg)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trades_path = args.output_dir / "v33_20_backtest_trades.parquet"
    summary_path = args.output_dir / "v33_20_backtest_summary.parquet"
    trades.to_parquet(trades_path, index=False)
    summary.to_parquet(summary_path, index=False)

    print(f"BACKTEST_TRADES={len(trades):,}")
    print(f"SUMMARY_ROWS={len(summary):,}")
    if not summary.empty:
        print("\nSUMMARY:")
        print(summary.to_string(index=False))
    print(f"TRADES_FILE={trades_path.resolve()}")
    print(f"SUMMARY_FILE={summary_path.resolve()}")


if __name__ == "__main__":
    main()
