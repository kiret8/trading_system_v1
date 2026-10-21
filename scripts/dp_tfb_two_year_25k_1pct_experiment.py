from __future__ import annotations

import argparse
import hashlib
import subprocess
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
from trading_system.fundamental.replay import prepare_daily_context, prepare_news_events
from trading_system.strategy_v33.trend_following_breakout import (
    TrendFollowingBreakoutConfig,
    attach_fundamental_context,
    d1_regime_table,
    generate_signals,
    h4_breakout_table,
)

START = pd.Timestamp("2024-09-10T00:00:00Z")
MID = pd.Timestamp("2025-09-10T00:00:00Z")
END = pd.Timestamp("2026-09-10T00:00:00Z")
INITIAL_CAPITAL = 25_000.0
RISK_FRACTION = 0.01
AGGREGATE_OPEN_RISK_CAP = 0.04
ENTRY_SLIPPAGE_PRICE = 0.02
DP_STRATEGY = "david_paul_reverse_divergence"
TFB_STRATEGY = engine.BREAKOUT_NAME
STRATEGIES = (DP_STRATEGY, TFB_STRATEGY)
EXPERIMENT_ID = "dp_tfb_two_year_25k_1pct_risk_cap4_20240910_20260910"


def default_data_root() -> Path:
    shared_repo_data = ROOT.parents[1] / "trading_system_v1" / "data"
    return shared_repo_data if shared_repo_data.is_dir() else ROOT / "data"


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


def build_execution_config() -> engine.SharedExecutionConfig:
    """Fixed 1% per-entry risk with the existing 4% aggregate open-risk cap."""
    return engine.SharedExecutionConfig(
        initial_capital=INITIAL_CAPITAL,
        risk_fraction=RISK_FRACTION,
        risk_tiers=(RISK_FRACTION,),
        max_total_open_risk=AGGREGATE_OPEN_RISK_CAP,
        entry_slippage_price=ENTRY_SLIPPAGE_PRICE,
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


def yearly_windows() -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    return [
        ("year_1_2024-09-10_to_2025-09-10", START, MID),
        ("year_2_2025-09-10_to_2026-09-10", MID, END),
    ]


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
    parser = argparse.ArgumentParser(
        description=(
            "Two-year continuous portfolio replay using only David Paul and Trend Following "
            "Breakout, with $25,000 starting equity and fixed 1% risk per entry."
        )
    )
    parser.add_argument("--data-root", type=Path, default=default_data_root())
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--news-path", type=Path, default=None)
    parser.add_argument("--daily-context-path", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="New output directory. Must not already exist; defaults to a timestamped outputs/ directory.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    data_root = args.data_root.expanduser().resolve()
    input_dir = (
        args.input_dir.expanduser().resolve()
        if args.input_dir
        else data_root / "processed" / "live_mt5_reference_period"
    )
    news_path = (
        args.news_path.expanduser().resolve()
        if args.news_path
        else data_root / "processed" / "fundamental" / "news_events_true_replay.parquet"
    )
    daily_context_path = (
        args.daily_context_path.expanduser().resolve()
        if args.daily_context_path
        else data_root / "processed" / "fundamental" / "gdelt_daily_context.parquet"
    )

    generator_path = ROOT / "scripts" / "simulate_final_causal_portfolio_backtest.py"
    if not generator_path.is_file():
        raise FileNotFoundError(f"Cannot find the causal plan generator: {generator_path}")
    for path in (news_path, daily_context_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required causal context input is missing: {path}")

    data_coverage: dict[str, Any] = {}
    for timeframe in ("M1", "M5", "M15", "H1", "H4", "D1"):
        data_coverage[timeframe] = _coverage(
            input_dir / f"XAUUSD_{timeframe}.parquet",
            start=START,
            end=END,
        )

    out_root = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else ROOT
        / "outputs"
        / f"{EXPERIMENT_ID}_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}"
    )
    if out_root.exists():
        raise FileExistsError(
            f"Output directory already exists: {out_root}. Choose another --output-dir; "
            "this runner never overwrites a previous experiment."
        )
    out_root.mkdir(parents=True, exist_ok=False)
    plan_generation_dir = out_root / "plan_generation"

    generator_command = [
        sys.executable,
        str(generator_path),
        "--input-dir",
        str(input_dir),
        "--start",
        START.isoformat(),
        "--end",
        END.isoformat(),
        "--initial-capital",
        f"{INITIAL_CAPITAL:g}",
        "--risk-fraction",
        f"{RISK_FRACTION:g}",
        "--max-total-open-risk",
        f"{AGGREGATE_OPEN_RISK_CAP:g}",
        "--entry-slippage",
        f"{ENTRY_SLIPPAGE_PRICE:g}",
        "--spread-model",
        "standard-12-14",
        "--news-path",
        str(news_path),
        "--daily-context-path",
        str(daily_context_path),
        "--output-dir",
        str(plan_generation_dir),
        "--plans-only",
    ]
    print("PHASE 1/2: Generate causal production plans for the complete two-year window.", flush=True)
    print("The generator creates a plan artifact; its PA/trendline trade results are not part of this test.", flush=True)
    print("COMMAND=" + subprocess.list2cmdline(generator_command), flush=True)
    completed = subprocess.run(generator_command, cwd=ROOT, check=False)
    if completed.returncode != 0:
        raise SystemExit(
            f"Causal plan generation failed with exit code {completed.returncode}. "
            f"Partial files, if any, were preserved in {out_root}."
        )

    plans_path = plan_generation_dir / "generated_production_trade_plans.parquet"
    if not plans_path.is_file():
        raise FileNotFoundError(f"Plan generator did not create the expected artifact: {plans_path}")
    all_plans = pd.read_parquet(plans_path)
    dp_plans = select_david_paul_plans(all_plans, start=START, end=END)
    dp_counts = {
        label: int(
            (
                dp_plans["entry_time"].ge(start)
                & dp_plans["entry_time"].lt(end)
            ).sum()
        )
        for label, start, end in yearly_windows()
    }
    if any(count == 0 for count in dp_counts.values()):
        raise RuntimeError(
            "At least one annual slice has zero David Paul plans. "
            f"Counts by period: {dp_counts}. Inspect the generated plans and data coverage before trusting results."
        )

    m1_path = input_dir / "XAUUSD_M1.parquet"
    h4_path = input_dir / "XAUUSD_H4.parquet"
    d1_path = input_dir / "XAUUSD_D1.parquet"
    m1 = pd.read_parquet(m1_path)
    m1["timestamp"] = pd.to_datetime(m1["timestamp"], utc=True, errors="raise")
    m1["spread"] = engine.standard_account_spread_points(m1["timestamp"])

    h4 = pd.read_parquet(h4_path)
    d1 = pd.read_parquet(d1_path)
    for frame in (h4, d1):
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="raise")
    h4 = h4.loc[h4["timestamp"].lt(END)].copy()
    d1 = d1.loc[d1["timestamp"].lt(END)].copy()

    news = prepare_news_events(pd.read_parquet(news_path))
    daily_context = prepare_daily_context(pd.read_parquet(daily_context_path))
    if news.empty:
        raise RuntimeError(f"Prepared causal news table is empty: {news_path}")
    if daily_context.empty:
        raise RuntimeError(f"Prepared daily context table is empty: {daily_context_path}")

    breakout_config = TrendFollowingBreakoutConfig(
        initial_capital=INITIAL_CAPITAL,
        risk_fraction=RISK_FRACTION,
        max_total_open_risk=AGGREGATE_OPEN_RISK_CAP,
        max_open_positions=1,
        entry_locks_enabled=True,
        entry_slippage_price=ENTRY_SLIPPAGE_PRICE,
        commission_rate_override=None,
    )
    d1_table = d1_regime_table(d1, breakout_config)
    h4_table = h4_breakout_table(h4, breakout_config)
    breakout_signals, breakout_signal_stats = generate_signals(
        d1_table, h4_table, start=START, end=END
    )
    breakout_signals = attach_fundamental_context(
        breakout_signals,
        news,
        daily_context=daily_context,
        lookback_hours=72,
    )

    # The reused research event loop reads these globals for temporal filtering/monthly rows.
    engine.START = START
    engine.END = END
    engine.STRATEGY_ORDER = STRATEGIES
    execution_config = build_execution_config()

    print("PHASE 2/2: Replay only David Paul + Trend Following Breakout.", flush=True)
    equity, trades, replay_result = engine.run_shared_replay(
        dp_plans,
        breakout_signals,
        m1=m1,
        h4_atr=h4_table[["close_time", "atr"]],
        news_events=news,
        config=execution_config,
        strategies=set(STRATEGIES),
    )
    portfolio_metrics = engine._max_metrics(equity, trades, INITIAL_CAPITAL)
    engine._flatten_skips(portfolio_metrics)
    portfolio_metrics.update(
        {
            "initial_capital": INITIAL_CAPITAL,
            "risk_fraction_per_trade": RISK_FRACTION,
            "risk_tiers": [RISK_FRACTION],
            "risk_policy": "strict_fixed_risk_no_escalation",
            "aggregate_open_risk_cap_fraction": AGGREGATE_OPEN_RISK_CAP,
            "strategies_in_test": list(STRATEGIES),
        }
    )
    strategy_metrics = _strategy_rows(trades)
    monthly_rows = engine._monthly_rows(
        trades,
        config_id=EXPERIMENT_ID,
        run_type="combined",
        strategy="combined",
    )
    for strategy in STRATEGIES:
        monthly_rows.extend(
            engine._monthly_rows(
                trades.loc[trades["strategy"].astype(str).eq(strategy)].copy(),
                config_id=EXPERIMENT_ID,
                run_type="combined_contribution",
                strategy=strategy,
            )
        )
    yearly_metrics = _yearly_rows(trades)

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

    input_paths = {
        "generated_production_plans": plans_path,
        "m1": m1_path,
        "d1": d1_path,
        "h4": h4_path,
        "news": news_path,
        "daily_context": daily_context_path,
    }
    code_paths = (
        Path(__file__),
        generator_path,
        ROOT / "scripts" / "combined_pa_no_h1_rejection_dp_tfb_experiment.py",
        ROOT / "src" / "trading_system" / "backtesting" / "portfolio.py",
        ROOT / "src" / "trading_system" / "strategy_v33" / "orchestrator.py",
        ROOT / "src" / "trading_system" / "strategy_v33" / "trend_following_breakout.py",
        ROOT / "src" / "trading_system" / "fundamental" / "replay.py",
    )
    manifest: dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "status": "completed",
        "period": {"start_inclusive": START.isoformat(), "end_exclusive": END.isoformat()},
        "annual_slices": [
            {
                "label": label,
                "start_inclusive": start.isoformat(),
                "end_exclusive": end.isoformat(),
                "dp_plan_count": dp_counts[label],
                "account_resets": False,
            }
            for label, start, end in yearly_windows()
        ],
        "configuration": {
            "symbol": "XAUUSD",
            "initial_capital": INITIAL_CAPITAL,
            "risk_fraction_per_trade": RISK_FRACTION,
            "risk_tiers": [RISK_FRACTION],
            "risk_policy": "strict_fixed_risk_no_escalation",
            "aggregate_open_risk_cap": AGGREGATE_OPEN_RISK_CAP,
            "strategies_in_test": list(STRATEGIES),
            "price_action_included": False,
            "trendline_break_included": False,
            "spread_model": "standard-12-14",
            "entry_slippage_price": ENTRY_SLIPPAGE_PRICE,
            "commission_rate_override": None,
            "commission_schedule": "existing historical portfolio schedule",
            "breakout_max_concurrent_positions": 1,
            "sizing_basis": "marked equity immediately before each entry; exactly one risk tier at 1%",
            "annual_metrics_basis": "closed trades grouped by exit_time; account equity is continuous across the boundary",
        },
        "data_coverage": data_coverage,
        "plan_counts": {
            "all_generated_production_plans": int(len(all_plans)),
            "david_paul_plans_used": int(len(dp_plans)),
            "plans_from_other_strategies_excluded": int(len(all_plans) - len(dp_plans)),
            "david_paul_plan_counts_by_year": dp_counts,
            "breakout_signals_generated": int(len(breakout_signals)),
            "breakout_signal_statistics": breakout_signal_stats,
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
        "plan_generation_command": generator_command,
        "plan_generation_mode": "plans-only; no portfolio simulation of generated PA/trendline plans",
        "plan_generation_trade_results_used_for_test": False,
        "portfolio_metrics": portfolio_metrics,
        "strategy_metrics": strategy_metrics,
        "replay_result": replay_result,
        "outputs": [
            "equity_curve_m1.csv",
            "trade_log.csv",
            "trade_log_dp.csv",
            "trade_log_tfb.csv",
            "strategy_metrics.csv",
            "monthly_performance.csv",
            "yearly_performance.csv",
            "report.md",
            "run_manifest.json",
        ],
    }
    engine._atomic_json(out_root / "run_manifest.json", manifest)

    report = [
        "# Two-year DP + TFB portfolio experiment",
        "",
        f"- Period: **{START.isoformat()}** to **{END.isoformat()}** (end exclusive).",
        f"- Initial capital: **USD {INITIAL_CAPITAL:,.2f}**.",
        f"- Risk per trade: **{RISK_FRACTION:.2%} fixed**, no adaptive escalation.",
        f"- Aggregate open-risk cap: **{AGGREGATE_OPEN_RISK_CAP:.2%}**.",
        "- Strategies: **David Paul Reverse Divergence + Trend Following Breakout only**.",
        "- Price Action and Trendline Break trades are excluded from the tested portfolio.",
        "- The account runs continuously across both annual slices; capital is not reset at the year boundary.",
        "- Annual summaries assign closed trades by exit time. Full methodology and input hashes are in **run_manifest.json**.",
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
        f"| Skipped by aggregate risk cap | {portfolio_metrics.get('skips_risk_cap', 0):,} |",
        "",
        "## Strategy contribution",
        "",
        "| Strategy | Closed trades | Net P/L | Win rate | Profit factor | Expectancy (R) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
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
            "See yearly_performance.csv. These are exit-time attribution slices of one continuous account, not two independent account resets.",
            "",
            "## Notes",
            "",
            "- Causal plan generation can emit other production strategy plans as intermediate artifacts, but the measured portfolio replay receives only David Paul plans and TFB signals; the generator is in plans-only mode and does not simulate a PA/trendline portfolio.",
            "- Spread, slippage, historical commissions, scheduled-news locks/exits, session restrictions, weekend exits, minimum lot constraints, and the existing M1 execution engine are retained.",
            "- The aggregate open-risk cap is separate from the 1% per-trade sizing rule and is fixed at 4% for this run.",
            "- This is a backtest, not evidence of live-trading profitability or margin safety; broker margin/stop-out is not modeled by the reused research engine.",
            "",
            f"Output directory: {out_root.resolve()}",
            "",
        ]
    )
    (out_root / "report.md").write_text("\n".join(report), encoding="utf-8")

    print("\n=== TWO-YEAR DP + TFB RESULTS ===")
    print(f"PERIOD={START.isoformat()} -> {END.isoformat()} (end-exclusive)")
    print(f"INITIAL_CAPITAL=USD {INITIAL_CAPITAL:,.2f}")
    print(f"RISK_PER_TRADE={RISK_FRACTION:.2%}; AGGREGATE_OPEN_RISK_CAP={AGGREGATE_OPEN_RISK_CAP:.2%}")
    print(f"DP_PLANS={len(dp_plans):,}; TFB_SIGNALS={len(breakout_signals):,}")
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
    print(f"OUTPUT_DIR={out_root.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
