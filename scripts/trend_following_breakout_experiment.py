"""Annual experiment for TrendFollowingBreakoutStrategy with soft fundamentals.

Runs the baseline technical strategy on its own M1 execution loop. It does not
run the optional opposite-D1 exit variant and does not touch the PA/Trendline/DP
annual replay, the Phase 7C collector or any existing results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trading_system.backtesting.portfolio import standard_account_spread_points  # noqa: E402
from trading_system.strategy_v33.trend_following_breakout import (  # noqa: E402
    STRATEGY_NAME,
    VARIANT_TRAILING_ONLY,
    TrendFollowingBreakoutConfig,
    attach_fundamental_context,
    compute_metrics,
    d1_regime_table,
    generate_signals,
    h4_breakout_table,
    map_signal_to_m1,
    simulate_trend_following,
)

# Pure baseline run: D1 is the entry-regime filter; exits are initial SL + trailing SL only.
VARIANTS = (VARIANT_TRAILING_ONLY,)
PROTECTED = (
    "src/trading_system/backtesting/portfolio.py",
    "src/trading_system/strategy_v33/orchestrator.py",
)
INPUTS = {
    "d1": "data/processed/live_mt5_reference_period/XAUUSD_D1.parquet",
    "h4": "data/processed/live_mt5_reference_period/XAUUSD_H4.parquet",
    "m1": "data/processed/live_mt5_reference_period/XAUUSD_M1.parquet",
    "news": "data/processed/fundamental/news_events_true_replay.parquet",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], cwd=ROOT, text=True, capture_output=True, check=True
        ).stdout.strip()
    except Exception:
        return None


def compress_equity(equity: pd.DataFrame) -> pd.DataFrame:
    """Drop M1 rows that repeat the previous state; drawdown/peak are unaffected."""
    cols = ["balance", "equity", "equity_adverse", "open_positions"]
    changed = (equity[cols] != equity[cols].shift()).any(axis=1)
    changed.iloc[[0, -1]] = True
    return equity[changed]


def monthly_rows(variant: str, trades: pd.DataFrame, equity: pd.DataFrame, start: pd.Timestamp,
                 end: pd.Timestamp) -> list[dict[str, Any]]:
    closed = trades[trades["status"] == "closed"].copy() if not trades.empty else trades
    if len(closed):
        closed["month"] = pd.to_datetime(closed["exit_time"], utc=True).dt.strftime("%Y-%m")
        closed["pnl"] = pd.to_numeric(closed["pnl"])
    eq = equity.assign(month=equity["timestamp"].dt.strftime("%Y-%m"))
    rows = []
    for period in pd.period_range(start, end - pd.Timedelta(seconds=1), freq="M"):
        month = str(period)
        g = closed[closed["month"] == month] if len(closed) else closed
        pnl = g["pnl"] if len(g) else pd.Series(dtype=float)
        loss = float(-pnl[pnl < 0].sum())
        month_eq = eq[eq["month"] == month]
        rows.append(
            {
                "variant": variant,
                "month": month,
                "closed_trades": int(len(g)),
                "wins": int((pnl > 0).sum()),
                "losses": int((pnl < 0).sum()),
                "net_pnl": float(pnl.sum()),
                "profit_factor": float(pnl[pnl > 0].sum() / loss) if loss > 0 else None,
                "month_end_equity": float(month_eq["equity"].iloc[-1]) if len(month_eq) else None,
            }
        )
    return rows


README = """# TrendFollowingBreakoutStrategy — soft fundamentals / unrestricted annual experiment

Period: {start} <= t < {end} (UTC), XAUUSD, initial balance $10,000. Only the baseline trailing-stop strategy is run.
The output is an exploratory historical simulation, not proof of future profitability.

## Technical strategy (signal generation is unchanged)
- Use the last completed D1 bar: close above/below EMA200, with EMA200 rising/falling versus 20 D1 bars earlier. Otherwise neutral = no technical signal.
- Use a completed H4 breakout beyond the previous 20 completed H4 bars (signal bar excluded), aligned with the D1 regime.
- ATR(20) is Wilder-smoothed on H4. Initial SL is 2 x signal ATR from the actual simulated entry; there is no fixed TP.
- A trailing stop at 3 x the latest completed H4 ATR ratchets only in the profitable direction. A stop tightened by an M1 bar becomes active from the next M1 bar.
- Entry is the first available M1 open at/after the H4 signal close. Spread and {slip} adverse price-unit entry slippage are simulated.
- Stop gaps fill at the M1 open; the simulation cannot reconstruct the intraminute path of prices.

## Risk / portfolio rules for this experiment
- Planned risk per position is 1% of the realized account balance immediately before entry, not floating equity and not a fixed lot.
- Volume is calculated from entry-to-initial-stop distance, contract size and estimated entry/stop commissions. Commission sizing uses the higher scheduled rate.
- If the minimum volume step would risk more than 1% of that balance, the signal is skipped. There is no larger-risk fallback.
- No maximum open-position count, no aggregate portfolio-risk cap, and no margin cap/model.
- No session, weekend, rollover or scheduled-news entry locks. There are no forced exits for news/weekends and no rollover stop suspension. The ordinary stop/trailing-stop stays active.
- Gaps, spread, commissions and slippage can make actual losses exceed planned risk; 1% is a sizing budget, not a guaranteed maximum loss.

## Fundamentals: soft context, never an entry gate
At each completed-H4 signal timestamp, the runner computes a causal snapshot from only news/context published and available by that time, using the existing `snapshot_at` and macro-state pipeline. It logs:
- a 0–100 fundamental family score and whether it was actually available;
- gold/USD directional bias and supportive / conflicting / neutral alignment against the technical direction;
- geopolitical risk, inflation pressure, monetary-policy bias, energy pressure, macro confidence/conflict, gold score and high-impact-event count;
- the topics seen in the causal lookback and up to five recent available news headlines/summaries;
- whether the existing scheduled-news window evaluator would have been active, for descriptive analysis only.

None of those fundamental fields blocks, delays, creates or reverses a technical signal. The score/alignment is telemetry for post-run analysis; there is no fundamental hard filter or score threshold in the entry logic. Snapshots are timestamped at signal time to avoid lookahead. If no news has become available yet, the snapshot is marked unavailable, the score uses a neutral 50 baseline, and this does not veto a signal. An optional daily GDELT/geopolitical context parquet is loaded if found or supplied with `--daily-context`.

## Exit logic
Only the baseline `trailing_stop_only` variant is run: initial stop and trailing stop manage exits. The optional opposite-D1 exit variant is deliberately excluded from this experiment, so no extra regime-flip exit rule is layered onto the strategy.

## Execution / data cautions
- M1 approximation rather than tick replay; bar timestamp is the open, and data is usable from the calculated close timestamp.
- The spread series is deterministically generated as 12/13/14 points; source parquet is not modified.
- D1/H4 history before the test start warms up the indicators.
- Positions open at the end are marked `open_at_end` and excluded from closed-trade metrics.
- No intrabar ordering, latency, liquidity, margin-call, financing or broker execution model is present. Inspect drawdown and gaps as carefully as P/L.
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(ROOT / "data"),
                    help="Directory holding processed/... inputs (the worktree itself has no data folder).")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "trend_following_breakout_soft_fundamentals_unrestricted_1pct_balance_20250910_20260910"))
    ap.add_argument("--daily-context", default=None,
                    help="Optional causal daily geopolitical/GDELT context parquet. Auto-discovered under data/processed/fundamental if omitted.")
    ap.add_argument("--fundamental-lookback-hours", type=int, default=72,
                    help="Causal news context lookback for each signal (default: 72 hours).")
    ap.add_argument("--risk-fraction", type=float, default=0.01,
                    help="Planned risk fraction of realized balance at entry (default: 0.01).")
    ap.add_argument("--start", default="2025-09-10T00:00:00Z")
    ap.add_argument("--end", default="2026-09-10T00:00:00Z")
    args = ap.parse_args()

    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root).resolve()
    paths = {k: data_root / Path(v).relative_to("data") for k, v in INPUTS.items()}
    daily_context_path: Path | None = None
    if args.daily_context:
        daily_context_path = Path(args.daily_context).resolve()
        if not daily_context_path.is_file():
            raise FileNotFoundError(f"daily_context: {daily_context_path}")
    else:
        fundamental_dir = data_root / "processed" / "fundamental"
        if fundamental_dir.is_dir():
            candidates = sorted({
                *fundamental_dir.glob("*daily*context*.parquet"),
                *fundamental_dir.glob("*gdelt*daily*.parquet"),
                *fundamental_dir.glob("*daily*gdelt*.parquet"),
                *fundamental_dir.glob("*geopolitic*daily*.parquet"),
                *fundamental_dir.glob("*daily*geopolitic*.parquet"),
            })
            candidates = [p for p in candidates if p.name != Path(INPUTS["news"]).name]
            if candidates:
                daily_context_path = candidates[0]
    manifest: dict[str, Any] = {
        "strategy": STRATEGY_NAME,
        "experiment_design": "soft_fundamentals_unrestricted_entries_balance_based_1pct_risk",
        "status": "failed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "period": {"start": start.isoformat(), "end_exclusive": end.isoformat()},
        "git": {
            "commit": git("rev-parse", "HEAD"),
            "branch": git("branch", "--show-current"),
            "status_at_start": (git("status", "--short") or "").splitlines(),
        },
        "environment": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__},
    }
    try:
        for name, p in paths.items():
            if not p.is_file():
                raise FileNotFoundError(f"{name}: {p}")
        manifest["inputs"] = {k: {"path": str(p), "sha256": sha256_file(p)} for k, p in paths.items()}
        if daily_context_path is not None:
            manifest["inputs"]["daily_context"] = {
                "path": str(daily_context_path), "sha256": sha256_file(daily_context_path)
            }

        d1 = pd.read_parquet(paths["d1"])
        h4 = pd.read_parquet(paths["h4"])
        m1 = pd.read_parquet(paths["m1"])
        news = pd.read_parquet(paths["news"])
        daily_context = pd.read_parquet(daily_context_path) if daily_context_path is not None else None
        for frame in (d1, h4, m1):
            frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
        d1, h4 = d1[d1["timestamp"] < end], h4[h4["timestamp"] < end]
        m1 = m1[(m1["timestamp"] >= start) & (m1["timestamp"] < end)].reset_index(drop=True)
        if m1.empty:
            raise ValueError("no M1 data in period")
        m1["spread"] = standard_account_spread_points(m1["timestamp"])  # source parquet is untouched
        manifest["row_counts"] = {
            "d1": len(d1), "h4": len(h4), "m1_in_period": len(m1), "news": len(news),
            "daily_context": len(daily_context) if daily_context is not None else 0,
        }

        base_cfg = TrendFollowingBreakoutConfig(
            risk_fraction=args.risk_fraction,
            max_open_positions=None,
            max_total_open_risk=None,
            entry_locks_enabled=False,
        )
        d1_table = d1_regime_table(d1, base_cfg)
        h4_table = h4_breakout_table(h4, base_cfg)
        signals, signal_stats = generate_signals(d1_table, h4_table, start=start, end=end)
        signals = attach_fundamental_context(
            signals, news, daily_context=daily_context,
            lookback_hours=args.fundamental_lookback_hours,
        )
        signals["entry_m1_time"] = [
            (m1["timestamp"].iloc[i] if (i := map_signal_to_m1(m1["timestamp"], t)) is not None else pd.NaT)
            for t in signals["signal_time"]
        ]
        signals.to_csv(out / "signals.csv", index=False)
        manifest["signal_stats"] = signal_stats
        manifest["fundamental_signal_summary"] = {
            "signals": int(len(signals)),
            "available": int(signals["fundamental_available"].fillna(False).astype(bool).sum()) if len(signals) else 0,
            "unavailable": int((~signals["fundamental_available"].fillna(False).astype(bool)).sum()) if len(signals) else 0,
            "alignment_counts": signals["fundamental_alignment"].value_counts(dropna=False).to_dict() if len(signals) else {},
            "gold_bias_counts": signals["fundamental_gold_bias"].value_counts(dropna=False).to_dict() if len(signals) else {},
            "mean_score_when_available": float(signals.loc[signals["fundamental_score_available"].fillna(False).astype(bool), "fundamental_score"].mean()) if len(signals) and signals["fundamental_score_available"].fillna(False).astype(bool).any() else None,
            "lookback_hours": int(args.fundamental_lookback_hours),
            "daily_context_loaded": daily_context_path is not None,
        }
        manifest["regime_counts_d1_bars_in_period"] = (
            d1_table[d1_table["timestamp"] >= start]["regime"].value_counts().to_dict()
        )

        all_metrics, monthly = [], []
        for name in VARIANTS:
            cfg = base_cfg.variant(name)
            equity, trades, decisions, result = simulate_trend_following(
                signals, m1=m1, h4_atr=h4_table[["close_time", "atr"]],
                d1_regimes=d1_table[["close_time", "regime"]], news_events=news, config=cfg,
            )
            metrics = compute_metrics(
                variant=name, signals_count=len(signals), decisions=decisions, trades=trades,
                equity=equity, initial_capital=cfg.initial_capital,
            )
            metrics["rollover_stop_suspensions"] = int(result["rollover_stop_suspensions"])
            metrics["news_force_closes"] = int(result["news_force_closes"])
            metrics["weekend_force_closes"] = int(result["weekend_force_closes"])
            metrics["max_open_positions_observed"] = int(result["max_open_positions_observed"])
            metrics["max_open_risk_amount_observed"] = float(result["max_open_risk_amount_observed"])
            metrics["max_open_risk_fraction_at_entry_check"] = float(
                result["max_open_risk_fraction_at_entry_check"]
            )
            metrics["portfolio_risk_cap_rejections"] = int(result["portfolio_risk_cap_rejections"])
            metrics["entry_locks_enabled"] = bool(result["entry_locks_enabled"])
            metrics["max_open_positions_limit"] = result["max_open_positions_limit"]
            metrics["max_total_open_risk_limit"] = result["max_total_open_risk_limit"]
            metrics["risk_fraction_per_position"] = float(result["risk_fraction_per_position"])
            metrics["fundamental_signal_summary"] = manifest["fundamental_signal_summary"]
            d = out / name
            d.mkdir(exist_ok=True)
            trades.to_csv(d / "trade_log.csv", index=False)
            compress_equity(equity).to_csv(d / "equity_curve.csv", index=False)
            decisions.to_csv(d / "signal_decisions.csv", index=False)
            (d / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
            all_metrics.append(metrics)
            monthly += monthly_rows(name, trades, equity, start, end)
            print(f"{name}: signals={metrics['plans_signals']} opened={metrics['opened_trades']} "
                  f"closed={metrics['closed_trades']} net={metrics['net_pnl_closed']:.2f} "
                  f"final_equity={metrics['final_equity']:.2f} dd%={metrics['max_drawdown_pct']:.4f} "
                  f"max_positions={metrics['max_open_positions_observed']} "
                  f"max_reserved_risk={metrics['max_open_risk_fraction_at_entry_check']:.2%} "
                  f"risk_cap_skips={metrics['portfolio_risk_cap_rejections']}")

        flat = [{**m, "skipped_by_reason": json.dumps(m["skipped_by_reason"], sort_keys=True),
                 "exit_reasons": json.dumps(m["exit_reasons"], sort_keys=True)} for m in all_metrics]
        pd.DataFrame(flat).to_csv(out / "variant_comparison.csv", index=False)
        pd.DataFrame(monthly).to_csv(out / "monthly_performance.csv", index=False)
        (out / "README.md").write_text(
            README.format(
                start=start.isoformat(), end=end.isoformat(), slip=base_cfg.entry_slippage_price,
            ),
            encoding="utf-8",
        )

        manifest["configuration"] = asdict(base_cfg)
        manifest["requested_portfolio_limits"] = {
            "max_open_positions": None,
            "max_total_open_risk": None,
            "entry_locks_enabled": False,
            "risk_fraction_of_realized_balance_per_position": base_cfg.risk_fraction,
        }
        manifest["protected_files"] = {
            p: {"sha256": sha256_file(ROOT / p), "modified_vs_HEAD": bool(git("diff", "HEAD", "--", p))}
            for p in PROTECTED
        }
        manifest["status"] = "completed"
        manifest["outputs"] = {
            p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file()
        }
        return 0
    except Exception as exc:
        manifest["error"] = "".join(traceback.format_exception(exc))
        print(manifest["error"], file=sys.stderr)
        return 1
    finally:
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
