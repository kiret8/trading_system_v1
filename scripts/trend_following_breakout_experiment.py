"""Annual experiment for TrendFollowingBreakoutStrategy (two independent variants).

Runs only the new strategy on its own M1 execution loop. It does not touch the
PA/Trendline/DP annual replay, the Phase 7C collector or any existing results.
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
    VARIANT_OPPOSITE_D1,
    VARIANT_TRAILING_ONLY,
    TrendFollowingBreakoutConfig,
    compute_metrics,
    d1_regime_table,
    generate_signals,
    h4_breakout_table,
    map_signal_to_m1,
    simulate_trend_following,
)

VARIANTS = (VARIANT_TRAILING_ONLY, VARIANT_OPPOSITE_D1)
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


README = """# TrendFollowingBreakoutStrategy - annual experiment

Period: {start} <= t < {end} (UTC), XAUUSD, initial capital $10,000. Two independent runs over identical data:
`trailing_stop_only` and `exit_on_opposite_d1_regime`. Results are never mixed; see `variant_comparison.csv`.
This run is a single-instrument, single-path historical simulation: not validation, not proof of edge.

## Rules implemented
- D1 regime: last COMPLETED D1 close above/below EMA200 (SMA-seeded) and EMA200 above/below its value 20 D1 bars earlier.
  Otherwise neutral = no entry.
- H4 signal: completed H4 close above the highest high / below the lowest low of the PREVIOUS 20 completed H4 bars
  (the signal bar is excluded). Long only in bullish, short only in bearish regime.
- ATR(20) on H4, Wilder smoothing, seeded with the mean of the first 20 true ranges.
- Entry: first M1 bar opening at/after the H4 close. Long fills at Ask (= Bid + spread) + slippage; short at Bid - slippage.
- Initial SL = 2 x signal-bar ATR(20) from the real execution entry. No fixed TP.
- Trailing: long `max(prev_SL, highest_high_since_entry - 3 x latest_completed_H4_ATR)`, short mirrored. It only
  ratchets; it never widens the initial risk. A stop tightened by an M1 bar is active from the NEXT M1 bar.
  Highs/lows are Bid-series M1 values (including the entry bar).
- Rollover (Europe/Skopje 22:45-00:15): the SL and trailing stop remain continuously active. Rollover only blocks new entries.
- Same-candle double touch: STOP FIRST. Gap through the stop fills at the M1 open.
- Risk per position: at most 1% of current equity, including stop-distance risk and estimated entry/stop commissions;
  spread/slippage is reflected in the execution entry. Commission sizing uses the higher schedule rate. If the minimum
  lot exceeds the 1% budget the signal is skipped. There is NO 1.5%/2% fallback.
- Portfolio exposure: up to {max_positions} simultaneous positions, with a 4% aggregate open-risk cap. At each entry,
  the sum of reserved initial risks (including estimated commissions, even after a trailing stop tightens) plus the
  candidate risk must not exceed 4% of current marked equity. If the cap would be exceeded, the entry is skipped.
  Existing positions are not forcibly closed if equity later declines; the cap blocks further entries until capacity
  is available. No margin model is included.
- Entry locks (existing rules): daily rollover, outside the Skopje session/weekend, scheduled USD high-impact news
  T-15..T+15. A signal whose entry M1 falls inside a lock is skipped (not deferred), including H4 closes at the
  daily boundary. Existing positions are NOT force-closed for news or weekends; the normal SL/trailing SL remains
  active and can close a position at the first available M1 bar (including a gap after the weekend). In the
  trailing_stop_only variant, positions may stay open across Friday/weekend and news; in the
  exit_on_opposite_d1_regime variant, the opposing completed D1-regime rule remains an ordinary strategy exit.
  Commission schedule (5e-6 before 2025-09-29, 7e-6 after, on notional, at entry and exit) is kept.
- Spread: `standard_account_spread_points` (12/13/14 points); the source parquet is not modified.
- Entry slippage: ${slip} adverse price units, entry only (as in the existing engine configuration used by recent experiments).

## Variant 2 (`exit_on_opposite_d1_regime`)
Besides the trailing stop, the position is closed at the first M1 open at/after the close of a D1 bar whose regime is
strictly opposite (long vs bearish, short vs bullish). A neutral regime does NOT close the position.
That first M1 may fall inside the rollover window; it is still used as the first available open.

## Timestamp convention
D1/H4/M1 `timestamp` is the bar OPEN time (verified against M1 aggregation). A bar is usable from
`close_time = min(open + period, next_open)`. The existing replay stamps plans with the M5 bar open time
and the bar close price; this strategy deliberately does not copy that.

## Limitations
- M1 approximation, not tick-by-tick; the intrabar order of high/low is unknown (STOP FIRST is conservative).
- Gaps and slippage (including gaps after a weekend) can make realised loss exceed the 1% planned risk. SL remains active through rollover. No forced news/weekend exits are simulated; an M1 simulation cannot model broker-side latency or exact intraminute price paths.
- Equity drawdown uses an intrabar adverse mark (long Low, short High + spread) against the running peak including the
  initial capital; `max_drawdown_pct` is the true minimum of equity/peak - 1, `final_equity` is close-marked.
- `equity_curve.csv` keeps only rows where balance/equity/open-position state changed.
- R multiples use net P/L over the initial price risk (|entry - initial SL| x lots x contract size).
- Positions still open at the end of the period are reported as `open_at_end` and excluded from closed-trade stats.
- No lot maximum or margin model; EMA200/ATR warm up on history before the period start.
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(ROOT / "data"),
                    help="Directory holding processed/... inputs (the worktree itself has no data folder).")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "trend_following_breakout_no_forced_exits_4pos_4pct_risk_20250910_20260910"))
    ap.add_argument("--max-open-positions", type=int, default=4,
                    help="Maximum simultaneous positions (default: 4).")
    ap.add_argument("--max-total-open-risk", type=float, default=0.04,
                    help="Maximum reserved open risk as a fraction of current equity (default: 0.04).")
    ap.add_argument("--start", default="2025-09-10T00:00:00Z")
    ap.add_argument("--end", default="2026-09-10T00:00:00Z")
    args = ap.parse_args()

    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root).resolve()
    paths = {k: data_root / Path(v).relative_to("data") for k, v in INPUTS.items()}
    manifest: dict[str, Any] = {
        "strategy": STRATEGY_NAME,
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

        d1 = pd.read_parquet(paths["d1"])
        h4 = pd.read_parquet(paths["h4"])
        m1 = pd.read_parquet(paths["m1"])
        news = pd.read_parquet(paths["news"])
        for frame in (d1, h4, m1):
            frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
        d1, h4 = d1[d1["timestamp"] < end], h4[h4["timestamp"] < end]
        m1 = m1[(m1["timestamp"] >= start) & (m1["timestamp"] < end)].reset_index(drop=True)
        if m1.empty:
            raise ValueError("no M1 data in period")
        m1["spread"] = standard_account_spread_points(m1["timestamp"])  # source parquet is untouched
        manifest["row_counts"] = {"d1": len(d1), "h4": len(h4), "m1_in_period": len(m1), "news": len(news)}

        base_cfg = TrendFollowingBreakoutConfig(
            max_open_positions=args.max_open_positions,
            max_total_open_risk=args.max_total_open_risk,
        )
        d1_table = d1_regime_table(d1, base_cfg)
        h4_table = h4_breakout_table(h4, base_cfg)
        signals, signal_stats = generate_signals(d1_table, h4_table, start=start, end=end)
        signals["entry_m1_time"] = [
            (m1["timestamp"].iloc[i] if (i := map_signal_to_m1(m1["timestamp"], t)) is not None else pd.NaT)
            for t in signals["signal_time"]
        ]
        signals.to_csv(out / "signals.csv", index=False)
        manifest["signal_stats"] = signal_stats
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
                max_positions=base_cfg.max_open_positions,
            ),
            encoding="utf-8",
        )

        manifest["configuration"] = asdict(base_cfg)
        manifest["requested_portfolio_limits"] = {
            "max_open_positions": base_cfg.max_open_positions,
            "max_total_open_risk": base_cfg.max_total_open_risk,
            "risk_fraction_per_position": base_cfg.risk_fraction,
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
