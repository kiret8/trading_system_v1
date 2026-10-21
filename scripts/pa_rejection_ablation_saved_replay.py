from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PATTERNS = ("ENGULF", "REJECTION", "PINBAR", "OUTSIDE", "INSIDE_BREAK", "BREAK_RETEST")
EXPECTED_COMBINED = {
    "net_pnl": 6488.18,
    "profit_factor": 1.0541,
    "win_rate": 0.3818,
    "expectancy_r": 0.0441,
    "max_drawdown_pct": -0.4443,
}


def prepare_output_dir(out_dir: Path, *, overwrite: bool = False) -> None:
    """Create an output directory, refusing accidental reuse of prior run artifacts."""
    if out_dir.exists():
        if not out_dir.is_dir():
            raise NotADirectoryError(f"Output path exists but is not a directory: {out_dir}")
        if not overwrite:
            raise FileExistsError(
                f"Refusing to reuse existing output directory: {out_dir}. "
                "Choose a new --out path, or pass --overwrite to intentionally reuse it."
            )
    out_dir.mkdir(parents=True, exist_ok=overwrite)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_frame(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported input format: {path}")


def find_git_root(start: Path) -> Path:
    current = start.resolve()
    for candidate in (current, *current.parents):
        if (candidate / ".git").exists():
            return candidate
    raise FileNotFoundError(
        "Could not locate the repository root. Place this script under the repo's scripts/ folder."
    )


def git_value(root: Path, args: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args], cwd=root, text=True, capture_output=True, check=True
        )
        return completed.stdout.strip()
    except Exception:
        return None


def resolve_plan_path(root: Path, provided: str | None) -> Path:
    if provided:
        path = Path(provided).expanduser()
        if not path.is_absolute():
            path = root / path
        if not path.is_file():
            raise FileNotFoundError(f"Saved plans file not found: {path}")
        return path

    candidates = [
        Path(r"C:\Users\kiret\Downloads\phase7_quality_export\phase7c_final_plans_annual.csv"),
        root / "outputs" / "phase7c_final_plans_annual.csv",
        root / "outputs" / "phase6_final_annual_20250910_20260910" / "generated_production_trade_plans.parquet",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Could not find the annual saved plan artifact. Supply --plans with the exact canonical "
        "phase7c_final_plans_annual.csv or the equivalent verified saved plans file."
    )


def map_pa_origins(plan_ids: set[str], h1_path: Path) -> dict[str, dict[str, Any]]:
    """Invert the source-supported PA setup-ID form to recover the H1 origin family."""
    h1 = pd.read_parquet(h1_path, columns=["timestamp"])
    h1["timestamp"] = pd.to_datetime(h1["timestamp"], utc=True, errors="raise")
    found: dict[str, dict[str, Any]] = {}

    for timestamp in h1["timestamp"]:
        iso = pd.Timestamp(timestamp).isoformat()
        for direction in ("bullish", "bearish"):
            for pattern in PATTERNS:
                raw = f"price_action|{direction}|{iso}|H1:{iso}:{pattern}"
                setup_id = "PRIC_" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
                if setup_id in plan_ids:
                    found[setup_id] = {
                        "origin_pattern": pattern,
                        "origin_time": pd.Timestamp(timestamp).isoformat(),
                        "origin_direction": direction,
                    }

    missing = plan_ids - set(found)
    if missing:
        examples = ", ".join(sorted(missing)[:10])
        raise RuntimeError(
            f"Could only classify {len(found):,}/{len(plan_ids):,} PA origin IDs. "
            f"Examples not matched: {examples}. Stop: do not filter an incomplete taxonomy."
        )
    return found


def _number(series: pd.Series, default: float = 0.0) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(default)


def calculate_metrics(
    scenario: str,
    plans: pd.DataFrame,
    equity: pd.DataFrame,
    trades: pd.DataFrame,
    initial_capital: float,
) -> dict[str, Any]:
    status = trades.get("status", pd.Series(index=trades.index, dtype=object)).astype(str)
    closed = trades.loc[status.eq("closed")].copy()
    pnl = _number(closed.get("pnl", pd.Series(index=closed.index, dtype=float)))
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    gross_profit = float(wins.sum())
    gross_loss = float(abs(losses.sum()))
    pf = gross_profit / gross_loss if gross_loss > 0 else (float("inf") if gross_profit > 0 else None)
    win_rate = float((pnl > 0).mean()) if len(pnl) else None

    risk_col = "risk_amount" if "risk_amount" in closed.columns else None
    if risk_col:
        risk = _number(closed[risk_col])
        valid = risk > 0
        expectancy_r = float((pnl[valid] / risk[valid]).mean()) if valid.any() else None
    else:
        expectancy_r = None

    eq = equity.copy()
    time_col = "timestamp" if "timestamp" in eq.columns else (
        "time" if "time" in eq.columns else None
    )
    if "equity" in eq.columns and not eq.empty:
        e = _number(eq["equity"])
        peaks = e.cummax()
        dd_cash = e - peaks
        dd_pct = e / peaks.replace(0, np.nan) - 1.0
        dd_idx = int(dd_cash.idxmin())
        max_dd_cash = float(dd_cash.loc[dd_idx])
        max_dd_pct = float(dd_pct.loc[dd_cash.idxmin()])
        max_dd_time = str(eq.loc[dd_idx, time_col]) if time_col else str(dd_idx)
        final_equity = float(e.iloc[-1])
    else:
        max_dd_cash = None
        max_dd_pct = None
        max_dd_time = None
        final_equity = None

    final_balance = None
    if "balance" in eq.columns and not eq.empty:
        final_balance = float(_number(eq["balance"]).iloc[-1])

    resolutions = (
        closed["resolution"].astype(str).str.lower().value_counts().to_dict()
        if "resolution" in closed.columns
        else {}
    )
    reasons = (
        trades.loc[~status.isin(["closed", "open_at_end"]), "reason"]
        .astype(str).value_counts().to_dict()
        if "reason" in trades.columns
        else {}
    )

    metrics: dict[str, Any] = {
        "scenario": scenario,
        "plans_supplied": int(len(plans)),
        "trades_opened": int(status.isin(["closed", "open_at_end"]).sum()),
        "trades_closed": int(len(closed)),
        "open_at_end": int(status.eq("open_at_end").sum()),
        "wins": int((pnl > 0).sum()),
        "losses": int((pnl < 0).sum()),
        "win_rate": win_rate,
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "net_closed_pnl": float(pnl.sum()),
        "profit_factor": pf,
        "expectancy_r": expectancy_r,
        "final_balance": final_balance,
        "final_equity": final_equity,
        "equity_change_from_initial": (
            float(final_equity - initial_capital) if final_equity is not None else None
        ),
        "max_drawdown_cash": max_dd_cash,
        "max_drawdown_pct": max_dd_pct,
        "max_drawdown_time": max_dd_time,
        "exit_resolutions_json": json.dumps(resolutions, sort_keys=True),
        "skipped_statuses_json": json.dumps(reasons, sort_keys=True),
    }
    return metrics


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows_"
    cols = [str(c) for c in frame.columns]
    clean = frame.astype(object).where(pd.notna(frame), "")
    rows = [[str(v) for v in row] for row in clean.to_numpy()]
    def escape(value: str) -> str:
        return value.replace("|", "\\|").replace("\n", " ")
    header = "| " + " | ".join(escape(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = ["| " + " | ".join(escape(v) for v in row) + " |" for row in rows]
    return "\n".join([header, sep, *body])


def monthly_metrics(scenario: str, trades: pd.DataFrame) -> list[dict[str, Any]]:
    if trades.empty or "exit_time" not in trades.columns or "pnl" not in trades.columns:
        return []
    x = trades.loc[trades["status"].astype(str).eq("closed")].copy()
    if x.empty:
        return []
    x["exit_time"] = pd.to_datetime(x["exit_time"], utc=True, errors="coerce")
    x = x.loc[x["exit_time"].notna()]
    x["month"] = x["exit_time"].dt.strftime("%Y-%m")
    x["pnl"] = _number(x["pnl"])
    rows: list[dict[str, Any]] = []
    for month, grp in x.groupby("month", sort=True):
        wins = grp.loc[grp["pnl"] > 0, "pnl"]
        losses = grp.loc[grp["pnl"] < 0, "pnl"]
        gross_loss = float(abs(losses.sum()))
        rows.append({
            "scenario": scenario,
            "month": month,
            "closed_trades": int(len(grp)),
            "wins": int((grp["pnl"] > 0).sum()),
            "losses": int((grp["pnl"] < 0).sum()),
            "net_closed_pnl": float(grp["pnl"].sum()),
            "profit_factor": float(wins.sum() / gross_loss) if gross_loss else None,
        })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Controlled PA H1-REJECTION ablation using existing saved plans only."
    )
    parser.add_argument("--plans", default=None, help="Canonical saved annual plan CSV or Parquet.")
    parser.add_argument("--m1", default="data/processed/live_mt5_reference_period/XAUUSD_M1.parquet")
    parser.add_argument("--h1", default="data/processed/live_mt5_reference_period/XAUUSD_H1.parquet")
    parser.add_argument("--news", default="data/processed/fundamental/news_events_true_replay.parquet")
    parser.add_argument("--out", default="outputs/pa_rejection_ablation_saved_replay_20250910_20260910")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow writing into an existing output directory; matching output files may be replaced.",
    )
    parser.add_argument("--initial-capital", type=float, default=10000.0)
    parser.add_argument("--risk-fraction", type=float, default=0.01)
    parser.add_argument("--max-total-open-risk", type=float, default=0.04)
    parser.add_argument("--commission-rate-override", type=float, default=0.0)
    parser.add_argument("--entry-slippage-price", type=float, default=0.02)
    parser.add_argument(
        "--expected-combined-pnl",
        type=float,
        default=6488.18,
        help="Known annual combined baseline P/L for validation; use --no-reference-check to disable.",
    )
    parser.add_argument("--no-reference-check", action="store_true")
    args = parser.parse_args()

    root = find_git_root(Path(__file__).resolve().parent)
    source_dir = root / "src"
    if source_dir.is_dir():
        sys.path.insert(0, str(source_dir))

    try:
        from trading_system.backtesting.portfolio import (
            PortfolioBacktestConfig,
            simulate_portfolio_backtest,
            standard_account_spread_points,
        )
    except Exception as exc:
        print(
            "Could not import the repository portfolio simulator. Run this with the project's "
            f".venv Python from the repository root.\nDetails: {exc}",
            file=sys.stderr,
        )
        return 2

    def resolve(value: str) -> Path:
        p = Path(value).expanduser()
        return p if p.is_absolute() else (root / p)

    plans_path = resolve_plan_path(root, args.plans)
    m1_path, h1_path, news_path, out_dir = map(resolve, [args.m1, args.h1, args.news, args.out])
    for required_path in (plans_path, m1_path, h1_path, news_path):
        if not required_path.is_file():
            raise FileNotFoundError(f"Required input missing: {required_path}")

    try:
        prepare_output_dir(out_dir, overwrite=args.overwrite)
    except (FileExistsError, NotADirectoryError) as exc:
        parser.error(str(exc))
    plan_df = read_frame(plans_path)
    required_cols = {"setup_id", "strategy", "direction", "entry_time", "entry_price", "stop_price", "target_price"}
    missing_cols = required_cols - set(plan_df.columns)
    if missing_cols:
        raise ValueError(f"Saved plans are missing required columns: {sorted(missing_cols)}")

    plan_df["setup_id"] = plan_df["setup_id"].astype(str)
    plan_df["strategy"] = plan_df["strategy"].astype(str).str.strip().str.lower()
    plan_df["entry_time"] = pd.to_datetime(plan_df["entry_time"], utc=True, errors="raise")
    if plan_df["setup_id"].duplicated().any():
        duplicated = int(plan_df["setup_id"].duplicated().sum())
        raise ValueError(f"Saved plan artifact contains {duplicated} duplicate setup_id rows; stop.")
    pa_mask = plan_df["strategy"].eq("price_action")
    pa_ids = set(plan_df.loc[pa_mask, "setup_id"])
    family_map = map_pa_origins(pa_ids, h1_path)
    family_frame = pd.DataFrame(
        [{"setup_id": setup_id, **values} for setup_id, values in family_map.items()]
    )
    enriched = plan_df.merge(family_frame, on="setup_id", how="left", validate="one_to_one")
    pa_mask_enriched = enriched["strategy"].eq("price_action")
    if enriched.loc[pa_mask_enriched, "origin_pattern"].isna().any():
        raise RuntimeError("PA family mapping incomplete; refusing to run.")

    rejection_mask = pa_mask_enriched & enriched["origin_pattern"].eq("REJECTION")
    removed = enriched.loc[rejection_mask].copy()
    filtered = enriched.loc[~rejection_mask].copy()
    removed.to_csv(out_dir / "filtered_rejection_origin_plans.csv", index=False)

    counts = (
        enriched.loc[pa_mask]
        .groupby("origin_pattern", dropna=False)
        .agg(before_count=("setup_id", "count"))
        .reset_index()
    )
    remaining_counts = (
        filtered.loc[filtered["strategy"].eq("price_action")]
        .groupby("origin_pattern", dropna=False)
        .agg(after_count=("setup_id", "count"))
        .reset_index()
    )
    counts = counts.merge(remaining_counts, on="origin_pattern", how="left")
    counts["after_count"] = counts["after_count"].fillna(0).astype(int)
    counts["removed_count"] = counts["before_count"] - counts["after_count"]
    counts.to_csv(out_dir / "plan_counts_by_family.csv", index=False)

    # Preserve the saved signal set. Only portfolio simulation is repeated; signals are never regenerated.
    m1 = pd.read_parquet(m1_path)
    if "timestamp" not in m1.columns:
        raise ValueError("M1 input has no timestamp column.")
    m1["timestamp"] = pd.to_datetime(m1["timestamp"], utc=True, errors="raise")
    # This deterministic spread model is the one used by the known annual portfolio run.
    m1["spread"] = standard_account_spread_points(m1["timestamp"])
    news = pd.read_parquet(news_path)

    config = PortfolioBacktestConfig(
        initial_capital=args.initial_capital,
        risk_fraction=args.risk_fraction,
        max_total_open_risk=args.max_total_open_risk,
        commission_rate_override=args.commission_rate_override,
        entry_slippage_price=args.entry_slippage_price,
    )

    scenarios = {
        "PA_BASELINE": enriched.loc[enriched["strategy"].eq("price_action")].drop(
            columns=["origin_pattern", "origin_time", "origin_direction"], errors="ignore"
        ).copy(),
        "PA_NO_H1_REJECTION": filtered.loc[filtered["strategy"].eq("price_action")].drop(
            columns=["origin_pattern", "origin_time", "origin_direction"], errors="ignore"
        ).copy(),
        "COMBINED_BASELINE": enriched.drop(
            columns=["origin_pattern", "origin_time", "origin_direction"], errors="ignore"
        ).copy(),
        "COMBINED_NO_PA_H1_REJECTION": filtered.drop(
            columns=["origin_pattern", "origin_time", "origin_direction"], errors="ignore"
        ).copy(),
    }

    metrics_rows: list[dict[str, Any]] = []
    monthly_rows: list[dict[str, Any]] = []
    engine_results: dict[str, Any] = {}

    for name, scenario_plans in scenarios.items():
        scenario_dir = out_dir / name.lower()
        scenario_dir.mkdir(parents=True, exist_ok=True)
        equity, trades, result = simulate_portfolio_backtest(
            scenario_plans.drop(columns=["origin_pattern", "origin_time", "origin_direction"], errors="ignore"),
            m1=m1,
            news_events=news,
            config=config,
        )
        # Keep CSV outputs portable, while preserving the full engine result separately.
        equity.to_csv(scenario_dir / "equity_curve.csv", index=False)
        trades.to_csv(scenario_dir / "trade_log.csv", index=False)
        metrics = calculate_metrics(name, scenario_plans, equity, trades, args.initial_capital)
        metrics_rows.append(metrics)
        monthly_rows.extend(monthly_metrics(name, trades))
        engine_results[name] = result if isinstance(result, dict) else str(result)
        (scenario_dir / "engine_result.json").write_text(
            json.dumps(engine_results[name], indent=2, default=str), encoding="utf-8"
        )
        print(
            f"{name}: plans={len(scenario_plans):,}, "
            f"opened={metrics['trades_opened']:,}, closed={metrics['trades_closed']:,}, "
            f"net_closed=${metrics['net_closed_pnl']:,.2f}, PF={metrics['profit_factor']}"
        )

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(out_dir / "scenario_metrics.csv", index=False)
    pd.DataFrame(monthly_rows).to_csv(out_dir / "monthly_performance.csv", index=False)

    combined_base = metrics_df.loc[metrics_df["scenario"].eq("COMBINED_BASELINE")].iloc[0].to_dict()
    actual_pnl = float(combined_base["net_closed_pnl"])
    if args.no_reference_check:
        reconciliation = "NOT_CHECKED_BY_REQUEST"
    else:
        reconciliation = (
            "PASS" if abs(actual_pnl - args.expected_combined_pnl) <= 5.0 else "FAIL"
        )

    manifest = {
        "purpose": "Ablate H1-origin REJECTION plans from the saved annual plan set; no signals regenerated.",
        "period_reported_in_source_context": "2025-09-10 through 2026-09-10",
        "inputs": {
            "saved_plans": str(plans_path.resolve()),
            "saved_plans_sha256": sha256_file(plans_path),
            "m1": str(m1_path.resolve()),
            "m1_sha256": sha256_file(m1_path),
            "h1": str(h1_path.resolve()),
            "h1_sha256": sha256_file(h1_path),
            "news_events": str(news_path.resolve()),
            "news_events_sha256": sha256_file(news_path),
        },
        "repository": {
            "root": str(root),
            "head": git_value(root, ["rev-parse", "HEAD"]),
            "branch": git_value(root, ["branch", "--show-current"]),
            "status_short": git_value(root, ["status", "--short"]),
        },
        "configuration": asdict(config),
        "spread_model": "standard_account_spread_points: 12/13/14 MT5 points, deterministic UTC-minute cycle",
        "fundamental_and_news_scope": {
            "saved_plans_reused": True,
            "upstream_fundamental_signal_generation_repeated": False,
            "existing_historical_news_events_passed_to_portfolio_engine": True,
            "news_lock_behavior_in_portfolio_engine_preserved": True,
            "explanation": (
                "This replays the saved candidate/plan set through the portfolio simulator. "
                "It does not regenerate candidates rejected upstream by the original fundamental/news/session gates."
            ),
        },
        "plan_counts": {
            "all_saved_plans": int(len(plan_df)),
            "saved_pa_plans": int(pa_mask.sum()),
            "removed_h1_rejection_pa_plans": int(len(removed)),
            "remaining_pa_plans": int(pa_mask.sum() - len(removed)),
        },
        "reference_validation": {
            "expected_combined_net_pnl": args.expected_combined_pnl,
            "replayed_combined_net_closed_pnl": actual_pnl,
            "difference": actual_pnl - args.expected_combined_pnl,
            "status": reconciliation,
            "note": (
                "If FAIL, treat the experiment as provisional until saved-run provenance/configuration is reconciled. "
                "Do not interpret differences as the effect of REJECTION alone."
            ),
        },
    }
    (out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )

    lines = [
        "# PA H1 REJECTION ablation on saved annual plans",
        "",
        "## Scope",
        "",
        "This experiment reuses the saved plan set and does not regenerate the annual replay. "
        "Only plans whose H1 origin family is REJECTION are removed from PA. REJECTION remains "
        "available as M15 confirmation/M5 trigger because those event roles are not filtered.",
        "",
        "The original news-event data are passed into the portfolio simulator. Upstream signal "
        "generation and candidate-level gates are not rerun; the saved approved plan set is preserved.",
        "",
        "## Scenario metrics",
        "",
        markdown_table(metrics_df),
        "",
        "## Reference reconciliation",
        "",
        f"- Combined baseline saved-result reference: ${args.expected_combined_pnl:,.2f}",
        f"- Replayed combined baseline net closed P/L: ${actual_pnl:,.2f}",
        f"- Reconciliation status: **{reconciliation}**",
        "",
        "If reconciliation fails, this run must be treated as provisional and should not be used "
        "to attribute performance differences solely to REJECTION.",
        "",
        "## Input/configuration manifest",
        "",
        "See `run_manifest.json` for SHA-256 hashes, repository provenance, configuration and gate scope.",
        "",
    ]
    (out_dir / "pa_rejection_ablation_report.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"\nRemoved H1-REJECTION PA plans: {len(removed):,}")
    print(f"Outputs: {out_dir.resolve()}")
    print(f"COMBINED BASELINE RECONCILIATION: {reconciliation}")
    if reconciliation == "FAIL":
        print(
            "WARNING: reconcile plan provenance/configuration against the canonical saved annual run "
            "before treating the no-REJECTION result as a valid counterfactual.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
