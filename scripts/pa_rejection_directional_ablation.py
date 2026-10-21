from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PATTERNS = ("ENGULF", "REJECTION", "PINBAR", "OUTSIDE", "INSIDE_BREAK", "BREAK_RETEST")
EXPECTED = {
    "plans": 2221,
    "pa_plans": 1248,
    "rejection_plans": 394,
    "bullish_rejection_plans": 183,
    "bearish_rejection_plans": 211,
    "combined_pnl": 6488.18,
    "combined_opened": 1886,
    "combined_closed": 1883,
    "combined_risk_skips": 113,
}
REFERENCE_DIRNAME = "pa_rejection_ablation_reconciled_20250910_20260910"
OUTPUT_DIRNAME = "pa_rejection_directional_ablation_20250910_20260910"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def normalized_json(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str))


def find_git_root(start: Path) -> Path:
    current = start.resolve()
    for candidate in (current, *current.parents):
        if (candidate / ".git").exists():
            return candidate
    raise FileNotFoundError("Could not locate Git root. Put this script under the worktree's scripts/ folder.")


def git_value(root: Path, args: list[str]) -> str:
    result = subprocess.run(["git", *args], cwd=root, text=True, capture_output=True, check=True)
    return result.stdout.strip()


def map_pa_origins(pa_ids: set[str], h1_path: Path) -> dict[str, dict[str, str]]:
    """Recover PA origin using the setup-id scheme and saved H1 timestamps."""
    h1 = pd.read_parquet(h1_path, columns=["timestamp"])
    h1["timestamp"] = pd.to_datetime(h1["timestamp"], utc=True, errors="raise")
    found: dict[str, dict[str, str]] = {}
    for timestamp in h1["timestamp"]:
        iso = pd.Timestamp(timestamp).isoformat()
        for direction in ("bullish", "bearish"):
            for pattern in PATTERNS:
                raw = f"price_action|{direction}|{iso}|H1:{iso}:{pattern}"
                setup_id = "PRIC_" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
                if setup_id in pa_ids:
                    found[setup_id] = {
                        "origin_pattern": pattern,
                        "origin_time": pd.Timestamp(timestamp).isoformat(),
                        "origin_direction": direction,
                    }
    missing = pa_ids - set(found)
    if missing:
        raise RuntimeError(
            f"Could classify only {len(found):,}/{len(pa_ids):,} PA plan IDs. "
            f"Examples missing: {', '.join(sorted(missing)[:8])}. Stopping without filtering."
        )
    return found


def nfloat(series: pd.Series, default: float = 0.0) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(default)


def scenario_metrics(name: str, plans: pd.DataFrame, equity: pd.DataFrame, trades: pd.DataFrame,
                     initial_capital: float) -> dict[str, Any]:
    status = trades.get("status", pd.Series(index=trades.index, dtype=object)).astype(str)
    closed = trades.loc[status.eq("closed")].copy()
    pnl = nfloat(closed.get("pnl", pd.Series(index=closed.index, dtype=float)))
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    gp, gl = float(wins.sum()), float(abs(losses.sum()))
    pf = gp / gl if gl > 0 else (float("inf") if gp > 0 else None)

    risk_col = "execution_risk_amount" if "execution_risk_amount" in closed.columns else None
    if risk_col:
        risk = nfloat(closed[risk_col])
        valid = risk > 0
        r_values = pnl[valid] / risk[valid]
        expectancy_r = float(r_values.mean()) if valid.any() else None
        total_closed_r = float(r_values.sum()) if valid.any() else None
    else:
        expectancy_r = total_closed_r = None

    eq = equity.reset_index(drop=True).copy()
    time_col = "timestamp" if "timestamp" in eq.columns else ("time" if "time" in eq.columns else None)
    if "equity" in eq.columns and len(eq):
        e = nfloat(eq["equity"])
        peaks = e.cummax()
        dd_cash = e - peaks
        dd_pct = e / peaks.replace(0, np.nan) - 1.0
        dd_idx = int(dd_cash.idxmin())
        max_dd_cash = float(dd_cash.iloc[dd_idx])
        max_dd_pct = float(dd_pct.iloc[dd_idx])
        max_dd_time = str(eq.iloc[dd_idx][time_col]) if time_col else str(dd_idx)
        final_equity = float(e.iloc[-1])
    else:
        max_dd_cash = max_dd_pct = final_equity = None
        max_dd_time = None

    final_balance = float(nfloat(eq["balance"]).iloc[-1]) if "balance" in eq.columns and len(eq) else None
    reasons = {}
    if "reason" in trades.columns:
        reasons = trades.loc[~status.isin(["closed", "open_at_end"]), "reason"].astype(str).value_counts().to_dict()
    resolutions = closed["resolution"].astype(str).str.lower().value_counts().to_dict() if "resolution" in closed.columns else {}
    return {
        "scenario": name,
        "plans": int(len(plans)),
        "opened": int(status.isin(["closed", "open_at_end"]).sum()),
        "closed": int(len(closed)),
        "open_at_end": int(status.eq("open_at_end").sum()),
        "skipped_max_total_open_risk": int(status.eq("skipped_max_total_open_risk").sum()),
        "skipped_invalid_stop": int(status.eq("skipped_invalid_stop").sum()),
        "other_skips_json": json.dumps({k: int(v) for k, v in status[~status.isin(["closed", "open_at_end", "skipped_max_total_open_risk", "skipped_invalid_stop"])].value_counts().items()}, sort_keys=True),
        "wins": int((pnl > 0).sum()),
        "losses": int((pnl < 0).sum()),
        "win_rate": float((pnl > 0).mean()) if len(pnl) else None,
        "gross_profit": gp,
        "gross_loss": gl,
        "net_closed_pnl": float(pnl.sum()),
        "profit_factor": pf,
        "expectancy_r": expectancy_r,
        "total_closed_r": total_closed_r,
        "total_costs": float(nfloat(closed.get("costs", pd.Series(index=closed.index, dtype=float))).sum()),
        "final_balance": final_balance,
        "final_equity": final_equity,
        "equity_change_from_initial": float(final_equity - initial_capital) if final_equity is not None else None,
        "max_drawdown_cash": max_dd_cash,
        "max_drawdown_pct": max_dd_pct,
        "max_drawdown_time": max_dd_time,
        "exit_resolutions_json": json.dumps({k: int(v) for k, v in resolutions.items()}, sort_keys=True),
        "skipped_statuses_json": json.dumps({k: int(v) for k, v in reasons.items()}, sort_keys=True),
    }


def equity_curve_drawdown_check(path: Path, reported_metrics: dict[str, Any]) -> dict[str, Any]:
    """Recompute time-ordered drawdown from the saved Parquet curve, not engine_result fields."""
    if not path.is_file():
        raise FileNotFoundError(f"Saved reference equity curve missing: {path}")
    eq = pd.read_parquet(path)
    if "equity" not in eq.columns or eq.empty:
        raise RuntimeError(f"Saved equity curve has no usable 'equity' column: {path}")
    e = nfloat(eq.reset_index(drop=True)["equity"])
    peaks = e.cummax()
    dd_cash = e - peaks
    dd_pct = e / peaks.replace(0, np.nan) - 1.0
    idx = int(dd_cash.idxmin())
    recomputed_cash = float(dd_cash.iloc[idx])
    recomputed_pct_at_cash_trough = float(dd_pct.iloc[idx])
    reported_cash = float(reported_metrics["max_drawdown_cash"])
    reported_pct = float(reported_metrics["max_drawdown_pct"])
    if abs(recomputed_cash - reported_cash) > 0.05 or abs(recomputed_pct_at_cash_trough - reported_pct) > 1e-6:
        raise RuntimeError(
            f"Saved equity curve drawdown mismatch for {path.parent.name}: "
            f"cash {recomputed_cash:.4f} vs report {reported_cash:.4f}; "
            f"pct {recomputed_pct_at_cash_trough:.6%} vs report {reported_pct:.6%}. Stopping."
        )
    time_col = "timestamp" if "timestamp" in eq.columns else ("time" if "time" in eq.columns else None)
    return {
        "scenario": path.parent.name,
        "equity_rows": int(len(eq)),
        "max_drawdown_cash_time_ordered": recomputed_cash,
        "drawdown_pct_at_cash_trough": recomputed_pct_at_cash_trough,
        "trough_time": str(eq.reset_index(drop=True).iloc[idx][time_col]) if time_col else str(idx),
        "reported_metrics_match": True,
        "engine_result_fields_used": False,
    }


def monthly_metrics(name: str, trades: pd.DataFrame) -> list[dict[str, Any]]:
    if trades.empty or "exit_time" not in trades or "pnl" not in trades:
        return []
    x = trades.loc[trades.status.astype(str).eq("closed")].copy()
    x["exit_time"] = pd.to_datetime(x["exit_time"], utc=True, errors="coerce")
    x = x.loc[x["exit_time"].notna()].copy()
    x["month"] = x["exit_time"].dt.strftime("%Y-%m")
    x["pnl"] = nfloat(x["pnl"])
    if "execution_risk_amount" in x:
        risk = nfloat(x["execution_risk_amount"])
        x["R"] = np.where(risk > 0, x["pnl"] / risk.replace(0, np.nan), np.nan)
    else:
        x["R"] = np.nan
    rows = []
    for month, grp in x.groupby("month", sort=True):
        won = grp.loc[grp.pnl > 0, "pnl"]
        lost = grp.loc[grp.pnl < 0, "pnl"]
        gl = float(abs(lost.sum()))
        rows.append({
            "scenario": name,
            "month": month,
            "closed_trades": int(len(grp)),
            "wins": int((grp.pnl > 0).sum()),
            "win_rate": float((grp.pnl > 0).mean()) if len(grp) else None,
            "net_closed_pnl": float(grp.pnl.sum()),
            "profit_factor": float(won.sum() / gl) if gl else None,
            "expectancy_r": float(grp.R.mean()),
            "total_closed_r": float(grp.R.sum()),
        })
    return rows


def paired_delta(universe: str, before: dict[str, Any], after: dict[str, Any], before_name: str, after_name: str) -> dict[str, Any]:
    fields_to_delta = ["plans", "opened", "closed", "open_at_end", "skipped_max_total_open_risk", "net_closed_pnl", "profit_factor", "win_rate", "expectancy_r", "max_drawdown_pct", "final_equity"]
    out: dict[str, Any] = {"universe": universe, "before_scenario": before_name, "after_scenario": after_name}
    for field in fields_to_delta:
        out[f"{field}_before"] = before.get(field)
        out[f"{field}_after"] = after.get(field)
        a, b = before.get(field), after.get(field)
        out[f"{field}_delta"] = (float(b) - float(a)) if a is not None and b is not None and pd.notna(a) and pd.notna(b) else None
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Directional PA H1-REJECTION ablation on the reconciled saved annual plan set.")
    parser.add_argument("--plans", default=r"C:\Users\kiret\Downloads\phase7_quality_export\phase7c_final_plans_annual.csv")
    parser.add_argument("--m1", default=r"C:\Users\kiret\Downloads\algo trading\trading_system_v1\data\processed\live_mt5_reference_period\XAUUSD_M1.parquet")
    parser.add_argument("--h1", default=r"C:\Users\kiret\Downloads\algo trading\trading_system_v1\data\processed\live_mt5_reference_period\XAUUSD_H1.parquet")
    parser.add_argument("--news", default=r"C:\Users\kiret\Downloads\algo trading\trading_system_v1\data\processed\fundamental\news_events_true_replay.parquet")
    args = parser.parse_args()

    root = find_git_root(Path(__file__).resolve().parent)
    ref_dir = root / "outputs" / REFERENCE_DIRNAME
    out_dir = root / "outputs" / OUTPUT_DIRNAME
    if out_dir.exists():
        raise FileExistsError(f"Output already exists; refusing to overwrite it: {out_dir}")

    manifest_path = ref_dir / "run_manifest.json"
    metrics_path = ref_dir / "scenario_metrics.csv"
    monthly_path = ref_dir / "monthly_performance.csv"
    audit_path = ref_dir / "removed_plan_audit.csv"
    for p in [manifest_path, metrics_path, monthly_path, audit_path]:
        if not p.is_file():
            raise FileNotFoundError(f"Required reconciled reference artifact missing: {p}")
    ref_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_commit = str(ref_manifest["engine"]["commit"])
    current_commit = git_value(root, ["rev-parse", "HEAD"])
    if current_commit != expected_commit:
        raise RuntimeError(f"Wrong engine revision. Expected {expected_commit}, found {current_commit}.")
    portfolio_path = root / "src" / "trading_system" / "backtesting" / "portfolio.py"
    portfolio_hash = sha256_file(portfolio_path)
    if portfolio_hash != ref_manifest["engine"]["portfolio_py_sha256"]:
        raise RuntimeError("portfolio.py SHA-256 differs from the reconciled experiment manifest. Stopping.")

    plan_path, m1_path, h1_path, news_path = [Path(x).expanduser() for x in (args.plans, args.m1, args.h1, args.news)]
    for p in [plan_path, m1_path, h1_path, news_path]:
        if not p.is_file():
            raise FileNotFoundError(f"Required input missing: {p}")
    input_keys = [("plans", plan_path), ("m1", m1_path), ("h1", h1_path), ("news", news_path)]
    for key, p in input_keys:
        expected_hash = ref_manifest["inputs"][key]["sha256"]
        actual_hash = sha256_file(p)
        if actual_hash != expected_hash:
            raise RuntimeError(f"Input hash mismatch for {key}: expected {expected_hash}, got {actual_hash}. Stopping.")

    sys.path.insert(0, str(root / "src"))
    try:
        from trading_system.backtesting.portfolio import PortfolioBacktestConfig, simulate_portfolio_backtest, standard_account_spread_points
    except Exception as exc:
        raise RuntimeError(f"Could not import reconciled portfolio engine: {exc}") from exc

    config_data = ref_manifest["configuration"]
    # Construct with the same explicit arguments used by the reconciled run; compare all
    # dataclass defaults too, without replacing typed defaults (for example ZoneInfo) with JSON strings.
    config = PortfolioBacktestConfig(
        initial_capital=float(config_data["initial_capital"]),
        risk_fraction=float(config_data["risk_fraction"]),
        max_total_open_risk=float(config_data["max_total_open_risk"]),
        commission_rate_override=float(config_data["commission_rate_override"]),
        entry_slippage_price=float(config_data["entry_slippage_price"]),
    )
    if normalized_json(asdict(config)) != config_data:
        raise RuntimeError("Constructed simulator configuration differs from the canonical manifest. Stopping.")

    plans = pd.read_csv(plan_path)
    plans["setup_id"] = plans["setup_id"].astype(str)
    plans["strategy"] = plans["strategy"].astype(str).str.strip().str.lower()
    plans["entry_time"] = pd.to_datetime(plans["entry_time"], utc=True, errors="raise")
    if plans["setup_id"].duplicated().any():
        raise RuntimeError("Duplicate setup_id in saved plans; stopping.")
    pa_mask = plans["strategy"].eq("price_action")
    if len(plans) != EXPECTED["plans"] or int(pa_mask.sum()) != EXPECTED["pa_plans"]:
        raise RuntimeError(f"Unexpected plan counts: all={len(plans)}, PA={int(pa_mask.sum())}.")

    origins = map_pa_origins(set(plans.loc[pa_mask, "setup_id"]), h1_path)
    origin_frame = pd.DataFrame([{"setup_id": k, **v} for k, v in origins.items()])
    enriched = plans.merge(origin_frame, on="setup_id", how="left", validate="one_to_one")
    pa_rej = enriched["strategy"].eq("price_action") & enriched["origin_pattern"].eq("REJECTION")
    bull_rej = pa_rej & enriched["origin_direction"].eq("bullish")
    bear_rej = pa_rej & enriched["origin_direction"].eq("bearish")
    if int(pa_rej.sum()) != EXPECTED["rejection_plans"] or int(bull_rej.sum()) != EXPECTED["bullish_rejection_plans"] or int(bear_rej.sum()) != EXPECTED["bearish_rejection_plans"]:
        raise RuntimeError(
            f"Unexpected rejection split: all={int(pa_rej.sum())}, bullish={int(bull_rej.sum())}, bearish={int(bear_rej.sum())}. Stopping."
        )

    # Cross-check recovered origin directions against the existing audit CSV.
    old_audit = pd.read_csv(audit_path)
    if not old_audit["sources_agree"].astype(bool).all():
        raise RuntimeError("The prior two-source origin audit has disagreement; stopping.")
    old_ids = set(old_audit.setup_id.astype(str))
    new_ids = set(enriched.loc[pa_rej, "setup_id"].astype(str))
    if old_ids != new_ids:
        raise RuntimeError("Recovered REJECTION plan IDs disagree with the prior reconciled audit; stopping.")
    old_dir = old_audit.set_index("setup_id")["hash_origin_direction"].astype(str).to_dict()
    for row in enriched.loc[pa_rej, ["setup_id", "origin_direction"]].itertuples(index=False):
        if old_dir.get(str(row.setup_id)) != str(row.origin_direction):
            raise RuntimeError(f"Origin direction mismatch for {row.setup_id}; stopping.")

    ref_metrics = pd.read_csv(metrics_path)
    required_reference = {
        "PA_BASELINE": {"net_closed_pnl": 3851.89, "plans": 1248, "opened": 1048, "closed": 1047},
        "PA_NO_H1_REJECTION": {"net_closed_pnl": 8508.16, "plans": 854, "opened": 711, "closed": 710},
        "COMBINED_BASELINE": {"net_closed_pnl": EXPECTED["combined_pnl"], "plans": EXPECTED["plans"], "opened": EXPECTED["combined_opened"], "closed": EXPECTED["combined_closed"]},
        "COMBINED_NO_PA_H1_REJECTION": {"net_closed_pnl": 8646.31, "plans": 1827, "opened": 1590, "closed": 1587},
    }
    ref_rows = {str(r["scenario"]): r for r in ref_metrics.to_dict("records")}
    for name, assertions in required_reference.items():
        if name not in ref_rows:
            raise RuntimeError(f"Missing canonical reference scenario {name}.")
        for key, expected_value in assertions.items():
            actual = float(ref_rows[name][key])
            if abs(actual - float(expected_value)) > (5.0 if key == "net_closed_pnl" else 0.000001):
                raise RuntimeError(f"Canonical reference {name}.{key} has unexpected value {actual}.")

    # Recompute historical reference drawdowns from timestamp-ordered equity curves. The engine_result
    # JSON contains a separate global min/max range field, so it is deliberately not used for MDD.
    reference_drawdown_checks = []
    for name in required_reference:
        ref_row = ref_rows[name]
        reference_drawdown_checks.append(
            equity_curve_drawdown_check(ref_dir / name.lower() / "equity_curve.parquet", ref_row)
        )

    # Use only already-approved plans and the same deterministic spread and event inputs.
    m1 = pd.read_parquet(m1_path)
    if "timestamp" not in m1.columns:
        raise RuntimeError("M1 input has no timestamp column.")
    m1["timestamp"] = pd.to_datetime(m1["timestamp"], utc=True, errors="raise")
    m1["spread"] = standard_account_spread_points(m1["timestamp"])
    news = pd.read_parquet(news_path)

    pa_plans = enriched.loc[enriched.strategy.eq("price_action")].copy()
    bullish_removed = set(enriched.loc[bull_rej, "setup_id"].astype(str))
    bearish_removed = set(enriched.loc[bear_rej, "setup_id"].astype(str))
    scenarios = {
        "PA_NO_BULLISH_H1_REJECTION": pa_plans.loc[~pa_plans.setup_id.isin(bullish_removed)].copy(),
        "PA_NO_BEARISH_H1_REJECTION": pa_plans.loc[~pa_plans.setup_id.isin(bearish_removed)].copy(),
        "COMBINED_NO_BULLISH_PA_H1_REJECTION": enriched.loc[~enriched.setup_id.isin(bullish_removed)].copy(),
        "COMBINED_NO_BEARISH_PA_H1_REJECTION": enriched.loc[~enriched.setup_id.isin(bearish_removed)].copy(),
    }

    out_dir.mkdir(parents=True, exist_ok=False)
    new_metrics: list[dict[str, Any]] = []
    new_monthly: list[dict[str, Any]] = []
    new_trade_paths: dict[str, Path] = {}
    for name, scenario_plans in scenarios.items():
        scenario_dir = out_dir / name.lower()
        scenario_dir.mkdir()
        plain_plans = scenario_plans.drop(columns=["origin_pattern", "origin_time", "origin_direction"], errors="ignore").copy()
        equity, trades, engine_result = simulate_portfolio_backtest(plain_plans, m1=m1, news_events=news, config=config)
        equity.to_parquet(scenario_dir / "equity_curve.parquet", index=False)
        trades.to_csv(scenario_dir / "trade_log.csv", index=False)
        (scenario_dir / "engine_result.json").write_text(json.dumps(engine_result if isinstance(engine_result, dict) else {"result": str(engine_result)}, indent=2, default=str), encoding="utf-8")
        met = scenario_metrics(name, plain_plans, equity, trades, float(config.initial_capital))
        new_metrics.append(met)
        new_monthly.extend(monthly_metrics(name, trades))
        new_trade_paths[name] = scenario_dir / "trade_log.csv"
        print(f"{name}: plans={met['plans']:,}, opened={met['opened']:,}, closed={met['closed']:,}, net_closed=${met['net_closed_pnl']:,.2f}, PF={met['profit_factor']:.4f}, DD={met['max_drawdown_pct']:.2%}")

    # Reuse, rather than rerun, already-reconciled baseline/all-filter scenarios from the previous output.
    all_metrics = pd.concat([ref_metrics, pd.DataFrame(new_metrics)], ignore_index=True, sort=False)
    all_metrics.to_csv(out_dir / "scenario_metrics.csv", index=False)
    ref_monthly = pd.read_csv(monthly_path)
    directional_monthly = pd.DataFrame(new_monthly)
    # Recreate risk-normalized monthly metrics for old scenarios from their retained trade logs.
    old_monthly_r = []
    for name in required_reference:
        log_path = ref_dir / name.lower() / "trade_log.csv"
        old_trades = pd.read_csv(log_path)
        old_monthly_r.extend(monthly_metrics(name, old_trades))
    monthly_r = pd.DataFrame(old_monthly_r + new_monthly)
    monthly_r.to_csv(out_dir / "monthly_performance.csv", index=False)
    # Retain the originally exported monthly P/L table too, for direct traceability.
    ref_monthly.to_csv(out_dir / "monthly_performance_reference.csv", index=False)

    met_lookup = {str(r["scenario"]): r for r in all_metrics.to_dict("records")}
    comparison_pairs = [
        ("PA", "PA_BASELINE", "PA_NO_H1_REJECTION", "remove_all"),
        ("PA", "PA_BASELINE", "PA_NO_BULLISH_H1_REJECTION", "remove_bullish_only"),
        ("PA", "PA_BASELINE", "PA_NO_BEARISH_H1_REJECTION", "remove_bearish_only"),
        ("COMBINED", "COMBINED_BASELINE", "COMBINED_NO_PA_H1_REJECTION", "remove_all"),
        ("COMBINED", "COMBINED_BASELINE", "COMBINED_NO_BULLISH_PA_H1_REJECTION", "remove_bullish_only"),
        ("COMBINED", "COMBINED_BASELINE", "COMBINED_NO_BEARISH_PA_H1_REJECTION", "remove_bearish_only"),
    ]
    deltas = []
    for universe, before_name, after_name, filter_mode in comparison_pairs:
        row = paired_delta(universe, met_lookup[before_name], met_lookup[after_name], before_name, after_name)
        row["filter_mode"] = filter_mode
        deltas.append(row)
    pd.DataFrame(deltas).to_csv(out_dir / "paired_deltas.csv", index=False)

    # Auditable ID list: current full rejection cohort plus exact direction and baseline outcomes.
    old_audit = old_audit.copy()
    old_audit["directional_filter_case"] = old_audit["hash_origin_direction"].map({"bullish": "removed_in_bullish_only_case", "bearish": "removed_in_bearish_only_case"})
    old_audit.to_csv(out_dir / "removed_plan_audit.csv", index=False)
    pd.DataFrame([
        {"case": "remove_all_h1_rejection", "removed_bullish": int(bull_rej.sum()), "removed_bearish": int(bear_rej.sum()), "remaining_pa": int(pa_mask.sum()-pa_rej.sum()), "remaining_combined": int(len(plans)-pa_rej.sum())},
        {"case": "remove_bullish_only", "removed_bullish": int(bull_rej.sum()), "removed_bearish": 0, "remaining_pa": int(pa_mask.sum()-bull_rej.sum()), "remaining_combined": int(len(plans)-bull_rej.sum())},
        {"case": "remove_bearish_only", "removed_bullish": 0, "removed_bearish": int(bear_rej.sum()), "remaining_pa": int(pa_mask.sum()-bear_rej.sum()), "remaining_combined": int(len(plans)-bear_rej.sum())},
    ]).to_csv(out_dir / "plan_counts_by_filter.csv", index=False)

    input_manifest = {key: {"path": str(path.resolve()), "sha256": sha256_file(path)} for key, path in input_keys}
    manifest = {
        "purpose": "Directional follow-up ablation of PA H1-origin REJECTION plans; saved plans only, no signal generation.",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "engine": {"worktree": str(root), "commit": current_commit, "branch": git_value(root, ["branch", "--show-current"]), "portfolio_py": str(portfolio_path), "portfolio_py_sha256": portfolio_hash},
        "reference_experiment": {"directory": str(ref_dir), "manifest_sha256": sha256_file(manifest_path), "baseline_reconciliation": ref_manifest.get("baseline_reconciliation"), "configuration": config_data},
        "inputs": input_manifest,
        "plan_counts": {"all": int(len(plans)), "pa": int(pa_mask.sum()), "h1_rejection_all": int(pa_rej.sum()), "h1_rejection_bullish": int(bull_rej.sum()), "h1_rejection_bearish": int(bear_rej.sum()), "pa_no_bullish_rejection": int(pa_mask.sum()-bull_rej.sum()), "pa_no_bearish_rejection": int(pa_mask.sum()-bear_rej.sum())},
        "origin_mapping": {"method": "SHA-1 inversion using saved H1 timestamps; cross-checked against prior two-source removed-plan audit", "prior_audit_sources_agree_all": bool(old_audit["sources_agree"].astype(bool).all()), "M15_M5_rejection_roles_preserved": True},
        "signals_regenerated": False,
        "scenarios_rerun": list(scenarios),
        "scenarios_reused_from_reconciled_output": list(required_reference),
        "reference_equity_curve_drawdown_checks": reference_drawdown_checks,
        "output_sha256": {},
        "caveat": "Directional cohorts are exploratory hypotheses from one annual path; do not make a production change on this result alone.",
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")

    # Hash the principal outputs into the manifest after writing them, then rewrite manifest.
    for rel in ["scenario_metrics.csv", "monthly_performance.csv", "monthly_performance_reference.csv", "paired_deltas.csv", "removed_plan_audit.csv", "plan_counts_by_filter.csv"]:
        manifest["output_sha256"][rel] = sha256_file(out_dir / rel)
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")

    lines = [
        "# Directional PA H1 REJECTION ablation",
        "",
        f"Engine: `{current_commit}`; baseline was already reconciled in `{REFERENCE_DIRNAME}`.",
        "Only the four direction-filtered scenarios were simulated here; canonical baseline and all-rejection scenarios are reused from the hash-verified prior experiment.",
        "Signals and Phase 7C collector were not rerun.",
        "",
        "## Scenario metrics (prior validated reference rows + new directional scenarios)",
        "",
        "| Scenario | Plans | Opened | Closed | Net closed P/L | PF | Win rate | Expectancy R | Max DD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in all_metrics.to_dict("records"):
        lines.append(f"| {r.get('scenario')} | {int(r['plans'])} | {int(r['opened'])} | {int(r['closed'])} | ${float(r['net_closed_pnl']):,.2f} | {float(r['profit_factor']):.4f} | {float(r['win_rate']):.2%} | {float(r['expectancy_r']):.4f} | {float(r['max_drawdown_pct']):.2%} |")
    lines += ["", "## Paired deltas versus baseline", "", "| Universe | Filter | P/L delta | PF delta | DD delta (percentage points) | Opened delta | Risk skips delta |", "|---|---|---:|---:|---:|---:|---:|"]
    for d in deltas:
        lines.append(f"| {d['universe']} | {d['filter_mode']} | ${d['net_closed_pnl_delta']:,.2f} | {d['profit_factor_delta']:+.4f} | {d['max_drawdown_pct_delta']*100:+.2f} pp | {int(d['opened_delta'])} | {int(d['skipped_max_total_open_risk_delta'])} |")
    lines += [
        "",
        "## Interpretation warning",
        "",
        "The baseline is referenced only from the previously reconciled engine/output whose input hashes and portfolio.py hash are verified by this script. The new directional results are same-period in-sample counterfactuals, not out-of-sample evidence. Do not change production rules on this alone.",
        "",
        "Full ID audit, input hashes, reference provenance and monthly risk-normalized metrics are in this folder.",
    ]
    (out_dir / "directional_ablation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nOutputs: {out_dir}")
    print("Reused canonical baseline and all-rejection rows after manifest/hash validation; only four directional variants were rerun.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
