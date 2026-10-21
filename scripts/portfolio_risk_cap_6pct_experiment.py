from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PATTERNS = ("ENGULF", "REJECTION", "PINBAR", "OUTSIDE", "INSIDE_BREAK", "BREAK_RETEST")
EXPECTED = {
    "plans": 2221,
    "pa_plans": 1248,
    "trendline_plans": 772,
    "dp_plans": 201,
    "rejection_plans": 394,
    "bullish_rejection_plans": 183,
    "bearish_rejection_plans": 211,
    "combined_pnl_4pct": 6488.18,
    "combined_opened_4pct": 1886,
    "combined_closed_4pct": 1883,
    "combined_risk_skips_4pct": 113,
}
REFERENCE_DIRNAME = "pa_rejection_ablation_reconciled_20250910_20260910"
DIRECTIONAL_DIRNAME = "pa_rejection_directional_ablation_20250910_20260910"
OUTPUT_DIRNAME = "portfolio_risk_cap_6pct_experiment_20250910_20260910"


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
    """Recover PA H1 origins from the documented setup-id hash scheme and saved H1 times."""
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


def scenario_metrics(
    name: str, plans: pd.DataFrame, equity: pd.DataFrame, trades: pd.DataFrame, initial_capital: float
) -> dict[str, Any]:
    status = trades.get("status", pd.Series(index=trades.index, dtype=object)).astype(str)
    closed = trades.loc[status.eq("closed")].copy()
    pnl = nfloat(closed.get("pnl", pd.Series(index=closed.index, dtype=float)))
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    gp, gl = float(wins.sum()), float(abs(losses.sum()))
    pf = gp / gl if gl > 0 else (float("inf") if gp > 0 else None)

    if "execution_risk_amount" in closed:
        risk = nfloat(closed["execution_risk_amount"])
        valid = risk > 0
        r_values = pnl[valid] / risk[valid]
        expectancy_r = float(r_values.mean()) if valid.any() else None
        total_closed_r = float(r_values.sum()) if valid.any() else None
    else:
        expectancy_r = total_closed_r = None

    eq = equity.reset_index(drop=True).copy()
    time_col = "timestamp" if "timestamp" in eq.columns else ("time" if "time" in eq.columns else None)
    if "equity" in eq.columns and len(eq):
        if time_col:
            t = pd.to_datetime(eq[time_col], utc=True, errors="coerce")
            if t.isna().any() or not t.is_monotonic_increasing:
                raise RuntimeError(f"Equity timestamps are missing or not time-ordered in {name}; refusing to report DD.")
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
        raise RuntimeError(f"Equity curve is empty or has no equity column in {name}; refusing to report DD.")

    final_balance = float(nfloat(eq["balance"]).iloc[-1]) if "balance" in eq.columns else None
    resolutions = closed["resolution"].astype(str).str.lower().value_counts().to_dict() if "resolution" in closed else {}
    skipped = status[~status.isin(["closed", "open_at_end"])].value_counts().to_dict()
    return {
        "scenario": name,
        "max_total_open_risk": 0.06,
        "plans": int(len(plans)),
        "opened": int(status.isin(["closed", "open_at_end"]).sum()),
        "closed": int(len(closed)),
        "open_at_end": int(status.eq("open_at_end").sum()),
        "skipped_max_total_open_risk": int(status.eq("skipped_max_total_open_risk").sum()),
        "skipped_invalid_stop": int(status.eq("skipped_invalid_stop").sum()),
        "other_skips_json": json.dumps(
            {str(k): int(v) for k, v in status[~status.isin(["closed", "open_at_end", "skipped_max_total_open_risk", "skipped_invalid_stop"])].value_counts().items()},
            sort_keys=True,
        ),
        "wins": int((pnl > 0).sum()),
        "losses": int((pnl < 0).sum()),
        "win_rate": float((pnl > 0).mean()) if len(pnl) else None,
        "gross_profit": gp,
        "gross_loss": gl,
        "net_closed_pnl": float(pnl.sum()),
        "profit_factor": pf,
        "expectancy_r": expectancy_r,
        "total_closed_r": total_closed_r,
        "final_balance": final_balance,
        "final_equity": final_equity,
        "equity_change_from_initial": float(final_equity - initial_capital),
        "max_drawdown_cash": max_dd_cash,
        "max_drawdown_pct": max_dd_pct,
        "max_drawdown_time": max_dd_time,
        "exit_resolutions_json": json.dumps({str(k): int(v) for k, v in resolutions.items()}, sort_keys=True),
        "skipped_statuses_json": json.dumps({str(k): int(v) for k, v in skipped.items()}, sort_keys=True),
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


def read_metrics_row(path: Path, scenario: str) -> dict[str, Any]:
    df = pd.read_csv(path)
    match = df.loc[df["scenario"].astype(str).eq(scenario)]
    if len(match) != 1:
        raise RuntimeError(f"Expected exactly one {scenario} row in {path}, found {len(match)}")
    return match.iloc[0].to_dict()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run saved-plan portfolio experiment with 6% maximum total open risk.")
    parser.add_argument("--reference-dir", default=None, help="Canonical reconciled 4% experiment output directory")
    parser.add_argument("--directional-dir", default=None, help="Validated 4% directional ablation output directory")
    parser.add_argument("--plans", default=None, help="Override saved annual plans CSV path")
    parser.add_argument("--m1", default=None, help="Override saved M1 Parquet path")
    parser.add_argument("--h1", default=None, help="Override saved H1 Parquet path")
    parser.add_argument("--news", default=None, help="Override saved historical news Parquet path")
    parser.add_argument("--out", default=None, help="Override output directory; existing directories are never overwritten")
    args = parser.parse_args()

    root = find_git_root(Path(__file__).resolve().parent)
    ref_dir = Path(args.reference_dir).expanduser() if args.reference_dir else root / "outputs" / REFERENCE_DIRNAME
    directional_dir = Path(args.directional_dir).expanduser() if args.directional_dir else root / "outputs" / DIRECTIONAL_DIRNAME
    out_dir = Path(args.out).expanduser() if args.out else root / "outputs" / OUTPUT_DIRNAME
    if out_dir.exists():
        raise FileExistsError(f"Output already exists; refusing to overwrite it: {out_dir}")

    ref_manifest_path = ref_dir / "run_manifest.json"
    directional_manifest_path = directional_dir / "run_manifest.json"
    ref_metrics_path = ref_dir / "scenario_metrics.csv"
    directional_metrics_path = directional_dir / "scenario_metrics.csv"
    old_audit_path = ref_dir / "removed_plan_audit.csv"
    directional_audit_path = directional_dir / "removed_plan_audit.csv"
    for p in [ref_manifest_path, directional_manifest_path, ref_metrics_path, directional_metrics_path, old_audit_path, directional_audit_path]:
        if not p.is_file():
            raise FileNotFoundError(f"Required validated reference artifact missing: {p}")

    ref_manifest = json.loads(ref_manifest_path.read_text(encoding="utf-8"))
    dir_manifest = json.loads(directional_manifest_path.read_text(encoding="utf-8"))
    if ref_manifest.get("baseline_reconciliation", {}).get("status") != "PASS":
        raise RuntimeError("The saved 4% canonical baseline is not marked PASS; stopping.")
    current_commit = git_value(root, ["rev-parse", "HEAD"])
    expected_commit = str(ref_manifest["engine"]["commit"])
    if current_commit != expected_commit or str(dir_manifest["engine"]["commit"]) != expected_commit:
        raise RuntimeError(f"Wrong engine revision. Expected {expected_commit}; current={current_commit}; directional={dir_manifest['engine']['commit']}.")

    portfolio_path = root / "src" / "trading_system" / "backtesting" / "portfolio.py"
    portfolio_hash = sha256_file(portfolio_path)
    expected_portfolio_hash = ref_manifest["engine"]["portfolio_py_sha256"]
    if portfolio_hash != expected_portfolio_hash or portfolio_hash != dir_manifest["engine"]["portfolio_py_sha256"]:
        raise RuntimeError("portfolio.py SHA-256 differs from validated 4% experiments; stopping.")
    if sha256_file(ref_manifest_path) != dir_manifest["reference_experiment"]["manifest_sha256"]:
        raise RuntimeError("Directional output refers to a different canonical 4% manifest; stopping.")

    # Verify hashes for relevant already-validated CSV outputs before using them as the 4% comparator.
    reference_hash_checks = [
        (ref_metrics_path, ref_manifest.get("outputs", {}).get("scenario_metrics.csv")),
        (old_audit_path, ref_manifest.get("outputs", {}).get("removed_plan_audit.csv")),
        (directional_metrics_path, dir_manifest.get("output_sha256", {}).get("scenario_metrics.csv")),
        (directional_audit_path, dir_manifest.get("output_sha256", {}).get("removed_plan_audit.csv")),
    ]
    for artifact_path, expected_hash in reference_hash_checks:
        if not expected_hash:
            raise RuntimeError(f"The corresponding reference manifest has no hash for {artifact_path.name}; stopping.")
        if sha256_file(artifact_path) != expected_hash:
            raise RuntimeError(f"Reference file hash mismatch: {artifact_path}; stopping.")

    base_input_manifest = ref_manifest["inputs"]
    chosen_paths: dict[str, Path] = {}
    for name, override in [("plans", args.plans), ("m1", args.m1), ("h1", args.h1), ("news", args.news)]:
        default = base_input_manifest[name]["path"]
        p = Path(override).expanduser() if override else Path(default)
        if not p.is_file():
            raise FileNotFoundError(f"Required input missing: {p}")
        expected_hash = base_input_manifest[name]["sha256"]
        actual_hash = sha256_file(p)
        if actual_hash != expected_hash:
            raise RuntimeError(f"Input hash mismatch for {name}: expected {expected_hash}, got {actual_hash}. Stopping.")
        if name in dir_manifest.get("inputs", {}) and actual_hash != dir_manifest["inputs"][name]["sha256"]:
            raise RuntimeError(f"Directional input hash mismatch for {name}; stopping.")
        chosen_paths[name] = p

    try:
        sys.path.insert(0, str(root / "src"))
        from trading_system.backtesting.portfolio import PortfolioBacktestConfig, simulate_portfolio_backtest, standard_account_spread_points
    except Exception as exc:
        raise RuntimeError(f"Could not import canonical portfolio engine: {exc}") from exc

    canonical_config = dict(ref_manifest["configuration"])
    config = PortfolioBacktestConfig(
        initial_capital=float(canonical_config["initial_capital"]),
        risk_fraction=float(canonical_config["risk_fraction"]),
        max_total_open_risk=0.06,
        commission_rate_override=float(canonical_config["commission_rate_override"]),
        entry_slippage_price=float(canonical_config["entry_slippage_price"]),
    )
    expected_config = dict(canonical_config)
    expected_config["max_total_open_risk"] = 0.06
    if normalized_json(asdict(config)) != expected_config:
        actual = normalized_json(asdict(config))
        differences = {k: (expected_config.get(k), actual.get(k)) for k in set(expected_config) | set(actual) if expected_config.get(k) != actual.get(k)}
        raise RuntimeError(f"Constructed 6% config changes more than the requested cap: {differences}. Stopping.")

    plans = pd.read_csv(chosen_paths["plans"])
    plans["setup_id"] = plans["setup_id"].astype(str)
    plans["strategy"] = plans["strategy"].astype(str).str.strip().str.lower()
    plans["entry_time"] = pd.to_datetime(plans["entry_time"], utc=True, errors="raise")
    if plans["setup_id"].duplicated().any():
        raise RuntimeError("Duplicate setup_id in saved plans; stopping.")
    if len(plans) != EXPECTED["plans"]:
        raise RuntimeError(f"Expected {EXPECTED['plans']} plans, found {len(plans)}.")
    strategy_counts = plans["strategy"].value_counts().to_dict()
    expected_counts = {"price_action": EXPECTED["pa_plans"], "trendline_break": EXPECTED["trendline_plans"], "david_paul_reverse_divergence": EXPECTED["dp_plans"]}
    if strategy_counts != expected_counts:
        raise RuntimeError(f"Unexpected strategy plan counts: {strategy_counts}; expected {expected_counts}. Stopping.")

    pa_mask = plans["strategy"].eq("price_action")
    origin_map = map_pa_origins(set(plans.loc[pa_mask, "setup_id"]), chosen_paths["h1"])
    origin_df = pd.DataFrame([{"setup_id": key, **value} for key, value in origin_map.items()])
    enriched = plans.merge(origin_df, on="setup_id", how="left", validate="one_to_one")
    pa_rej = enriched["strategy"].eq("price_action") & enriched["origin_pattern"].eq("REJECTION")
    bull_rej = pa_rej & enriched["origin_direction"].eq("bullish")
    bear_rej = pa_rej & enriched["origin_direction"].eq("bearish")
    actual_split = (int(pa_rej.sum()), int(bull_rej.sum()), int(bear_rej.sum()))
    expected_split = (EXPECTED["rejection_plans"], EXPECTED["bullish_rejection_plans"], EXPECTED["bearish_rejection_plans"])
    if actual_split != expected_split:
        raise RuntimeError(f"Unexpected H1 REJECTION split {actual_split}; expected {expected_split}. Stopping.")

    for audit_path in [old_audit_path, directional_audit_path]:
        audit = pd.read_csv(audit_path)
        if "sources_agree" in audit and not audit["sources_agree"].astype(bool).all():
            raise RuntimeError(f"Prior origin audit has disagreement: {audit_path}")
        if set(audit["setup_id"].astype(str)) != set(enriched.loc[pa_rej, "setup_id"].astype(str)):
            raise RuntimeError(f"H1 REJECTION IDs differ from saved audit: {audit_path}")
        if "hash_origin_direction" in audit:
            direction_ref = audit.set_index("setup_id")["hash_origin_direction"].astype(str).to_dict()
            for row in enriched.loc[pa_rej, ["setup_id", "origin_direction"]].itertuples(index=False):
                if direction_ref.get(str(row.setup_id)) != str(row.origin_direction):
                    raise RuntimeError(f"H1 origin direction mismatch for setup {row.setup_id}")

    ref_metrics = pd.read_csv(ref_metrics_path)
    dir_metrics = pd.read_csv(directional_metrics_path)
    def exact_row(df: pd.DataFrame, scenario: str) -> dict[str, Any]:
        rows = df.loc[df["scenario"].astype(str).eq(scenario)]
        if len(rows) != 1:
            raise RuntimeError(f"Expected one saved 4% row for {scenario}, found {len(rows)}")
        return rows.iloc[0].to_dict()

    # Ensure the canonical 4% metrics still represent the saved annual reference; 6% is expected to differ.
    combo4 = exact_row(ref_metrics, "COMBINED_BASELINE")
    for key, expected in [("net_closed_pnl", EXPECTED["combined_pnl_4pct"]), ("opened", EXPECTED["combined_opened_4pct"]), ("closed", EXPECTED["combined_closed_4pct"]), ("skipped_max_total_open_risk", EXPECTED["combined_risk_skips_4pct"])]:
        if abs(float(combo4[key]) - float(expected)) > (5.0 if key == "net_closed_pnl" else 0.000001):
            raise RuntimeError(f"Canonical 4% COMBINED_BASELINE.{key} no longer matches reference: {combo4[key]}")

    m1 = pd.read_parquet(chosen_paths["m1"])
    if "timestamp" not in m1.columns:
        raise RuntimeError("Saved M1 data have no timestamp column.")
    m1["timestamp"] = pd.to_datetime(m1["timestamp"], utc=True, errors="raise")
    m1["spread"] = standard_account_spread_points(m1["timestamp"])
    news = pd.read_parquet(chosen_paths["news"])

    def plain(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.drop(columns=["origin_pattern", "origin_time", "origin_direction"], errors="ignore").copy()

    pa_plans = enriched.loc[enriched["strategy"].eq("price_action")].copy()
    trendline_plans = enriched.loc[enriched["strategy"].eq("trendline_break")].copy()
    dp_plans = enriched.loc[enriched["strategy"].eq("david_paul_reverse_divergence")].copy()
    rej_ids = set(enriched.loc[pa_rej, "setup_id"].astype(str))
    bull_ids = set(enriched.loc[bull_rej, "setup_id"].astype(str))
    bear_ids = set(enriched.loc[bear_rej, "setup_id"].astype(str))
    scenarios: dict[str, pd.DataFrame] = {
        "PA_BASELINE_6PCT": pa_plans,
        "PA_NO_H1_REJECTION_6PCT": pa_plans.loc[~pa_plans.setup_id.isin(rej_ids)].copy(),
        "PA_NO_BULLISH_H1_REJECTION_6PCT": pa_plans.loc[~pa_plans.setup_id.isin(bull_ids)].copy(),
        "PA_NO_BEARISH_H1_REJECTION_6PCT": pa_plans.loc[~pa_plans.setup_id.isin(bear_ids)].copy(),
        "TRENDLINE_BASELINE_6PCT": trendline_plans,
        "DP_BASELINE_6PCT": dp_plans,
        "COMBINED_BASELINE_6PCT": enriched,
        "COMBINED_NO_PA_H1_REJECTION_6PCT": enriched.loc[~enriched.setup_id.isin(rej_ids)].copy(),
        "COMBINED_NO_BULLISH_PA_H1_REJECTION_6PCT": enriched.loc[~enriched.setup_id.isin(bull_ids)].copy(),
        "COMBINED_NO_BEARISH_PA_H1_REJECTION_6PCT": enriched.loc[~enriched.setup_id.isin(bear_ids)].copy(),
    }
    expected_scenario_plan_counts = {
        "PA_BASELINE_6PCT": 1248,
        "PA_NO_H1_REJECTION_6PCT": 854,
        "PA_NO_BULLISH_H1_REJECTION_6PCT": 1065,
        "PA_NO_BEARISH_H1_REJECTION_6PCT": 1037,
        "TRENDLINE_BASELINE_6PCT": 772,
        "DP_BASELINE_6PCT": 201,
        "COMBINED_BASELINE_6PCT": 2221,
        "COMBINED_NO_PA_H1_REJECTION_6PCT": 1827,
        "COMBINED_NO_BULLISH_PA_H1_REJECTION_6PCT": 2038,
        "COMBINED_NO_BEARISH_PA_H1_REJECTION_6PCT": 2010,
    }
    for name, frame in scenarios.items():
        if len(frame) != expected_scenario_plan_counts[name]:
            raise RuntimeError(f"Unexpected plan count for {name}: {len(frame)}")

    out_dir.mkdir(parents=True, exist_ok=False)
    metrics: list[dict[str, Any]] = []
    monthly: list[dict[str, Any]] = []
    for name, scenario_plans in scenarios.items():
        scenario_dir = out_dir / name.lower()
        scenario_dir.mkdir()
        print(f"Running {name} ({len(scenario_plans):,} saved plans) ...", flush=True)
        equity, trades, engine_result = simulate_portfolio_backtest(
            plain(scenario_plans), m1=m1, news_events=news, config=config
        )
        equity.to_parquet(scenario_dir / "equity_curve.parquet", index=False)
        trades.to_csv(scenario_dir / "trade_log.csv", index=False)
        (scenario_dir / "engine_result.json").write_text(
            json.dumps(engine_result if isinstance(engine_result, dict) else {"result": str(engine_result)}, indent=2, default=str),
            encoding="utf-8",
        )
        result = scenario_metrics(name, scenario_plans, equity, trades, float(config.initial_capital))
        metrics.append(result)
        monthly.extend(monthly_metrics(name, trades))
        print(
            f"{name}: plans={result['plans']:,}, opened={result['opened']:,}, closed={result['closed']:,}, "
            f"risk_skips={result['skipped_max_total_open_risk']:,}, net_closed=${result['net_closed_pnl']:,.2f}, "
            f"PF={result['profit_factor']:.4f}, DD={result['max_drawdown_pct']:.2%}",
            flush=True,
        )
        del equity, trades

    metrics_df = pd.DataFrame(metrics)
    monthly_df = pd.DataFrame(monthly)
    metrics_df.to_csv(out_dir / "scenario_metrics_6pct.csv", index=False)
    monthly_df.to_csv(out_dir / "monthly_performance_6pct.csv", index=False)

    # Construct a transparent comparison against already-saved 4% metrics.
    ref_rows = {name: exact_row(ref_metrics, name) for name in ["PA_BASELINE", "PA_NO_H1_REJECTION", "COMBINED_BASELINE", "COMBINED_NO_PA_H1_REJECTION"]}
    dir_rows = {name: exact_row(dir_metrics, name) for name in [
        "PA_NO_BULLISH_H1_REJECTION", "PA_NO_BEARISH_H1_REJECTION",
        "COMBINED_NO_BULLISH_PA_H1_REJECTION", "COMBINED_NO_BEARISH_PA_H1_REJECTION"
    ]}
    prior_standalone_4pct = {
        "TRENDLINE_BASELINE_6PCT": {"net_closed_pnl": -2170.16, "profit_factor": 0.9416, "win_rate": 0.3554, "expectancy_r": -0.0257, "max_drawdown_pct": -0.3419, "reference_source": "saved corrected_strategy_comparison.csv, 4% canonical audit summary"},
        "DP_BASELINE_6PCT": {"net_closed_pnl": 2155.39, "profit_factor": 1.2781, "win_rate": 0.4749, "expectancy_r": 0.1578, "max_drawdown_pct": -0.0817, "reference_source": "saved corrected_strategy_comparison.csv, 4% canonical audit summary"},
    }
    compare_map = {
        "PA_BASELINE_6PCT": (ref_rows["PA_BASELINE"], "PA_BASELINE"),
        "PA_NO_H1_REJECTION_6PCT": (ref_rows["PA_NO_H1_REJECTION"], "PA_NO_H1_REJECTION"),
        "PA_NO_BULLISH_H1_REJECTION_6PCT": (dir_rows["PA_NO_BULLISH_H1_REJECTION"], "PA_NO_BULLISH_H1_REJECTION"),
        "PA_NO_BEARISH_H1_REJECTION_6PCT": (dir_rows["PA_NO_BEARISH_H1_REJECTION"], "PA_NO_BEARISH_H1_REJECTION"),
        "TRENDLINE_BASELINE_6PCT": (prior_standalone_4pct["TRENDLINE_BASELINE_6PCT"], "TRENDLINE_BASELINE_4PCT_SAVED_SUMMARY"),
        "DP_BASELINE_6PCT": (prior_standalone_4pct["DP_BASELINE_6PCT"], "DP_BASELINE_4PCT_SAVED_SUMMARY"),
        "COMBINED_BASELINE_6PCT": (ref_rows["COMBINED_BASELINE"], "COMBINED_BASELINE"),
        "COMBINED_NO_PA_H1_REJECTION_6PCT": (ref_rows["COMBINED_NO_PA_H1_REJECTION"], "COMBINED_NO_PA_H1_REJECTION"),
        "COMBINED_NO_BULLISH_PA_H1_REJECTION_6PCT": (dir_rows["COMBINED_NO_BULLISH_PA_H1_REJECTION"], "COMBINED_NO_BULLISH_PA_H1_REJECTION"),
        "COMBINED_NO_BEARISH_PA_H1_REJECTION_6PCT": (dir_rows["COMBINED_NO_BEARISH_PA_H1_REJECTION"], "COMBINED_NO_BEARISH_PA_H1_REJECTION"),
    }
    metric_key_map = {
        "net_closed_pnl": "net_closed_pnl",
        "profit_factor": "profit_factor",
        "win_rate": "win_rate",
        "expectancy_r": "expectancy_r",
        "max_drawdown_pct": "max_drawdown_pct",
        "opened": "opened",
        "closed": "closed",
        "skipped_max_total_open_risk": "skipped_max_total_open_risk",
    }
    new_by_name = {row["scenario"]: row for row in metrics}
    compare_rows = []
    for new_name, (old, old_name) in compare_map.items():
        new = new_by_name[new_name]
        row = {"scenario_6pct": new_name, "reference_scenario_4pct": old_name,
               "reference_source": old.get("reference_source", "hash-verified saved 4% experiment output")}
        for key in metric_key_map:
            old_val = old.get(key)
            new_val = new.get(key)
            try:
                old_val_f = float(old_val) if old_val is not None and pd.notna(old_val) else np.nan
                new_val_f = float(new_val) if new_val is not None and pd.notna(new_val) else np.nan
            except (TypeError, ValueError):
                old_val_f = new_val_f = np.nan
            row[f"{key}_4pct"] = old_val_f
            row[f"{key}_6pct"] = new_val_f
            row[f"{key}_delta_6_minus_4"] = new_val_f - old_val_f if pd.notna(old_val_f) and pd.notna(new_val_f) else np.nan
        compare_rows.append(row)
    compare_df = pd.DataFrame(compare_rows)
    compare_df.to_csv(out_dir / "comparison_4pct_vs_6pct.csv", index=False)

    input_manifest = {
        key: {"path": str(path.resolve()), "sha256": sha256_file(path)}
        for key, path in chosen_paths.items()
    }
    manifest = {
        "purpose": "Saved-plan sensitivity experiment changing only max_total_open_risk from 4% to 6%.",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "engine": {"worktree": str(root), "commit": current_commit, "branch": git_value(root, ["branch", "--show-current"]), "portfolio_py": str(portfolio_path), "portfolio_py_sha256": portfolio_hash},
        "reference_4pct": {"directory": str(ref_dir), "manifest_sha256": sha256_file(ref_manifest_path), "baseline_reconciliation": ref_manifest.get("baseline_reconciliation"), "configuration": canonical_config},
        "directional_reference_4pct": {"directory": str(directional_dir), "manifest_sha256": sha256_file(directional_manifest_path), "manifest_output_hashes_checked": True},
        "configuration_6pct": normalized_json(asdict(config)),
        "configuration_change": {"field": "max_total_open_risk", "from": 0.04, "to": 0.06, "all_other_config_fields_unchanged": True},
        "inputs": input_manifest,
        "plan_counts": {"all": int(len(plans)), "PA": int(pa_mask.sum()), "Trendline": int((plans.strategy == "trendline_break").sum()), "DP": int((plans.strategy == "david_paul_reverse_divergence").sum()), "H1_REJECTION_all": int(pa_rej.sum()), "H1_REJECTION_bullish": int(bull_rej.sum()), "H1_REJECTION_bearish": int(bear_rej.sum())},
        "scenarios_run": list(scenarios),
        "signals_regenerated": False,
        "phase7c_collector_rerun": False,
        "filter_scope": "Filter only PA plan H1-origin REJECTION IDs. REJECTION at M15 confirmation or M5 execution role remains untouched.",
        "drawdown_method": "Recomputed from the time-ordered equity curve as running-peak equity percentage and cash decline; engine_result global min-vs-global max fields are not used.",
        "notes": [
            "Standalone Trendline and DP 4% comparator values are from the prior corrected annual comparison summary; no new 4% replays were run.",
            "All 6% scenarios use the same saved approved plan set, M1 data, historical news, spread function, stop-first execution rule, costs, slippage and rollover/session configuration.",
            "Results are a single annual in-sample path, not out-of-sample evidence. No production strategy code is modified."
        ],
        "outputs_sha256": {},
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    lines = [
        "# 6% maximum total open-risk experiment",
        "",
        f"Engine commit: `{current_commit}`",
        f"Changed only `max_total_open_risk`: 4% -> 6% (all other config fields verified unchanged).",
        "Saved approved annual plans and historical data were reused; no signal generation or Phase 7C collector was run.",
        "",
        "## Results at 6%",
        "",
        "| Scenario | Plans | Opened | Closed | Risk skips | Net closed P/L | PF | Win rate | Expectancy R | Max DD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in metrics:
        lines.append(f"| {r['scenario']} | {r['plans']} | {r['opened']} | {r['closed']} | {r['skipped_max_total_open_risk']} | ${r['net_closed_pnl']:,.2f} | {r['profit_factor']:.4f} | {r['win_rate']:.2%} | {r['expectancy_r']:.4f} | {r['max_drawdown_pct']:.2%} |")
    lines += ["", "## Comparison with saved 4% metrics", "", "See `comparison_4pct_vs_6pct.csv` for P/L, PF, win rate, expectancy, DD, opened/closed counts and risk-skip deltas.", "", "## Interpretation limitations", "", "- Monthly P/L is assigned by trade exit month, not entry month or monthly mark-to-market return.", "- The PA/Combined 4% comparator rows are read from hash-verified saved ablation outputs. Standalone Trendline and DP 4% figures are carried forward from the prior corrected annual comparison summary; their 6% scenarios are newly simulated here.", "- More open-risk capacity changes which overlapping saved plans can execute, so combined changes include portfolio interaction effects.", "- These are single-period in-sample counterfactuals; no production rules were changed.", ""]
    (out_dir / "risk_cap_6pct_report.md").write_text("\n".join(lines), encoding="utf-8")

    # Hash every generated file except the manifest itself so the output set can be audited later.
    manifest["outputs_sha256"] = {}
    for artifact in sorted(out_dir.rglob("*")):
        if artifact.is_file() and artifact.name != "run_manifest.json":
            manifest["outputs_sha256"][artifact.relative_to(out_dir).as_posix()] = sha256_file(artifact)
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")

    print(f"\nReport: {out_dir / 'risk_cap_6pct_report.md'}")
    print(f"Metrics: {out_dir / 'scenario_metrics_6pct.csv'}")
    print(f"Monthly: {out_dir / 'monthly_performance_6pct.csv'}")
    print(f"4% vs 6%: {out_dir / 'comparison_4pct_vs_6pct.csv'}")
    print(f"Manifest: {out_dir / 'run_manifest.json'}")
    print("Baseline 4% outputs were validated and reused as comparator; no annual signal replay or Phase 7C collector was rerun.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
