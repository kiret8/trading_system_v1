"""PA H1-origin REJECTION ablation on the reconciled (c7c3710) portfolio engine.

Reuses saved annual plans and historical inputs; never regenerates signals.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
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
OPENED = ("closed", "open_at_end")
CANONICAL = {
    "net_closed_pnl": 6488.18,
    "profit_factor": 1.0541,
    "win_rate": 0.3818,
    "expectancy_r": 0.0441,
    "max_drawdown_pct": -0.4443,
    "opened": 1886,
    "closed": 1883,
    "open_at_end": 3,
    "skipped_max_total_open_risk": 113,
    "plans": 2221,
}
PNL_TOLERANCE = 5.0
EXECUTION_COLUMNS = ["setup_id", "strategy", "status", "entry_time", "exit_time", "resolution",
                     "volume_lots", "risk_amount", "risk_fraction", "costs", "pnl"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git(root: Path, *args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=root, text=True, capture_output=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def read_plans(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    frame["setup_id"] = frame["setup_id"].astype(str)
    frame["strategy"] = frame["strategy"].astype(str).str.strip().str.lower()
    frame["entry_time"] = pd.to_datetime(frame["entry_time"], utc=True)
    return frame


def h1_origin_from_hash(plan_ids: set[str], h1_path: Path) -> dict[str, dict[str, str]]:
    """Invert PRIC_<sha1[:12]> of 'price_action|dir|iso|H1:iso:PATTERN' to the H1 origin."""
    h1 = pd.to_datetime(pd.read_parquet(h1_path, columns=["timestamp"])["timestamp"], utc=True)
    found: dict[str, dict[str, str]] = {}
    for ts in h1:
        iso = pd.Timestamp(ts).isoformat()
        for direction in ("bullish", "bearish"):
            for pattern in PATTERNS:
                raw = f"price_action|{direction}|{iso}|H1:{iso}:{pattern}"
                sid = "PRIC_" + hashlib.sha1(raw.encode()).hexdigest()[:12]
                if sid in plan_ids:
                    found[sid] = {"hash_origin_pattern": pattern, "hash_origin_time": iso,
                                  "hash_origin_direction": direction}
    return found


def h1_origin_from_lifecycle(plan_ids: set[str], lifecycle_path: Path) -> dict[str, set[str]]:
    """Independent evidence: origin_reference ('H1:<iso>:<PATTERN>') in saved lifecycle rows."""
    refs: dict[str, set[str]] = {}
    for chunk in pd.read_csv(lifecycle_path, usecols=["setup_id", "strategy", "origin_reference"],
                             chunksize=250_000):
        chunk = chunk[chunk["strategy"].eq("price_action") & chunk["origin_reference"].notna()
                      & chunk["setup_id"].isin(plan_ids)]
        for sid, ref in chunk[["setup_id", "origin_reference"]].drop_duplicates().itertuples(index=False):
            refs.setdefault(sid, set()).add(str(ref))
    return refs


def metrics(name: str, plans: pd.DataFrame, equity: pd.DataFrame, trades: pd.DataFrame,
            initial_capital: float) -> dict[str, Any]:
    status = trades["status"].astype(str)
    closed = trades[status.eq("closed")]
    pnl = pd.to_numeric(closed["pnl"], errors="coerce").fillna(0.0)
    gp, gl = float(pnl[pnl > 0].sum()), float(-pnl[pnl < 0].sum())
    risk = pd.to_numeric(closed["execution_risk_amount"], errors="coerce")
    ok = risk > 0
    eq = pd.to_numeric(equity["equity"], errors="coerce")
    peak = eq.cummax()
    dd_cash = eq - peak
    dd_pct = eq / peak - 1.0
    idx = dd_cash.idxmin()
    reasons = status[~status.isin(OPENED)].value_counts().to_dict()
    return {
        "scenario": name,
        "plans": int(len(plans)),
        "opened": int(status.isin(OPENED).sum()),
        "closed": int(len(closed)),
        "open_at_end": int(status.eq("open_at_end").sum()),
        "skipped_max_total_open_risk": int(reasons.get("skipped_max_total_open_risk", 0)),
        "skipped_invalid_stop": int(reasons.get("skipped_invalid_stop", 0)),
        "other_skips_json": json.dumps({k: v for k, v in reasons.items()
                                        if k not in ("skipped_max_total_open_risk", "skipped_invalid_stop")}),
        "wins": int((pnl > 0).sum()),
        "losses": int((pnl < 0).sum()),
        "win_rate": float((pnl > 0).mean()) if len(pnl) else None,
        "gross_profit": gp,
        "gross_loss": gl,
        "net_closed_pnl": float(pnl.sum()),
        "profit_factor": gp / gl if gl else None,
        "expectancy_r": float((pnl[ok] / risk[ok]).mean()) if ok.any() else None,
        "total_closed_r": float((pnl[ok] / risk[ok]).sum()) if ok.any() else None,
        "total_costs": float(pd.to_numeric(closed["costs"], errors="coerce").sum()),
        "final_equity": float(eq.iloc[-1]),
        "equity_change_from_initial": float(eq.iloc[-1] - initial_capital),
        "max_drawdown_cash": float(dd_cash.loc[idx]),
        "max_drawdown_pct": float(dd_pct.loc[dd_cash.idxmin()]),
        "max_drawdown_time": str(equity.loc[idx, "timestamp"]) if "timestamp" in equity.columns else str(idx),
        "exit_resolutions_json": json.dumps(closed["resolution"].astype(str).value_counts().to_dict(),
                                            sort_keys=True),
    }


def monthly(name: str, trades: pd.DataFrame) -> list[dict[str, Any]]:
    x = trades[trades["status"].astype(str).eq("closed")].copy()
    x["month"] = pd.to_datetime(x["exit_time"], utc=True).dt.strftime("%Y-%m")
    x["pnl"] = pd.to_numeric(x["pnl"], errors="coerce").fillna(0.0)
    rows = []
    for month, g in x.groupby("month"):
        gl = float(-g.loc[g["pnl"] < 0, "pnl"].sum())
        rows.append({"scenario": name, "month": month, "closed_trades": len(g),
                     "wins": int((g["pnl"] > 0).sum()), "net_closed_pnl": float(g["pnl"].sum()),
                     "profit_factor": float(g.loc[g["pnl"] > 0, "pnl"].sum() / gl) if gl else None})
    return rows


def md_table(frame: pd.DataFrame) -> str:
    cols = [str(c) for c in frame.columns]
    rows = [[("" if pd.isna(v) else (f"{v:,.4f}" if isinstance(v, float) else str(v))) for v in r]
            for r in frame.to_numpy()]
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols),
                      *("| " + " | ".join(r) + " |" for r in rows)])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine-root", required=True, help="Worktree whose src/ holds the verified engine.")
    ap.add_argument("--plans", required=True)
    ap.add_argument("--plans-parquet", required=True, help="Canonical phase6 parquet used by the saved run.")
    ap.add_argument("--lifecycle", required=True)
    ap.add_argument("--m1", required=True)
    ap.add_argument("--h1", required=True)
    ap.add_argument("--news", required=True)
    ap.add_argument("--reference-trade-log", required=True)
    ap.add_argument("--reference-report", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--initial-capital", type=float, default=10000.0)
    ap.add_argument("--risk-fraction", type=float, default=0.01)
    ap.add_argument("--max-total-open-risk", type=float, default=0.04)
    ap.add_argument("--commission-rate-override", type=float, default=0.0)
    ap.add_argument("--entry-slippage-price", type=float, default=0.02)
    ap.add_argument("--baseline-only", action="store_true")
    args = ap.parse_args()

    engine_root = Path(args.engine_root).resolve()
    sys.path.insert(0, str(engine_root / "src"))
    portfolio = importlib.import_module("trading_system.backtesting.portfolio")
    engine_file = Path(portfolio.__file__).resolve()
    if engine_root not in engine_file.parents:
        raise RuntimeError(f"Imported engine {engine_file} is not under {engine_root}")

    paths = {k: Path(getattr(args, k)).resolve() for k in
             ("plans", "plans_parquet", "lifecycle", "m1", "h1", "news", "reference_trade_log",
              "reference_report")}
    for k, p in paths.items():
        if not p.is_file():
            raise FileNotFoundError(f"{k}: {p}")
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    plans = read_plans(paths["plans"])
    canon = read_plans(paths["plans_parquet"])
    if plans["setup_id"].duplicated().any():
        raise ValueError("duplicate setup_id in saved plans")
    keys = ["setup_id", "strategy", "direction", "entry_time", "entry_price", "stop_price", "target_price"]
    a = plans[keys].sort_values("setup_id").reset_index(drop=True)
    b = canon[keys].sort_values("setup_id").reset_index(drop=True)
    plan_equivalence = {
        "csv_rows": len(plans), "parquet_rows": len(canon),
        "same_setup_ids": bool(a["setup_id"].equals(b["setup_id"])),
        "max_abs_price_diff": float(max((a[c] - b[c]).abs().max() for c in
                                        ("entry_price", "stop_price", "target_price")))
        if a["setup_id"].equals(b["setup_id"]) else None,
        "same_direction_strategy_time": bool(a[["strategy", "direction", "entry_time"]].equals(
            b[["strategy", "direction", "entry_time"]])) if a["setup_id"].equals(b["setup_id"]) else None,
    }
    print("plan equivalence:", plan_equivalence)

    m1 = pd.read_parquet(paths["m1"])
    m1["timestamp"] = pd.to_datetime(m1["timestamp"], utc=True)
    m1["spread"] = portfolio.standard_account_spread_points(m1["timestamp"])
    news = pd.read_parquet(paths["news"])
    cfg = portfolio.PortfolioBacktestConfig(
        initial_capital=args.initial_capital, risk_fraction=args.risk_fraction,
        max_total_open_risk=args.max_total_open_risk,
        commission_rate_override=args.commission_rate_override,
        entry_slippage_price=args.entry_slippage_price)

    def run(name: str, frame: pd.DataFrame):
        equity, trades, result = portfolio.simulate_portfolio_backtest(
            frame.reset_index(drop=True), m1=m1, news_events=news, config=cfg)
        d = out / name.lower()
        d.mkdir(exist_ok=True)
        trades.to_csv(d / "trade_log.csv", index=False)
        equity.to_parquet(d / "equity_curve.parquet", index=False)
        (d / "engine_result.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        m = metrics(name, frame, equity, trades, args.initial_capital)
        print(f"{name}: plans={m['plans']} opened={m['opened']} closed={m['closed']} "
              f"tail={m['open_at_end']} risk_skips={m['skipped_max_total_open_risk']} "
              f"net={m['net_closed_pnl']:.2f} PF={m['profit_factor']:.4f} DD={m['max_drawdown_pct']:.4f}")
        return m, trades

    # ---- baseline reconciliation
    base_m, base_trades = run("COMBINED_BASELINE", plans)
    ref_trades = pd.read_csv(paths["reference_trade_log"])
    ref_report = json.loads(paths["reference_report"].read_text(encoding="utf-8"))
    j = ref_trades.merge(base_trades, on="setup_id", how="outer", suffixes=("_ref", "_new"), indicator=True)
    both = j[j["_merge"].eq("both")]
    pnl_diff = (pd.to_numeric(both["pnl_new"]) - pd.to_numeric(both["pnl_ref"])).abs()
    status_mismatch = int((both["status_ref"] != both["status_new"]).sum())
    checks = {
        "net_pnl_abs_diff": abs(base_m["net_closed_pnl"] - CANONICAL["net_closed_pnl"]),
        "net_pnl_abs_diff_vs_saved_report": abs(base_m["net_closed_pnl"] - ref_report["net_pnl"]),
        "opened_match": base_m["opened"] == CANONICAL["opened"],
        "closed_match": base_m["closed"] == CANONICAL["closed"],
        "open_at_end_match": base_m["open_at_end"] == CANONICAL["open_at_end"],
        "risk_skips_match": base_m["skipped_max_total_open_risk"] == CANONICAL["skipped_max_total_open_risk"],
        "plans_match": base_m["plans"] == CANONICAL["plans"],
        "profit_factor_abs_diff": abs(base_m["profit_factor"] - ref_report["profit_factor"]),
        "win_rate_abs_diff": abs(base_m["win_rate"] - ref_report["win_rate"]),
        "expectancy_r_abs_diff": abs(base_m["expectancy_r"] - ref_report["R_analysis"]["expectancy_R"]),
        "max_drawdown_pct_abs_diff": abs(base_m["max_drawdown_pct"] - ref_report["max_drawdown_pct"]),
        "trade_log_rows_ref_only": int((j["_merge"] == "left_only").sum()),
        "trade_log_rows_new_only": int((j["_merge"] == "right_only").sum()),
        "trade_log_status_mismatches": status_mismatch,
        "trade_log_max_abs_pnl_diff": float(pnl_diff.max()) if len(pnl_diff) else None,
        "trade_log_rows_pnl_diff_gt_0_01": int((pnl_diff > 0.01).sum()),
    }
    passed = (checks["net_pnl_abs_diff"] <= PNL_TOLERANCE and checks["opened_match"]
              and checks["closed_match"] and checks["open_at_end_match"] and checks["risk_skips_match"]
              and checks["plans_match"] and status_mismatch == 0
              and checks["trade_log_rows_ref_only"] == 0 and checks["trade_log_rows_new_only"] == 0
              and checks["profit_factor_abs_diff"] < 5e-4
              and checks["expectancy_r_abs_diff"] < 5e-4 and checks["max_drawdown_pct_abs_diff"] < 5e-4)
    status = "PASS" if passed else "FAIL"
    print("baseline reconciliation:", status, json.dumps(checks, default=str))
    (out / "baseline_reconciliation.json").write_text(
        json.dumps({"status": status, "tolerance_closed_pnl": PNL_TOLERANCE, "canonical": CANONICAL,
                    "replayed": base_m, "checks": checks}, indent=2, default=str), encoding="utf-8")
    manifest: dict[str, Any] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "engine": {"worktree": str(engine_root), "commit": git(engine_root, "rev-parse", "HEAD"),
                   "branch": git(engine_root, "branch", "--show-current"),
                   "portfolio_py": str(engine_file), "portfolio_py_sha256": sha256_file(engine_file),
                   "portfolio_py_dirty": bool(git(engine_root, "status", "--short", "--",
                                                  "src/trading_system/backtesting/portfolio.py"))},
        "configuration": asdict(cfg),
        "config_notes": {"risk_ladder": "engine uses (1.0%,1.5%,2.0%) when risk_fraction==0.01",
                         "spread_model": "standard_account_spread_points 12/13/14 points",
                         "same_candle_both_touch": "STOP FIRST"},
        "inputs": {k: {"path": str(p), "sha256": sha256_file(p)} for k, p in paths.items()},
        "plan_equivalence_csv_vs_parquet": plan_equivalence,
        "baseline_reconciliation": {"status": status, **checks},
        "signals_regenerated": False,
    }
    if not passed:
        (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
        print("STOP: baseline not reconciled; ablation not interpreted.")
        return 3
    if args.baseline_only:
        (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
        return 0

    # ---- origin taxonomy with two independent sources
    pa = plans[plans["strategy"].eq("price_action")]
    pa_ids = set(pa["setup_id"])
    hashed = h1_origin_from_hash(pa_ids, paths["h1"])
    life = h1_origin_from_lifecycle(pa_ids, paths["lifecycle"])
    rows = []
    for sid in sorted(pa_ids):
        h = hashed.get(sid, {})
        refs = life.get(sid, set())
        lp = {r.rsplit(":", 1)[-1] for r in refs}
        rows.append({"setup_id": sid, **h, "lifecycle_origin_refs": ";".join(sorted(refs)),
                     "lifecycle_origin_pattern": ";".join(sorted(lp)),
                     "sources_agree": bool(h) and lp == {h["hash_origin_pattern"]}})
    tax = pd.DataFrame(rows)
    if not tax["sources_agree"].all():
        tax.to_csv(out / "origin_taxonomy_failures.csv", index=False)
        raise RuntimeError(f"origin taxonomy disagreement/gap in {(~tax['sources_agree']).sum()} PA plans")
    tax["origin_pattern"] = tax["hash_origin_pattern"]
    removed_ids = set(tax.loc[tax["origin_pattern"].eq("REJECTION"), "setup_id"])
    fam = tax.groupby("origin_pattern").size().rename("pa_plans").reset_index()
    fam.to_csv(out / "plan_counts_by_family.csv", index=False)

    # ---- paired scenarios
    pa_df = plans[plans["strategy"].eq("price_action")]
    drop = plans["setup_id"].isin(removed_ids)
    scenarios = {
        "PA_BASELINE": pa_df,
        "PA_NO_H1_REJECTION": pa_df[~pa_df["setup_id"].isin(removed_ids)],
        "COMBINED_BASELINE": plans,
        "COMBINED_NO_PA_H1_REJECTION": plans[~drop],
    }
    results = {"COMBINED_BASELINE": (base_m, base_trades)}
    for name, frame in scenarios.items():
        if name not in results:
            results[name] = run(name, frame)
    mdf = pd.DataFrame([results[n][0] for n in scenarios])
    mdf.to_csv(out / "scenario_metrics.csv", index=False)
    (out / "scenario_metrics.json").write_text(json.dumps(mdf.to_dict("records"), indent=2, default=str),
                                               encoding="utf-8")
    pd.DataFrame([r for n in scenarios for r in monthly(n, results[n][1])]).to_csv(
        out / "monthly_performance.csv", index=False)

    # ---- removed-plan audit (outcomes in the combined baseline and in PA baseline)
    rem = plans[drop].merge(tax.drop(columns=["origin_pattern"]), on="setup_id", validate="1:1")
    for tag, tr in (("combined_baseline", results["COMBINED_BASELINE"][1]),
                    ("pa_baseline", results["PA_BASELINE"][1])):
        sub = tr[["setup_id"] + [c for c in EXECUTION_COLUMNS if c in tr.columns and c != "setup_id"]]
        sub = sub[["setup_id", "status", "exit_time", "resolution", "risk_amount", "costs", "pnl"]]
        sub.columns = ["setup_id"] + [f"{tag}_{c}" for c in sub.columns[1:]]
        rem = rem.merge(sub, on="setup_id", how="left")
    rem["filter_rule"] = "strategy==price_action AND H1 origin pattern==REJECTION"
    rem.to_csv(out / "removed_plan_audit.csv", index=False)

    # ---- paired deltas and interaction decomposition
    def row(n: str) -> pd.Series:
        return mdf.set_index("scenario").loc[n]
    delta_rows = []
    for label, b, a_ in (("PA", "PA_BASELINE", "PA_NO_H1_REJECTION"),
                         ("COMBINED", "COMBINED_BASELINE", "COMBINED_NO_PA_H1_REJECTION")):
        rb, ra = row(b), row(a_)
        d = {"universe": label}
        for c in ("plans", "opened", "closed", "open_at_end", "skipped_max_total_open_risk", "net_closed_pnl",
                  "profit_factor", "win_rate", "expectancy_r", "max_drawdown_pct", "final_equity"):
            d[c + "_before"], d[c + "_after"], d[c + "_delta"] = rb[c], ra[c], ra[c] - rb[c]
        delta_rows.append(d)
    pd.DataFrame(delta_rows).to_csv(out / "paired_deltas.csv", index=False)

    def paired_outcomes(base_name: str, alt_name: str) -> dict[str, Any]:
        bt, at = results[base_name][1].set_index("setup_id"), results[alt_name][1].set_index("setup_id")
        rem_closed = bt.loc[bt.index.isin(removed_ids) & bt["status"].eq("closed"), "pnl"].sum()
        common = bt.index.intersection(at.index)
        changed = common[bt.loc[common, "status"].ne(at.loc[common, "status"]).to_numpy()]
        pnl_b = pd.to_numeric(bt.loc[common, "pnl"], errors="coerce").fillna(0.0)
        pnl_a = pd.to_numeric(at.loc[common, "pnl"], errors="coerce").fillna(0.0)
        return {"removed_plans_closed_pnl_in_baseline": float(rem_closed),
                "retained_plans_closed_pnl_change": float((pnl_a - pnl_b).sum()),
                "retained_plans_status_changed": int(len(changed)),
                "retained_status_transitions": pd.Series(
                    [f"{bt.loc[i, 'status']}->{at.loc[i, 'status']}" for i in changed]).value_counts().to_dict()}
    interaction = {"PA": paired_outcomes("PA_BASELINE", "PA_NO_H1_REJECTION"),
                   "COMBINED": paired_outcomes("COMBINED_BASELINE", "COMBINED_NO_PA_H1_REJECTION")}

    manifest.update({
        "filter_logic": {
            "rule": "remove plan iff strategy=='price_action' and H1 origin pattern=='REJECTION'",
            "origin_source_1": "sha1 inversion of PRIC id over 'price_action|<dir>|<iso>|H1:<iso>:<PATTERN>' using H1 timestamps",
            "origin_source_2": "origin_reference field of saved lifecycle rows (H1:<iso>:<PATTERN>)",
            "sources_agree_all_pa_plans": True,
            "m15_confirmation_and_m5_execution_rejection_retained": True,
            "removed_pa_plans": len(removed_ids), "remaining_pa_plans": len(pa_df) - len(removed_ids),
            "remaining_combined_plans": int((~drop).sum()),
            "removed_ids_sha256": hashlib.sha256("\n".join(sorted(removed_ids)).encode()).hexdigest()},
        "interaction_decomposition": interaction,
        "outputs": {p.name: sha256_file(p) for p in sorted(out.glob("*.csv")) + sorted(out.glob("*.json"))
                    if p.name != "run_manifest.json"},
    })
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")

    # ---- report
    show = ["scenario", "plans", "opened", "closed", "open_at_end", "skipped_max_total_open_risk",
            "net_closed_pnl", "profit_factor", "win_rate", "expectancy_r", "max_drawdown_pct"]
    dl = pd.DataFrame(delta_rows)
    report = f"""# PA H1-origin REJECTION ablation (reconciled engine)

Baseline reconciliation: **{status}** (engine `{manifest['engine']['commit']}`, worktree `{engine_root}`).

Signals, annual replay and Phase 7C collector were NOT rerun; saved plans were replayed through the portfolio simulator only.

## Scenario metrics
{md_table(mdf[show])}

## Paired deltas (after minus before)
{md_table(dl[[c for c in dl.columns if c == 'universe' or c.endswith('_delta')]])}

## Interaction decomposition (removed plans' own P/L vs. downstream effect on retained plans)
```json
{json.dumps(interaction, indent=2)}
```

## Baseline checks vs canonical
```json
{json.dumps(checks, indent=2, default=str)}
```

## Filter
Removed {len(removed_ids)} of {len(pa_df)} PA plans whose H1 origin family is REJECTION (verified by two independent
sources); {len(pa_df) - len(removed_ids)} PA and {int((~drop).sum())} combined plans remain. M15/M5 REJECTION roles are untouched.

## Caveats
Single 12-month path, one instrument, no confidence intervals. Capital-constrained interaction (4% open-risk cap, risk
ladder, compounding sizing) means combined deltas are path-dependent. Treat results as descriptive, not proof of causality.
"""
    (out / "pa_rejection_ablation_report.md").write_text(report, encoding="utf-8")
    print("done:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
