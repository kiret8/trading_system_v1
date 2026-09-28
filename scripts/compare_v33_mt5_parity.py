from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


STRATEGIES = {
    "david_paul_reverse_divergence",
    "price_action",
    "trendline_break",
}


def load_native(path: Path) -> pd.DataFrame:
    x = pd.read_csv(path)
    if x.empty:
        return x
    x["trigger_time_utc"] = pd.to_datetime(x["trigger_time_utc"], utc=True, errors="raise")
    for c in ("entry_price", "stop_price", "target_price"):
        x[c] = pd.to_numeric(x[c], errors="coerce")
    return x[x["strategy"].isin(STRATEGIES)].sort_values(
        ["trigger_time_utc", "strategy", "direction"]
    ).reset_index(drop=True)


def load_python(path: Path) -> pd.DataFrame:
    x = pd.read_parquet(path).copy()
    needed = {"entry_time", "strategy", "direction", "entry_price", "stop_price", "target_price"}
    missing = needed - set(x.columns)
    if missing:
        raise ValueError(f"Python trade plans missing columns: {sorted(missing)}")
    x["trigger_time_utc"] = pd.to_datetime(x["entry_time"], utc=True, errors="raise")
    for c in ("entry_price", "stop_price", "target_price"):
        x[c] = pd.to_numeric(x[c], errors="coerce")
    x = x[x["strategy"].isin(STRATEGIES)].copy()
    return x.sort_values(["trigger_time_utc", "strategy", "direction"]).reset_index(drop=True)


def compare(native: pd.DataFrame, python: pd.DataFrame, price_tol: float) -> pd.DataFrame:
    cols = ["trigger_time_utc", "strategy", "direction"]
    n = native.copy()
    p = python.copy()
    n["_source"] = "native"
    p["_source"] = "python"
    merged = n.merge(
        p,
        on=cols,
        how="outer",
        suffixes=("_native", "_python"),
        indicator=True,
    )
    for c in ("entry_price", "stop_price", "target_price"):
        merged[f"{c}_abs_diff"] = (
            merged[f"{c}_native"] - merged[f"{c}_python"]
        ).abs()
    merged["matched"] = (
        merged["_merge"].eq("both")
        & merged["entry_price_abs_diff"].le(price_tol)
        & merged["stop_price_abs_diff"].le(price_tol)
        & merged["target_price_abs_diff"].le(price_tol)
    )
    return merged


def main() -> None:
    p = argparse.ArgumentParser(description="Compare native V33.20 MT5 signals with Python trade plans.")
    p.add_argument("--native", type=Path, required=True, help="MT5 native_signals.csv")
    p.add_argument(
        "--python",
        type=Path,
        default=Path("data/processed/v33_lifecycle/trade_plans.parquet"),
    )
    p.add_argument("--price-tol", type=float, default=0.05)
    p.add_argument("--output", type=Path, default=Path("data/processed/v33_20_parity/parity_comparison.csv"))
    args = p.parse_args()

    native = load_native(args.native)
    python = load_python(args.python)
    report = compare(native, python, args.price_tol)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.output, index=False)

    common = report[report["_merge"].eq("both")]
    matched = int(report["matched"].sum())
    native_only = int(report["_merge"].eq("left_only").sum())
    python_only = int(report["_merge"].eq("right_only").sum())

    print(f"NATIVE_ROWS={len(native):,}")
    print(f"PYTHON_ROWS={len(python):,}")
    print(f"COMMON_KEYS={len(common):,}")
    print(f"MATCHED={matched:,}")
    print(f"NATIVE_ONLY={native_only:,}")
    print(f"PYTHON_ONLY={python_only:,}")
    print(f"OUTPUT={args.output.resolve()}")


if __name__ == "__main__":
    main()
