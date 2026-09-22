from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def annotate_zone_retests(
    bars: pd.DataFrame,
    zones: pd.DataFrame,
    cvd: pd.DataFrame | None = None,
    max_retests_per_zone: int = 8,
) -> pd.DataFrame:
    """Describe Supply/Demand retests and optional CVD confirmation.

    This is an evidence/event layer. It deliberately does not create BUY/SELL orders.
    """
    b = bars.copy()
    b["timestamp"] = pd.to_datetime(b["timestamp"], utc=True, errors="raise")
    b = b.sort_values("timestamp").reset_index(drop=True)
    z = zones.copy()
    if z.empty:
        return pd.DataFrame()
    z["created_at"] = pd.to_datetime(z["created_at"], utc=True, errors="raise")
    z = z.sort_values("created_at").reset_index(drop=True)
    z["zone_id"] = np.arange(len(z), dtype=int)

    if cvd is not None and not cvd.empty:
        c = cvd.copy()
        c["timestamp"] = pd.to_datetime(c["timestamp"], utc=True, errors="raise")
        c = c.sort_values("timestamp")
    else:
        c = None

    bar_ts = pd.Index(b["timestamp"])
    highs = pd.to_numeric(b["high"], errors="coerce").to_numpy(float)
    lows = pd.to_numeric(b["low"], errors="coerce").to_numpy(float)
    closes = pd.to_numeric(b["close"], errors="coerce").to_numpy(float)
    rows: list[dict] = []

    for _, zone in z.iterrows():
        lo, hi = sorted((float(zone["proximal"]), float(zone["distal"])))
        start = int(bar_ts.searchsorted(zone["created_at"], side="right"))
        if start >= len(b):
            continue
        touched = np.flatnonzero((highs[start:] >= lo) & (lows[start:] <= hi)) + start
        for retest_number, idx in enumerate(touched[:max_retests_per_zone], start=1):
            close = closes[idx]
            zone_type = str(zone["zone_type"])
            rejection = (close > hi) if zone_type == "demand" else (close < lo)
            invalidated = (close < lo) if zone_type == "demand" else (close > hi)
            rec = {
                "timestamp": b.iloc[idx]["timestamp"],
                "zone_id": int(zone["zone_id"]),
                "zone_type": zone_type,
                "zone_strength": str(zone.get("strength", "unknown")),
                "zone_evidence_score": float(zone.get("evidence_score", np.nan)),
                "retest_number": retest_number,
                "zone_fresh_before_retest": bool(zone.get("fresh", False)) and retest_number == 1,
                "in_zone": True,
                "rejection_after_touch": bool(rejection),
                "zone_invalidated_at_bar": bool(invalidated),
            }
            if c is not None:
                one = pd.merge_asof(
                    pd.DataFrame({"timestamp": [b.iloc[idx]["timestamp"]]}),
                    c,
                    on="timestamp",
                    direction="backward",
                ).iloc[0]
                for col in ["delta", "cvd", "cvd_status", "flow_coverage", "positive_delta_imbalance", "negative_delta_imbalance", "proxy_delta", "proxy_flow", "flow_status", "flow_verified"]:
                    if col in one.index:
                        rec[f"cvd_{col}"] = one[col]
            else:
                rec["cvd_status"] = "UNAVAILABLE"
            rows.append(rec)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["timestamp", "zone_id"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Annotate Supply/Demand retests with optional CVD evidence.")
    parser.add_argument("--bars", type=Path, required=True)
    parser.add_argument("--zones", type=Path, required=True)
    parser.add_argument("--cvd", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cvd = pd.read_parquet(args.cvd) if args.cvd and args.cvd.exists() else None
    out = annotate_zone_retests(pd.read_parquet(args.bars), pd.read_parquet(args.zones), cvd)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.output, index=False)
    print(f"ZONE_RETEST_ROWS={len(out):,} -> {args.output.resolve()}")


if __name__ == "__main__":
    main()
