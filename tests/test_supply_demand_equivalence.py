from __future__ import annotations

import numpy as np
import pandas as pd

from trading_system.analysis.supply_demand import annotate_zones, detect_zones, SUPPLY_DEMAND_ENGINE_VERSION


def legacy_annotate(df: pd.DataFrame, zones):
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
    work = work.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
    prior_high = work.high.astype(float).rolling(100, min_periods=20).max().shift(1)
    prior_low = work.low.astype(float).rolling(100, min_periods=20).min().shift(1)
    rows = []
    for z in zones:
        lo, hi = sorted((z.proximal, z.distal))
        touch_indices = []
        invalidated = False
        for j, row in work.iterrows():
            if row.timestamp <= z.created_at:
                continue
            touched = float(row.high) >= lo and float(row.low) <= hi
            if touched:
                touch_indices.append(j)
                if z.zone_type == "demand" and float(row.close) < lo:
                    invalidated = True
                elif z.zone_type == "supply" and float(row.close) > hi:
                    invalidated = True
                if len(touch_indices) >= 3:
                    break
        first_touch = work.iloc[touch_indices[0]].timestamp if touch_indices else None
        last_touch = work.iloc[touch_indices[-1]].timestamp if touch_indices else None
        mask = work.timestamp == z.created_at
        h = prior_high[mask]
        l = prior_low[mask]
        pos = np.nan
        if len(h) and len(l) and not pd.isna(h.iloc[0]) and not pd.isna(l.iloc[0]) and float(h.iloc[0]) > float(l.iloc[0]):
            pos = (z.proximal - float(l.iloc[0])) / (float(h.iloc[0]) - float(l.iloc[0]))
        rows.append({
            "created_at": z.created_at,
            "zone_type": z.zone_type,
            "proximal": z.proximal,
            "distal": z.distal,
            "origin_timestamp": z.origin_timestamp,
            "strength": z.strength,
            "evidence_score": z.evidence_score,
            "first_touch": first_touch,
            "touch_count": len(touch_indices),
            "fresh": len(touch_indices) == 0,
            "active": not invalidated,
            "last_touch": last_touch,
            "range_position_at_creation": pos,
        })
    return pd.DataFrame(rows, columns=[
        "created_at", "zone_type", "proximal", "distal", "origin_timestamp", "strength", "evidence_score",
        "first_touch", "touch_count", "fresh", "active", "last_touch", "range_position_at_creation",
    ])


def synthetic_ohlc(n=260, seed=42):
    rng = np.random.default_rng(seed)
    base = 1900 + np.cumsum(rng.normal(0, 2.0, n))
    op = base
    cl = base + rng.normal(0, 1.2, n)
    hi = np.maximum(op, cl) + rng.uniform(0.1, 2.0, n)
    lo = np.minimum(op, cl) - rng.uniform(0.1, 2.0, n)
    return pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=n, freq="min", tz="UTC"),
        "open": op, "high": hi, "low": lo, "close": cl,
        "tick_volume": rng.integers(100, 1000, n),
    })


def test_v10_annotation_matches_legacy_reference():
    df = synthetic_ohlc()
    zones = detect_zones(df, lookback=20, displacement_multiplier=1.2, base_bars=3)
    current = annotate_zones(df, zones).sort_values("created_at").reset_index(drop=True)
    legacy = legacy_annotate(df, zones).sort_values("created_at").reset_index(drop=True)
    pd.testing.assert_frame_equal(current, legacy, check_dtype=False)



def test_engine_version_marker():
    assert SUPPLY_DEMAND_ENGINE_VERSION == "12.1"
