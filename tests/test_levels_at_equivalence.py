import numpy as np
import pandas as pd

from trading_system.strategy_v33.context import candle_availability_times
from trading_system.strategy_v33.price_action_strategy import _frame, _levels_at


def _reference_trend_zone_levels(ts, trend_h1, zones_h1):
    """Original per-row pandas lookup, kept verbatim as the reference."""
    levels = []
    target_ns = pd.Timestamp(ts).value
    if trend_h1 is not None and not trend_h1.empty:
        t = _frame(trend_h1)
        if not t.empty:
            available_ns = candle_availability_times(
                t["timestamp"], "H1"
            ).as_unit("ns").asi8
            pos = int(np.searchsorted(available_ns, target_ns, side="right"))
            if pos > 0:
                row = t.iloc[pos - 1]
                try:
                    lv = float(row.line_value)
                    if int(float(row.touches)) >= 3:
                        levels.append((lv, f"H1_trendline_{str(row.trendline_kind).lower()}"))
                except Exception:
                    pass
    if zones_h1 is not None and not zones_h1.empty:
        z = zones_h1
        time_col = next((c for c in ("timestamp", "created_at", "origin_timestamp") if c in z.columns), None)
        if time_col is not None:
            z = z.copy()
            z[time_col] = pd.to_datetime(z[time_col], utc=True, errors="raise")
            if not z[time_col].is_monotonic_increasing:
                z = z.sort_values(time_col)
            available_ns = candle_availability_times(
                z[time_col], "H1"
            ).as_unit("ns").asi8
            pos = int(np.searchsorted(available_ns, target_ns, side="right"))
            if pos > 0:
                for _, r in z.iloc[max(0, pos - 10):pos].iterrows():
                    try:
                        levels.append((float(r["proximal"]), f"H1_zone_{str(r.get('zone_type','')).lower()}"))
                        levels.append((float(r["distal"]), f"H1_zone_{str(r.get('zone_type','')).lower()}"))
                    except Exception:
                        continue
    return levels


def _probe_times(frames):
    stamps = set()
    for f in frames:
        if f is None or f.empty:
            continue
        col = next((c for c in ("timestamp", "created_at", "origin_timestamp") if c in f.columns), None)
        if col is None:
            continue
        for v in pd.to_datetime(f[col], utc=True):
            stamps.update({v - pd.Timedelta(seconds=1), v, v + pd.Timedelta(seconds=1)})
        for v in candle_availability_times(f[col], "H1"):
            stamps.update({v - pd.Timedelta(seconds=1), v, v + pd.Timedelta(seconds=1)})
    return sorted(stamps)


def _assert_same(trend, zones):
    probes = _probe_times([trend, zones]) or [pd.Timestamp("2025-01-01", tz="UTC")]
    for ts in probes:
        got = _levels_at(ts, trend_h1=trend, zones_h1=zones)
        assert got == _reference_trend_zone_levels(ts, trend, zones), ts


def _trend(n=8):
    ts = pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame({
        "timestamp": ts,
        "trendline_kind": ["Support", "RESISTANCE"] * (n // 2),
        "touches": [2, 3, 4, "3", np.nan, "bad", 3.0, 5][:n],
        "line_value": [100.0, 101.5, "102.25", 103.0, 104.0, 105.0, np.nan, 107.0][:n],
    })


def _zones(n=15):
    ts = pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC")
    zones = pd.DataFrame({
        "created_at": ts,
        "zone_type": ["Demand", "SUPPLY", None] * (n // 3),
        "proximal": pd.Series([float(i) for i in range(n)], dtype=object),
        "distal": pd.Series([float(i) + 0.5 for i in range(n)], dtype=object),
    })
    zones.loc[4, "distal"] = "bad"       # partial row: proximal kept, distal dropped
    zones.loc[6, "proximal"] = "bad"     # whole row dropped
    return zones


def test_levels_at_trend_and_zones_match_reference_across_boundaries():
    _assert_same(_trend(), _zones())


def test_levels_at_empty_and_missing_inputs_match_reference():
    _assert_same(None, None)
    _assert_same(pd.DataFrame(), pd.DataFrame())
    _assert_same(_trend().iloc[:0], _zones().iloc[:0])
    # Zones without a time column are ignored; trend without needed columns yields no level.
    _assert_same(_trend().drop(columns=["touches"]), _zones().rename(columns={"created_at": "x"}))
    _assert_same(_trend().drop(columns=["line_value", "trendline_kind"]), _zones().drop(columns=["zone_type"]))
    _assert_same(_trend(), _zones().drop(columns=["distal"]))


def test_levels_at_unsorted_and_duplicate_inputs_match_reference():
    trend = _trend()
    shuffled_trend = pd.concat([trend.iloc[::-1], trend.iloc[[2]]], ignore_index=True)
    zones = _zones()
    shuffled_zones = pd.concat([zones.iloc[::-1], zones.iloc[[7]]], ignore_index=True)
    _assert_same(shuffled_trend, shuffled_zones)
    _assert_same(trend, shuffled_zones)
    _assert_same(shuffled_trend, zones)


def test_levels_at_only_latest_ten_zones_are_used():
    zones = _zones(15)
    ts = candle_availability_times(zones["created_at"], "H1")[-1]
    got = _levels_at(ts, zones_h1=zones)
    assert got == _reference_trend_zone_levels(ts, None, zones)
    assert len(got) <= 20
    assert all(not (lvl < 5.0) for lvl, _ in got)  # zones 0-4 are outside the latest 10


def test_levels_at_other_zone_time_columns_match_reference():
    zones = _zones().rename(columns={"created_at": "origin_timestamp"})
    _assert_same(_trend(), zones)
    zones = _zones().rename(columns={"created_at": "timestamp"})
    _assert_same(_trend(), zones)