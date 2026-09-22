import pandas as pd

from trading_system.analysis.cvd import (
    build_cvd_bars, classify_tick_flow, build_tick_flow_proxy, build_proxy_flow_bars
)
from trading_system.analysis.zone_retest import annotate_zone_retests


def test_tick_flags_produce_verified_signed_delta():
    ticks = pd.DataFrame({
        "timestamp": pd.to_datetime(["2025-01-01T00:00:01Z", "2025-01-01T00:00:02Z", "2025-01-01T00:00:03Z"]),
        "flags": [32, 64, 0], "volume_real": [2.0, 1.0, 5.0]
    })
    out = classify_tick_flow(ticks)
    assert out["signed_delta"].tolist() == [2.0, -1.0, 0.0]
    assert int(out["verified_flow"].sum()) == 2


def test_cvd_bar_alignment_and_status():
    bars = pd.DataFrame({
        "timestamp": pd.to_datetime(["2025-01-01T00:00:00Z", "2025-01-01T00:01:00Z"]),
        "high": [3, 4], "low": [0, 1], "close": [2, 3]
    })
    ticks = pd.DataFrame({
        "timestamp": pd.to_datetime(["2025-01-01T00:00:01Z", "2025-01-01T00:00:02Z", "2025-01-01T00:01:01Z"]),
        "flags": [32, 64, 32], "volume_real": [2.0, 1.0, 1.0]
    })
    out = build_cvd_bars(ticks, bars)
    assert out["delta"].tolist() == [1.0, 1.0]
    assert out["cvd"].tolist() == [1.0, 2.0]
    assert out["cvd_status"].eq("VERIFIED").all()


def test_zone_retest_exposes_optional_cvd_evidence():
    bars = pd.DataFrame({
        "timestamp": pd.to_datetime(["2025-01-01T00:00:00Z", "2025-01-01T00:01:00Z"]),
        "high": [5.0, 4.0], "low": [0.0, 1.0], "close": [4.0, 3.5]
    })
    zones = pd.DataFrame({
        "created_at": [pd.Timestamp("2024-12-31T23:59:00Z")], "zone_type": ["demand"],
        "proximal": [3.0], "distal": [4.0], "strength": ["strong"], "evidence_score": [80.0], "fresh": [True]
    })
    cvd = pd.DataFrame({
        "timestamp": pd.to_datetime(["2025-01-01T00:00:00Z", "2025-01-01T00:01:00Z"]),
        "delta": [2.0, 3.0], "cvd": [2.0, 5.0], "cvd_status": ["VERIFIED", "VERIFIED"],
        "flow_coverage": [1.0, 1.0], "positive_delta_imbalance": [False, True], "negative_delta_imbalance": [False, False]
    })
    out = annotate_zone_retests(bars, zones, cvd)
    assert not out.empty
    assert "cvd_positive_delta_imbalance" in out.columns
    assert out.loc[0, "zone_type"] == "demand"


def test_proxy_flow_is_explicitly_not_verified():
    ticks = pd.DataFrame({
        "timestamp": pd.to_datetime(["2025-01-01T00:00:01Z", "2025-01-01T00:00:02Z", "2025-01-01T00:00:03Z"]),
        "bid": [10.0, 10.1, 10.0], "ask": [10.2, 10.3, 10.2], "last": [0.0, 0.0, 0.0],
        "flags": [6, 2, 4], "volume_real": [0.0, 0.0, 0.0],
    })
    out = build_tick_flow_proxy(ticks)
    assert out["flow_status"].eq("PROXY").all()
    assert not out["flow_verified"].any()
    assert out["proxy_delta"].tolist() == [0.0, 1.0, -1.0]


def test_proxy_flow_bars_cumulative():
    bars = pd.DataFrame({
        "timestamp": pd.to_datetime(["2025-01-01T00:00:00Z", "2025-01-01T00:01:00Z"]),
    })
    ticks = pd.DataFrame({
        "timestamp": pd.to_datetime(["2025-01-01T00:00:01Z", "2025-01-01T00:00:02Z", "2025-01-01T00:01:01Z"]),
        "bid": [10.0, 10.1, 10.0], "ask": [10.2, 10.3, 10.2], "last": [0.0, 0.0, 0.0],
        "volume_real": [0.0, 0.0, 0.0],
    })
    out = build_proxy_flow_bars(ticks, bars)
    assert out["proxy_delta"].tolist() == [1.0, -1.0]
    assert out["proxy_flow"].tolist() == [1.0, 0.0]
    assert out["flow_status"].eq("PROXY").all()
