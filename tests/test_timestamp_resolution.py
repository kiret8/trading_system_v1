import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trading_system.strategy_v33.price_action_strategy import _levels_at


def _load_replay():
    path = Path(__file__).resolve().parents[1] / "scripts" / "simulate_final_causal_portfolio_backtest.py"
    spec = importlib.util.spec_from_file_location("replay_resolution_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _m5(unit, n=300):
    ts = pd.date_range("2025-09-10", periods=n, freq="5min", tz="UTC").as_unit(unit)
    return pd.DataFrame({"timestamp": ts, "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5})


@pytest.mark.parametrize("unit", ["ns", "us", "ms", "s"])
def test_recent_production_origins_independent_of_timestamp_resolution(unit):
    replay = _load_replay()
    m5 = _m5(unit)
    # The replay passes the full M5 history, so latest_m5 is not the last row.
    latest_pos = 200
    latest = m5["timestamp"].iloc[latest_pos]
    # distance from latest: 0, 112 (kept at the limit), 113 (dropped)
    positions = [latest_pos, latest_pos - 112, latest_pos - 113]
    origins = pd.DataFrame(
        {"timestamp": m5["timestamp"].iloc[positions].reset_index(drop=True), "direction": ["bullish"] * 3}
    )
    kept = replay._recent_production_origins(origins, m5_frame=m5, latest_m5=latest, max_m5_age=112)
    assert list(kept["timestamp"]) == list(origins["timestamp"].iloc[:2])


def test_recent_production_origins_same_result_across_resolutions():
    replay = _load_replay()
    results = []
    for unit in ("ns", "ms"):
        m5 = _m5(unit)
        origins = pd.DataFrame({"timestamp": m5["timestamp"].iloc[[10, 150, 250]], "direction": "bullish"})
        kept = replay._recent_production_origins(
            origins, m5_frame=m5, latest_m5=m5["timestamp"].iloc[260], max_m5_age=112
        )
        results.append([pd.Timestamp(t).value for t in kept["timestamp"]])
    assert results[0] == results[1] == [pd.Timestamp(_m5("ns")["timestamp"].iloc[i]).value for i in (150, 250)]


@pytest.mark.parametrize("unit", ["ns", "us", "ms"])
def test_levels_at_is_causal_for_any_timestamp_resolution(unit):
    ts = pd.date_range("2025-01-01", periods=100, freq="1h", tz="UTC").as_unit(unit)
    h1 = pd.DataFrame(
        {"timestamp": ts, "open": 1.0, "high": np.arange(100, dtype=float), "low": -np.arange(100, dtype=float), "close": 1.0}
    )
    available_at = pd.Timestamp("2025-01-01 11:00", tz="UTC")
    levels = dict(
        (name, value) for value, name in _levels_at(available_at, h1=h1)
    )
    # The index-10 H1 candle closes at 11:00; index 11 is not yet available.
    assert levels["H1_swing_high"] == 10.0
    assert levels["H1_swing_low"] == -10.0
