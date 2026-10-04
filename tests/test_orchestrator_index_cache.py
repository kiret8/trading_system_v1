import weakref

import pandas as pd
import pytest

from trading_system.strategy_v33.orchestrator import (
    StrategyOrchestratorV33,
    _BarIndex,
    _SignalIndex,
)


def _event_frame(direction, start="2025-01-01T00:00:00Z"):
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime([start], utc=True),
            "open": [1.0],
            "high": [2.0],
            "low": [0.5],
            "close": [1.5],
            "direction": [direction],
            "event": ["ENGULF"],
        }
    )


@pytest.mark.parametrize("cache_name,index_type,method_name", [
    ("_signal_cache", _SignalIndex, "_signal_index"),
    ("_bar_cache", _BarIndex, "_bar_index"),
])
def test_orchestrator_index_cache_rebuilds_on_frame_identity_mismatch(
    cache_name, index_type, method_name
):
    orchestrator = StrategyOrchestratorV33()
    stale_frame = _event_frame("bullish")
    current_frame = _event_frame("bearish", start="2025-01-02T00:00:00Z")
    cache = getattr(orchestrator, cache_name)
    stale_index = index_type(stale_frame)

    # Model an id() key reused for a different DataFrame before the old weak
    # reference's cleanup callback has removed the stale cache entry.
    cache[id(current_frame)] = (weakref.ref(stale_frame), stale_index)

    current_index = getattr(orchestrator, method_name)(current_frame)

    assert current_index is not stale_index
    if method_name == "_signal_index":
        assert current_index.matches(
            pd.Timestamp("2025-01-02T00:00:00Z"),
            "bearish",
            {"ENGULF"},
        )
    else:
        assert current_index.df["timestamp"].tolist() == current_frame["timestamp"].tolist()
