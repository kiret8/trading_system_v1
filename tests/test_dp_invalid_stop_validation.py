from __future__ import annotations

import pandas as pd
import pytest

import trading_system.strategy_v33.orchestrator as orchestrator_module
from trading_system.strategy_v33.orchestrator import StrategyOrchestratorV33


def _bars() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "timestamp": pd.Timestamp("2025-01-01T00:00:00Z"),
                "open": 100.0,
                "high": 102.0,
                "low": 98.0,
                "close": 100.0,
            },
            {
                "timestamp": pd.Timestamp("2025-01-01T00:05:00Z"),
                "open": 100.0,
                "high": 102.0,
                "low": 98.0,
                "close": 100.5,
            },
            {
                "timestamp": pd.Timestamp("2025-01-01T00:10:00Z"),
                "open": 100.5,
                "high": 102.5,
                "low": 98.5,
                "close": 100.2,
            },
        ]
    )


@pytest.mark.parametrize(
    ("direction", "entry", "pivot_stop", "expected_plan_count"),
    [
        ("bullish", 100.0, 101.0, 0),
        ("bullish", 100.0, 99.0, 1),
        ("bearish", 100.0, 99.0, 0),
        ("bearish", 100.0, 101.0, 1),
    ],
)
def test_david_paul_rejects_pivot_stop_on_wrong_side_of_entry(
    monkeypatch, direction, entry, pivot_stop, expected_plan_count
):
    m15 = _bars()
    m5 = _bars()
    confirmation_time = pd.Timestamp("2025-01-01T00:10:00Z")
    trigger_time = pd.Timestamp("2025-01-01T00:10:00Z")

    monkeypatch.setattr(
        orchestrator_module,
        "find_confirmation",
        lambda *args, **kwargs: (
            pd.Series({"timestamp": confirmation_time}),
            "test_confirmation",
        ),
    )
    monkeypatch.setattr(
        orchestrator_module,
        "find_execution_trigger",
        lambda *args, **kwargs: (
            pd.Series({"timestamp": trigger_time, "close": entry}),
            "test_trigger",
        ),
    )

    origins = pd.DataFrame(
        [
            {
                "timestamp": pd.Timestamp("2025-01-01T00:00:00Z"),
                "direction": direction,
                "reference": "test-pivot-pair",
                "setup_tf": "H4",
                "price_extreme": pivot_stop,
                "ma_value": 100.0,
                "event": "test_reverse_divergence",
            }
        ]
    )

    orchestrator = StrategyOrchestratorV33()
    monkeypatch.setattr(orchestrator, "_context", lambda **kwargs: {})

    lifecycles, plans = orchestrator.david_paul(
        m15,
        m5,
        precomputed_origins=origins,
        precomputed_m15=m15,
    )

    assert len(plans) == expected_plan_count
    if expected_plan_count == 0:
        invalidated = [
            row for row in lifecycles
            if row.stage == "invalidated" and row.status == "rejected"
        ]
        assert len(invalidated) == 1
        assert invalidated[0].reason == "divergence_pivot_not_valid_at_entry"
        assert invalidated[0].metadata["entry_price"] == entry
        assert invalidated[0].metadata["stop_price"] == pivot_stop
    else:
        assert plans[0].stop_price == pivot_stop
        assert plans[0].entry_price == entry
