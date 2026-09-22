from __future__ import annotations

import pandas as pd

from trading_system.strategy_v33.smc_full import build_smc_setup_events


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z"]),
            "open": [100.0, 101.0],
            "high": [102.0, 103.0],
            "low": [99.0, 100.0],
            "close": [101.0, 102.0],
            "structure_direction": pd.Series(["bullish", pd.NA], dtype="string"),
            "structure_event": pd.Series(["BOS", pd.NA], dtype="string"),
            "fvg_bullish": pd.Series([True, pd.NA], dtype="boolean"),
            "fvg_bearish": pd.Series([False, pd.NA], dtype="boolean"),
            "ob_bullish": pd.Series([pd.NA, pd.NA], dtype="boolean"),
            "ob_bearish": pd.Series([pd.NA, pd.NA], dtype="boolean"),
            "displacement_bullish": pd.Series([pd.NA, pd.NA], dtype="boolean"),
            "displacement_bearish": pd.Series([pd.NA, pd.NA], dtype="boolean"),
            "liquidity_sweep_bullish": pd.Series([pd.NA, pd.NA], dtype="boolean"),
            "liquidity_sweep_bearish": pd.Series([pd.NA, pd.NA], dtype="boolean"),
        }
    )


def test_smc_na_values_do_not_raise_or_create_ambiguous_boolean():
    out = build_smc_setup_events(_frame(), _frame())
    assert not out.empty
    assert set(out["direction"]) == {"bullish"}
