import pandas as pd

from trading_system.analysis.confluence_score import score_frame


def test_score_is_between_zero_and_hundred_and_uses_family_weights():
    ts = pd.date_range("2026-01-01", periods=3, freq="5min", tz="UTC")
    df = pd.DataFrame({
        "timestamp": ts,
        "is_complete": [True, True, True],
        "structure_bullish": [True, False, False],
        "structure_bearish": [False, True, False],
        "structure_direction": ["bullish", "bearish", None],
        "structure_strength": ["strong", "normal", None],
        "smc_bullish_activity": [True, False, False],
        "smc_bearish_activity": [False, True, False],
        "price_action_bullish": [True, False, False],
        "price_action_bearish": [False, True, False],
        "relative_volume_20": [2.0, 0.5, 1.0],
        "volume_zscore_50": [2.0, -2.0, 0.0],
        "location_near_zone": [True, True, False],
        "nearest_zone_type": ["demand", "supply", None],
    })
    out = score_frame(df)
    assert out["confluence_score"].between(0, 100).all()
    assert out.loc[0, "confluence_score"] > out.loc[1, "confluence_score"]


def test_incomplete_bar_is_hard_blocked():
    ts = pd.date_range("2026-01-01", periods=2, freq="5min", tz="UTC")
    df = pd.DataFrame({"timestamp": ts, "is_complete": [False, True]})
    out = score_frame(df)
    assert out.loc[0, "hard_block"]
    assert out.loc[0, "qualification"] == "BLOCKED"
    assert out.loc[0, "hard_block_reason"] == "incomplete_bar"


def test_macro_conflict_is_hard_block():
    ts = pd.date_range("2026-01-01", periods=1, freq="5min", tz="UTC")
    df = pd.DataFrame({"timestamp": ts, "is_complete": [True], "macro_conflict": [True]})
    out = score_frame(df)
    assert out.loc[0, "hard_block"]
    assert out.loc[0, "hard_block_reason"] == "macro_conflict"
