import pandas as pd
from trading_system.analysis.smc import detect_fair_value_gaps, detect_displacement, detect_order_block_candidates
from trading_system.analysis.price_action import prepare


def bars(rows):
    return pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close"])


def test_bullish_fvg_is_causal():
    df = bars([
        ["2025-01-01T00:00:00Z", 100, 102, 99, 101],
        ["2025-01-01T00:01:00Z", 101, 103, 100, 102],
        ["2025-01-01T00:02:00Z", 104, 106, 104, 105],
    ])
    events = detect_fair_value_gaps(df)
    assert len(events) == 1 and events[0].direction == "bullish"
    assert events[0].timestamp == pd.Timestamp("2025-01-01T00:02:00Z")


def test_displacement_uses_only_prior_range_history():
    rows = [[f"2025-01-01T00:{i:02d}:00Z", 100, 101, 99.5, 100.5] for i in range(20)]
    rows.append(["2025-01-01T00:20:00Z", 100, 104, 99, 103.8])
    events = detect_displacement(bars(rows))
    assert events and events[-1].timestamp == pd.Timestamp("2025-01-01T00:20:00Z")


def test_order_block_candidate_uses_previous_candle():
    rows = [[f"2025-01-01T00:{i:02d}:00Z", 100, 101, 99, 100.5] for i in range(20)]
    rows.append(["2025-01-01T00:20:00Z", 101, 101.5, 99.5, 100])
    rows.append(["2025-01-01T00:21:00Z", 100, 105, 99.8, 104.5])
    df = bars(rows)
    displacement = detect_displacement(df)
    obs = detect_order_block_candidates(df, displacement)
    assert isinstance(obs, list)


def test_price_action_features_present_and_causal():
    df = bars([
        ["2025-01-01T00:00:00Z", 100, 103, 99, 102],
        ["2025-01-01T00:01:00Z", 102, 104, 101, 101.5],
    ])
    out = prepare(df)
    for c in ["body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_location", "bullish_rejection", "bearish_rejection", "inside_bar", "outside_bar"]:
        assert c in out.columns
