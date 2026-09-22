import pandas as pd
from trading_system.analysis.mtf_context import build_mtf_context_frame


def _df(ts, dirs):
    return pd.DataFrame({
        "timestamp": pd.to_datetime(ts, utc=True),
        "is_complete": [True] * len(ts),
        "direction_bias": dirs,
        "confluence_score": [80.0] * len(ts),
    })


def test_higher_timeframe_context_is_carried_asof():
    frames = {
        "H4": _df(["2026-01-01T00:00:00Z", "2026-01-01T04:00:00Z"], ["bullish", "bullish"]),
        "H1": _df(["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z"], ["bullish", "bullish"]),
        "M5": _df(["2026-01-01T00:30:00Z", "2026-01-01T00:35:00Z"], ["bullish", "bearish"]),
    }
    got = build_mtf_context_frame(frames, "M5")
    assert got.loc[0, "H4_direction_bias"] == "bullish"
    assert got.loc[1, "H1_direction_bias"] == "bullish"


def test_alignment_and_pullback_label():
    frames = {
        "D1": _df(["2026-01-01T00:00:00Z"], ["bullish"]),
        "H4": _df(["2026-01-01T00:00:00Z"], ["bullish"]),
        "H1": _df(["2026-01-01T00:00:00Z"], ["bullish"]),
        "M15": _df(["2026-01-01T00:00:00Z"], ["bearish"]),
        "M5": _df(["2026-01-01T00:00:00Z"], ["bullish"]),
    }
    got = build_mtf_context_frame(frames, "M5")
    assert got.loc[0, "htf_alignment"] == "bullish"
    assert got.loc[0, "lower_tf_counter_move"] == "bearish_pullback"
    assert got.loc[0, "mtf_context_state"] == "bullish"
