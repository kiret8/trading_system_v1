import pandas as pd
from trading_system.strategy_v33.price_action_strategy import build_pa_origins
from trading_system.strategy_v33.trendline_strategy import build_trendline_origins


def _ohlc(ts, price=100.0):
    return pd.DataFrame({
        "timestamp": ts,
        "open": [price, price + 1.0, price + 0.5, price + 0.8, price + 1.2, price + 1.0],
        "high": [price + 1.0, price + 2.0, price + 1.0, price + 1.2, price + 2.0, price + 1.5],
        "low": [price - 1.0, price, price - 0.5, price + 0.6, price + 0.8, price + 0.5],
        "close": [price + 0.5, price + 1.5, price + 0.8, price + 1.0, price + 1.8, price + 1.2],
        "is_complete": True,
    })


def test_trendline_geometry_reconstructs_break_without_event_column():
    ts = pd.date_range("2024-01-01", periods=4, freq="1h", tz="UTC")
    base = pd.DataFrame({
        "timestamp": ts,
        "open": [100, 99.5, 99.7, 99.8],
        "high": [100.5, 100.2, 100.3, 101.5],
        "low": [99.5, 99.0, 99.3, 99.6],
        "close": [100.0, 99.8, 100.0, 101.2],
        "is_complete": True,
    })
    trend = pd.DataFrame({
        "timestamp": ts,
        "trendline_kind": ["resistance"] * 4,
        "line_start": [str(ts[0])] * 4,
        "line_end": [str(ts[1])] * 4,
        "slope_per_bar": [0.0] * 4,
        "touches": [3] * 4,
        "strength": [80.0] * 4,
        "distance_to_line": [1.0, 0.2, 0.2, 0.0],
        "line_value": [100.8, 100.8, 100.8, 100.8],
    })
    out = build_trendline_origins(trend_h1=trend, base_h1=base)
    assert len(out) == 1
    assert out.iloc[0].direction == "bullish"
    assert out.iloc[0].break_source == "geometric_close_cross"
    assert int(out.iloc[0].touches) == 3


def test_price_action_rejects_feature_without_key_level_in_mature_pipeline():
    ts = pd.date_range("2024-01-01", periods=60, freq="1h", tz="UTC")
    base = pd.DataFrame({
        "timestamp": ts,
        "open": 100.0,
        "high": 101.0,
        "low": 99.0,
        "close": 100.2,
        "is_complete": True,
    })
    # Add one H1 bullish engulfing that is far from the prior range extremes.
    base.loc[50, ["open", "close", "high", "low"]] = [110.0, 112.0, 112.5, 109.5]
    pa = pd.DataFrame([{
        "timestamp": ts[50],
        "event": "bullish_engulfing",
        "direction": "bullish",
    }])
    out = build_pa_origins(pa_h1=pa, pa_m15=None, d1=base.iloc[:55], h4=base.iloc[:55], h1=base)
    assert out.empty


def test_price_action_accepts_named_pattern_at_key_level():
    ts = pd.date_range("2024-01-01", periods=60, freq="1h", tz="UTC")
    base = pd.DataFrame({
        "timestamp": ts,
        "open": 105.0,
        "high": 106.0,
        "low": 104.0,
        "close": 105.2,
        "is_complete": True,
    })
    # Establish a support level around 100 before the pattern.
    base.loc[:45, ["open", "high", "low", "close"]] = [101.0, 101.5, 100.0, 101.2]
    # H1 bullish pin bar touching the support.
    base.loc[50, ["open", "high", "low", "close"]] = [101.0, 101.4, 99.8, 101.35]
    pa = pd.DataFrame([{
        "timestamp": ts[50],
        "event": "bullish_pinbar",
        "direction": "bullish",
    }])
    out = build_pa_origins(pa_h1=pa, d1=base.iloc[:55], h4=base.iloc[:55], h1=base)
    assert len(out) >= 1
    assert out.iloc[0].pattern in {"PINBAR"}
    assert any(tok in str(out.iloc[0].level_type) for tok in ("swing_low", "support", "demand"))


def test_price_action_active_window_preserves_recent_origin():
    ts = pd.date_range("2024-01-01", periods=80, freq="1h", tz="UTC")
    base = pd.DataFrame({
        "timestamp": ts,
        "open": 101.0,
        "high": 101.5,
        "low": 100.0,
        "close": 101.2,
        "is_complete": True,
    })
    base.loc[:60, ["open", "high", "low", "close"]] = [101.0, 101.5, 100.0, 101.2]
    base.loc[70, ["open", "high", "low", "close"]] = [101.0, 101.4, 99.8, 101.35]
    pa = pd.DataFrame([{
        "timestamp": ts[70],
        "event": "bullish_pinbar",
        "direction": "bullish",
    }])
    full = build_pa_origins(
        pa_h1=pa, d1=base.iloc[:75], h4=base.iloc[:75], h1=base
    )
    truncated = build_pa_origins(
        pa_h1=pa,
        d1=base.iloc[:75],
        h4=base.iloc[:75],
        h1=base,
        min_timestamp=ts[65],
    )
    recent_full = full.loc[full["timestamp"] >= ts[65]].reset_index(drop=True)
    assert recent_full[["timestamp", "direction", "pattern", "level_type"]].to_dict("records") == \
        truncated[["timestamp", "direction", "pattern", "level_type"]].to_dict("records")
