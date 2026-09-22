import pytest
import pandas as pd
from trading_system.trade.construction import build_trade_plan, size_position, build_trade_frame


def test_long_geometry_and_two_r_target():
    p = build_trade_plan(strategy_id="price_action", direction="long", entry_price=3000, signal_low=2990, signal_high=3005, target_r=2.0)
    assert p.stop_price == 2990
    assert p.target_price == 3020
    assert p.risk_fraction == 0.01


def test_short_geometry():
    p = build_trade_plan(strategy_id="trendline_break", direction="short", entry_price=3000, signal_low=2995, signal_high=3010, target_r=1.5)
    assert p.stop_price == 3010
    assert p.target_price == 2985


def test_supply_demand_zone_distal_overrides_signal_bar():
    p = build_trade_plan(strategy_id="supply_demand_retest", direction="long", entry_price=3000, signal_low=2994, signal_high=3004, zone_distal=2988, atr=10)
    assert p.stop_basis == "zone_distal"
    assert p.stop_price == 2987.0


def test_risk_cap_and_sizing_round_down():
    assert size_position(equity=10_000, risk_fraction=0.01, entry_price=3000, stop_price=2990, tick_size=0.01, tick_value_per_lot=1.0, volume_step=0.01, volume_min=0.01) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        size_position(equity=10_000, risk_fraction=0.0101, entry_price=3000, stop_price=2990, tick_size=0.01, tick_value_per_lot=1.0, volume_step=0.01, volume_min=0.01)


def test_trade_frame_joins_event_to_bar():
    bars = pd.DataFrame({
        "timestamp": pd.to_datetime(["2025-01-01T00:00:00Z", "2025-01-01T00:05:00Z"]),
        "open": [100., 101.], "high": [102., 103.], "low": [99., 100.], "close": [101., 102.]
    })
    events = pd.DataFrame({
        "trade_event_id": ["e1"], "setup_instance_id": ["s1"], "strategy_id": ["price_action"],
        "direction": ["long"], "timeframe": ["M5"], "event_timestamp": pd.to_datetime(["2025-01-01T00:05:00Z"])
    })
    out = build_trade_frame(bars, events)
    assert len(out) == 1
    assert out.iloc[0]["entry_price"] == 102.0
