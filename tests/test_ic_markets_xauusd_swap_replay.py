import pandas as pd
import pytest

from scripts import combined_pa_no_h1_rejection_dp_tfb_experiment as engine
from scripts.dp_tfb_two_year_1k_adaptive_risk_1_to_5pct_no_open_cap_experiment import (
    IC_MARKETS_SWAP_LONG_POINTS,
    IC_MARKETS_SWAP_POINT_VALUE_USD_PER_LOT,
    IC_MARKETS_SWAP_SHORT_POINTS,
    build_execution_config,
)


def _config(*, swap_enabled: bool) -> engine.SharedExecutionConfig:
    return engine.SharedExecutionConfig(
        initial_capital=1_000.0,
        risk_fraction=0.01,
        risk_tiers=(0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05),
        max_total_open_risk=None,
        breakout_max_positions=None,
        remove_stops_during_rollover=False,
        swap_enabled=swap_enabled,
        swap_long_points=-53.312,
        swap_short_points=36.608,
        swap_rollover_timezone="America/New_York",
        swap_rollover_hour=17,
        swap_rollover_minute=0,
        swap_triple_weekday=2,
    )


def test_adaptive_replay_uses_captured_ic_swap_rates_without_open_risk_cap():
    config = build_execution_config()

    assert config.initial_capital == 1_000.0
    assert config.risk_tiers == (0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05)
    assert config.max_total_open_risk is None
    assert config.remove_stops_during_rollover is False
    assert config.swap_enabled is True
    assert config.swap_long_points == IC_MARKETS_SWAP_LONG_POINTS == -53.312
    assert config.swap_short_points == IC_MARKETS_SWAP_SHORT_POINTS == 36.608
    assert config.contract_size * config.point == IC_MARKETS_SWAP_POINT_VALUE_USD_PER_LOT == 1.0
    assert config.swap_rollover_timezone == "America/New_York"
    assert config.swap_rollover_hour == 17
    assert config.swap_triple_weekday == 2


def test_ic_swap_rollovers_are_dst_aware_and_triple_on_wednesday():
    events = engine._build_swap_rollover_schedule(
        pd.Timestamp("2025-10-21T20:59:00Z"),
        pd.Timestamp("2025-10-22T21:01:00Z"),
        timezone_name="America/New_York",
        rollover_hour=17,
        rollover_minute=0,
        triple_weekday=2,
    )

    assert [(stamp.isoformat(), multiplier) for stamp, multiplier in events] == [
        ("2025-10-21T21:00:00+00:00", 1),
        ("2025-10-22T21:00:00+00:00", 3),
    ]


def test_ic_swap_is_booked_to_balance_trade_pnl_and_equity_before_close(monkeypatch):
    monkeypatch.setattr(engine, "START", pd.Timestamp("2025-10-22T20:44:00Z"))
    monkeypatch.setattr(engine, "END", pd.Timestamp("2025-10-22T21:04:00Z"))

    timestamps = pd.date_range(engine.START, periods=20, freq="min")
    bars = []
    for ts in timestamps:
        if ts == pd.Timestamp("2025-10-22T21:01:00Z"):
            open_price, high, low, close = 2500.0, 2506.0, 2494.0, 2500.0
        else:
            open_price, high, low, close = 2500.0, 2501.0, 2499.0, 2500.0
        bars.append(
            {
                "timestamp": ts,
                "open": open_price,
                "high": high,
                "low": low,
                "close": close,
            }
        )
    m1 = pd.DataFrame(bars)
    plans = pd.DataFrame(
        [
            {
                "setup_id": "swap-long-1",
                "strategy": "david_paul_reverse_divergence",
                "direction": "bullish",
                "entry_time": engine.START,
                "entry_price": 2500.0,
                "stop_price": 2495.0,
                "target_price": 2600.0,
                "reward_r": 20.0,
            },
            {
                "setup_id": "swap-short-1",
                "strategy": "david_paul_reverse_divergence",
                "direction": "bearish",
                "entry_time": engine.START,
                "entry_price": 2500.0,
                "stop_price": 2505.0,
                "target_price": 2400.0,
                "reward_r": 20.0,
            },
        ]
    )
    no_swap_equity, no_swap_trades, no_swap_result = engine.run_shared_replay(
        plans,
        pd.DataFrame(),
        m1=m1,
        h4_atr=pd.DataFrame(columns=["close_time", "atr"]),
        news_events=None,
        config=_config(swap_enabled=False),
        strategies={"david_paul_reverse_divergence"},
    )
    swap_equity, swap_trades, swap_result = engine.run_shared_replay(
        plans,
        pd.DataFrame(),
        m1=m1,
        h4_atr=pd.DataFrame(columns=["close_time", "atr"]),
        news_events=None,
        config=_config(swap_enabled=True),
        strategies={"david_paul_reverse_divergence"},
    )

    assert set(no_swap_trades["status"]) == {"closed"}
    assert set(swap_trades["status"]) == {"closed"}
    assert swap_result["swap_enabled"] is True
    assert swap_result["swap_rollover_events_in_schedule"] == 1
    assert swap_result["swap_position_charge_count"] == 2

    expected_long_swap = -53.312 * 0.01 * 3
    expected_short_swap = 36.608 * 0.01 * 3
    expected_net_swap = expected_long_swap + expected_short_swap
    assert swap_result["swap_total_pnl_usd"] == pytest.approx(expected_net_swap)
    assert swap_result["swap_total_charged_usd"] == pytest.approx(abs(expected_long_swap))
    assert swap_result["swap_total_credited_usd"] == pytest.approx(expected_short_swap)

    no_swap_by_id = no_swap_trades.set_index("setup_id")["pnl"]
    swap_by_id = swap_trades.set_index("setup_id")["pnl"]
    assert swap_by_id["swap-long-1"] - no_swap_by_id["swap-long-1"] == pytest.approx(expected_long_swap)
    assert swap_by_id["swap-short-1"] - no_swap_by_id["swap-short-1"] == pytest.approx(expected_short_swap)

    assert (
        swap_equity.iloc[-1]["balance"] - no_swap_equity.iloc[-1]["balance"]
        == pytest.approx(expected_net_swap)
    )
    assert "_swap_audit" in swap_result
    assert len(swap_result["_swap_audit"]) == 2
    audit = {row["setup_id"]: row for row in swap_result["_swap_audit"]}
    assert audit["swap-long-1"]["rollover_multiplier"] == 3
    assert audit["swap-long-1"]["swap_points_per_lot"] == -53.312
    assert audit["swap-short-1"]["swap_points_per_lot"] == 36.608
