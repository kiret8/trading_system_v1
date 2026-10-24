import pandas as pd
import pytest

from scripts import combined_pa_no_h1_rejection_dp_tfb_experiment as engine
from scripts.dp_tfb_two_year_25k_adaptive_risk_1_to_5pct_no_open_cap_swap_commission4_spread4_7_experiment import (
    FIXED_COMMISSION_PER_LOT_ROUND_TRIP,
    INITIAL_CAPITAL,
    RISK_TIERS,
    SPREAD_MAX_POINTS,
    SPREAD_MIN_POINTS,
    SPREAD_RANDOM_SEED,
    build_execution_config,
    deterministic_spread_points,
)


def test_25k_execution_config_enables_swap_and_fixed_round_trip_commission():
    config = build_execution_config()

    assert config.initial_capital == 25_000.0
    assert INITIAL_CAPITAL == 25_000.0
    assert config.risk_tiers == RISK_TIERS
    assert config.max_total_open_risk is None
    assert config.remove_stops_during_rollover is False
    assert config.swap_enabled is True
    assert config.swap_long_points == -53.312
    assert config.swap_short_points == 36.608
    assert config.commission_per_lot_round_trip == 4.0
    assert FIXED_COMMISSION_PER_LOT_ROUND_TRIP == 4.0


def test_seeded_spread_is_reproducible_and_inclusive_4_to_7_points():
    timestamps = pd.Series(pd.date_range("2026-01-01", periods=10_000, freq="min", tz="UTC"))

    first = deterministic_spread_points(timestamps)
    second = deterministic_spread_points(timestamps.copy())

    assert first.equals(second)
    assert SPREAD_MIN_POINTS == 4
    assert SPREAD_MAX_POINTS == 7
    assert SPREAD_RANDOM_SEED == 20261024
    assert first.min() == 4
    assert first.max() == 7
    assert set(first.unique()) == {4.0, 5.0, 6.0, 7.0}


def test_fixed_fee_is_included_in_cost_aware_lot_sizing():
    sized = engine.fixed_risk_volume(
        equity=25_000.0,
        risk_fraction=0.01,
        entry=2500.0,
        stop=2490.0,
        contract_size=100.0,
        volume_step=0.01,
        volume_min=0.01,
        commission_per_lot_round_trip=4.0,
    )

    assert sized["intended_risk"] == pytest.approx(250.0)
    assert sized["volume_lots"] == pytest.approx(0.24)
    assert sized["actual_risk"] == pytest.approx(0.24 * 1004.0)
    assert sized["actual_risk"] <= sized["intended_risk"]


def test_fixed_fee_round_trip_is_charged_once_across_entry_and_exit(monkeypatch):
    monkeypatch.setattr(engine, "START", pd.Timestamp("2025-10-22T20:44:00Z"))
    monkeypatch.setattr(engine, "END", pd.Timestamp("2025-10-22T21:04:00Z"))

    timestamps = pd.date_range(engine.START, periods=20, freq="min")
    bars = []
    for ts in timestamps:
        if ts == timestamps[4]:
            open_price, high, low, close = 2500.0, 2501.0, 2494.0, 2496.0
        else:
            open_price, high, low, close = 2500.0, 2501.0, 2499.0, 2500.0
        bars.append(
            {
                "timestamp": ts,
                "open": open_price,
                "high": high,
                "low": low,
                "close": close,
                "spread": 4.0,
            }
        )
    m1 = pd.DataFrame(bars)
    plans = pd.DataFrame(
        [
            {
                "setup_id": "flat-commission-round-trip",
                "strategy": "david_paul_reverse_divergence",
                "direction": "bullish",
                "entry_time": engine.START,
                "entry_price": 2500.0,
                "stop_price": 2495.0,
                "target_price": 2600.0,
                "reward_r": 20.0,
            }
        ]
    )
    config = engine.SharedExecutionConfig(
        initial_capital=25_000.0,
        risk_fraction=0.01,
        risk_tiers=(0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05),
        max_total_open_risk=None,
        breakout_max_positions=None,
        remove_stops_during_rollover=False,
        commission_per_lot_round_trip=4.0,
    )
    equity, trades, result = engine.run_shared_replay(
        plans,
        pd.DataFrame(),
        m1=m1,
        h4_atr=pd.DataFrame(columns=["close_time", "atr"]),
        news_events=None,
        config=config,
        strategies={"david_paul_reverse_divergence"},
    )

    assert set(trades["status"]) == {"closed"}
    trade = trades.iloc[0]
    lots = float(trade["volume_lots"])
    assert lots > 0
    assert trade["commission_entry_usd"] == pytest.approx(2.0 * lots)
    assert trade["commission_exit_usd"] == pytest.approx(2.0 * lots)
    assert trade["commission_total_usd"] == pytest.approx(4.0 * lots)
    assert trade["costs"] == pytest.approx(4.0 * lots)
    assert trade["pnl"] == pytest.approx(trade["gross_pnl"] - 4.0 * lots)
    assert result["commission_total_entry_usd"] == pytest.approx(2.0 * lots)
    assert result["commission_total_exit_usd"] == pytest.approx(2.0 * lots)
    assert result["commission_total_paid_usd"] == pytest.approx(4.0 * lots)
    assert equity.iloc[-1]["balance"] == pytest.approx(25_000.0 + trade["pnl"])


def test_fixed_fee_is_pro_rated_across_partial_exits(monkeypatch):
    monkeypatch.setattr(engine, "START", pd.Timestamp("2025-10-22T20:44:00Z"))
    monkeypatch.setattr(engine, "END", pd.Timestamp("2025-10-22T21:04:00Z"))

    timestamps = pd.date_range(engine.START, periods=20, freq="min")
    bars = []
    for ts in timestamps:
        if ts == timestamps[4]:
            open_price, high, low, close = 2502.0, 2506.0, 2501.0, 2504.0
        elif ts == timestamps[8]:
            open_price, high, low, close = 2505.0, 2511.0, 2503.0, 2510.0
        elif ts > timestamps[4]:
            # After TP1 moves the stop to entry, keep subsequent lows above breakeven.
            open_price, high, low, close = 2504.0, 2504.5, 2503.0, 2504.0
        else:
            open_price, high, low, close = 2502.0, 2504.0, 2501.0, 2503.0
        bars.append(
            {
                "timestamp": ts,
                "open": open_price,
                "high": high,
                "low": low,
                "close": close,
                "spread": 4.0,
            }
        )
    plans = pd.DataFrame(
        [
            {
                "setup_id": "flat-commission-partial-exits",
                "strategy": "david_paul_reverse_divergence",
                "direction": "bullish",
                "entry_time": engine.START,
                "entry_price": 2500.0,
                "stop_price": 2495.0,
                "target_price": 2600.0,
                "reward_r": 20.0,
                "target1_price": 2505.0,
                "target1_fraction": 0.5,
                "target1_r": 1.0,
                "target2_price": 2510.0,
                "target2_fraction": 0.5,
                "target2_r": 2.0,
            }
        ]
    )
    config = engine.SharedExecutionConfig(
        initial_capital=25_000.0,
        risk_fraction=0.01,
        risk_tiers=(0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05),
        max_total_open_risk=None,
        breakout_max_positions=None,
        remove_stops_during_rollover=False,
        commission_per_lot_round_trip=4.0,
    )
    equity, trades, result = engine.run_shared_replay(
        plans,
        pd.DataFrame(),
        m1=pd.DataFrame(bars),
        h4_atr=pd.DataFrame(columns=["close_time", "atr"]),
        news_events=None,
        config=config,
        strategies={"david_paul_reverse_divergence"},
    )

    assert set(trades["status"]) == {"closed"}
    trade = trades.iloc[0]
    lots = float(trade["volume_lots"])
    assert trade["resolution"] == "targets"
    assert bool(trade["tp1_hit"]) is True
    assert bool(trade["tp2_hit"]) is True
    assert trade["commission_entry_usd"] == pytest.approx(2.0 * lots)
    assert trade["commission_exit_usd"] == pytest.approx(2.0 * lots)
    assert trade["commission_total_usd"] == pytest.approx(4.0 * lots)
    assert trade["costs"] == pytest.approx(4.0 * lots)
    assert result["commission_total_paid_usd"] == pytest.approx(4.0 * lots)
    assert equity.iloc[-1]["balance"] == pytest.approx(25_000.0 + trade["pnl"])
