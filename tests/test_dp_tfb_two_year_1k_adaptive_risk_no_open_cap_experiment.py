import pytest

from scripts import combined_pa_no_h1_rejection_dp_tfb_experiment as engine
from scripts.dp_tfb_two_year_1k_adaptive_risk_1_to_5pct_no_open_cap_experiment import (
    AGGREGATE_OPEN_RISK_CAP,
    DEFAULT_END,
    DEFAULT_MID,
    DEFAULT_START,
    BREAKOUT_MAX_POSITIONS,
    INITIAL_CAPITAL,
    RISK_FRACTION,
    RISK_TIERS,
    build_execution_config,
    yearly_windows,
)


def test_config_uses_1000_capital_adaptive_ladder_no_open_risk_cap_and_active_stops():
    config = build_execution_config()

    assert INITIAL_CAPITAL == 1_000.0
    assert config.initial_capital == 1_000.0
    assert RISK_FRACTION == 0.01
    assert config.risk_fraction == 0.01
    assert RISK_TIERS == tuple(value / 200 for value in range(2, 11))
    assert config.risk_tiers == RISK_TIERS
    assert tuple(round(value * 100, 1) for value in config.risk_tiers) == (
        1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0
    )
    assert AGGREGATE_OPEN_RISK_CAP is None
    assert config.max_total_open_risk is None
    assert BREAKOUT_MAX_POSITIONS is None
    assert config.breakout_max_positions is None
    assert config.remove_stops_during_rollover is False


def test_adaptive_sizing_uses_lowest_tier_that_can_execute_minimum_lot():
    sized = engine.size_for_risk_policy(
        equity=1_000.0,
        risk_tiers=RISK_TIERS,
        entry=2_500.0,
        stop=2_490.0,
        contract_size=100.0,
        volume_step=0.01,
        volume_min=0.01,
        commission_rate=engine.MAX_COMMISSION_RATE,
    )

    assert sized["volume_lots"] >= 0.01
    assert sized["selected_risk_fraction"] == 0.015
    assert sized["risk_tier_index"] == 1
    assert sized["risk_tiers_attempted"] == [0.01, 0.015]


def test_adaptive_sizing_exhausts_five_percent_tier_then_leaves_trade_unexecutable():
    sized = engine.size_for_risk_policy(
        equity=500.0,
        risk_tiers=RISK_TIERS,
        entry=2_500.0,
        stop=2_470.0,
        contract_size=100.0,
        volume_step=0.01,
        volume_min=0.01,
        commission_rate=engine.MAX_COMMISSION_RATE,
    )

    assert sized["volume_lots"] == 0.0
    assert sized["selected_risk_fraction"] == 0.05
    assert sized["risk_tier_index"] == len(RISK_TIERS) - 1
    assert sized["risk_tiers_attempted"] == list(RISK_TIERS)
    assert sized["minimum_lot_risk"] > 500.0 * 0.05


def test_shared_execution_config_has_no_aggregate_open_risk_cap():
    config = build_execution_config()
    engine_config = config.engine_config()

    # The nested management helper requires a numeric cap, but the shared
    # replay's entry loop reads config.max_total_open_risk=None and does not
    # enforce an aggregate open-risk cap.
    assert config.max_total_open_risk is None
    assert engine_config.max_total_open_risk == 1.0


def test_last_test_cost_and_news_rules_can_be_applied_to_the_adaptive_1k_config():
    config = build_execution_config(
        news_exit_pre_minutes=7,
        commission_rate_override=0.0,
        swap_long_usd_per_001_lot=-0.525,
        swap_short_usd_per_001_lot=0.36,
        remove_stops_during_rollover=True,
    )

    assert config.commission_rate_override == 0.0
    assert config.news_exit_pre_minutes == 7
    assert config.pre_news_minutes == 15
    assert config.post_news_minutes == 15
    assert config.force_close_on_high_impact_news is True
    assert config.swap_long_points == -52.5
    assert config.swap_short_points == 36.0
    assert config.remove_stops_during_rollover is True
    assert config.max_total_open_risk is None


def test_no_news_or_weekend_force_close_config_preserves_news_entry_lock():
    config = build_execution_config(
        news_exit_pre_minutes=7,
        force_close_on_high_impact_news=False,
        force_close_on_weekend=False,
        commission_rate_override=0.0,
        swap_long_usd_per_001_lot=-0.525,
        swap_short_usd_per_001_lot=0.36,
        remove_stops_during_rollover=True,
    )

    assert config.force_close_on_high_impact_news is False
    assert config.force_close_on_weekend is False
    assert config.pre_news_minutes == 15
    assert config.post_news_minutes == 15
    assert config.max_total_open_risk is None


def test_yearly_windows_support_separate_independent_period_replays():
    first_year = yearly_windows(DEFAULT_START, DEFAULT_MID)
    second_year = yearly_windows(DEFAULT_MID, DEFAULT_END)

    assert first_year == [
        ("period_2024-09-10_to_2025-09-10", DEFAULT_START, DEFAULT_MID)
    ]
    assert second_year == [
        ("period_2025-09-10_to_2026-09-10", DEFAULT_MID, DEFAULT_END)
    ]
