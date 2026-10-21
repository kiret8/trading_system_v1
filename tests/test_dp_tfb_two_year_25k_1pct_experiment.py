import pandas as pd
import pytest

from scripts.dp_tfb_two_year_25k_1pct_experiment import (
    AGGREGATE_OPEN_RISK_CAP,
    DP_STRATEGY,
    END,
    INITIAL_CAPITAL,
    MID,
    RISK_FRACTION,
    START,
    TFB_STRATEGY,
    build_execution_config,
    select_david_paul_plans,
    summarize_closed_trades,
    yearly_windows,
)


def test_execution_config_is_fixed_one_percent_with_four_percent_portfolio_cap():
    config = build_execution_config()

    assert config.initial_capital == 25_000.0
    assert config.risk_fraction == 0.01
    assert config.risk_tiers == (0.01,)
    assert config.max_total_open_risk == 0.04


def test_two_year_period_is_continuous_and_split_into_two_annual_slices():
    windows = yearly_windows()

    assert START == pd.Timestamp("2024-09-10T00:00:00Z")
    assert MID == pd.Timestamp("2025-09-10T00:00:00Z")
    assert END == pd.Timestamp("2026-09-10T00:00:00Z")
    assert windows == [
        ("year_1_2024-09-10_to_2025-09-10", START, MID),
        ("year_2_2025-09-10_to_2026-09-10", MID, END),
    ]


def test_select_david_paul_plans_excludes_pa_tfb_and_end_boundary():
    plans = pd.DataFrame(
        [
            {
                "setup_id": "dp-in-range",
                "strategy": DP_STRATEGY,
                "direction": "bullish",
                "entry_time": START,
                "entry_price": 2500.0,
                "stop_price": 2490.0,
                "target_price": 2520.0,
            },
            {
                "setup_id": "pa-in-range",
                "strategy": "price_action",
                "direction": "bullish",
                "entry_time": START,
                "entry_price": 2500.0,
                "stop_price": 2490.0,
                "target_price": 2520.0,
            },
            {
                "setup_id": "tfb-in-range",
                "strategy": TFB_STRATEGY,
                "direction": "long",
                "entry_time": START,
                "entry_price": 2500.0,
                "stop_price": 2490.0,
                "target_price": 2520.0,
            },
            {
                "setup_id": "dp-at-end",
                "strategy": DP_STRATEGY,
                "direction": "bearish",
                "entry_time": END,
                "entry_price": 2500.0,
                "stop_price": 2510.0,
                "target_price": 2480.0,
            },
        ]
    )

    selected = select_david_paul_plans(plans)

    assert selected["setup_id"].tolist() == ["dp-in-range"]
    assert set(selected["strategy"]) == {DP_STRATEGY}


def test_select_david_paul_plans_rejects_duplicate_setup_ids():
    row = {
        "setup_id": "duplicate",
        "strategy": DP_STRATEGY,
        "direction": "bullish",
        "entry_time": START,
        "entry_price": 2500.0,
        "stop_price": 2490.0,
        "target_price": 2520.0,
    }
    with pytest.raises(ValueError, match="Duplicate DP setup_id"):
        select_david_paul_plans(pd.DataFrame([row, row]))


def test_select_david_paul_plans_requires_execution_fields():
    with pytest.raises(ValueError, match="missing required columns"):
        select_david_paul_plans(pd.DataFrame([{"setup_id": "x", "strategy": DP_STRATEGY}]))


def test_closed_trade_summary_computes_pnl_win_rate_profit_factor_and_r():
    trades = pd.DataFrame(
        [
            {"status": "closed", "pnl": 200.0, "actual_risk": 100.0},
            {"status": "closed", "pnl": -100.0, "actual_risk": 100.0},
            {"status": "open_at_end", "pnl": 0.0, "actual_risk": 100.0},
        ]
    )

    result = summarize_closed_trades(trades)

    assert result["closed_trades"] == 2
    assert result["wins"] == 1
    assert result["losses"] == 1
    assert result["net_pnl"] == 100.0
    assert result["win_rate"] == 0.5
    assert result["profit_factor"] == 2.0
    assert result["expectancy_r"] == 0.5
