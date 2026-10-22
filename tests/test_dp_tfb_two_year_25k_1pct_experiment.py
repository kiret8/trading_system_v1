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
    combine_news_frames,
    partition_david_paul_plans_by_stop_validity,
    reanchor_invalid_dp_stops_to_m5_structure,
    select_breakout_signals,
    select_david_paul_plans,
    summarize_closed_trades,
    yearly_windows,
)


def test_execution_config_is_fixed_one_percent_and_matches_uncapped_prior_replay():
    config = build_execution_config()

    assert config.initial_capital == 25_000.0
    assert config.risk_fraction == 0.01
    assert config.risk_tiers == (0.01,)
    assert config.max_total_open_risk is None
    assert config.breakout_max_positions is None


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


def test_select_breakout_signals_only_keeps_unique_signals_inside_period():
    signals = pd.DataFrame(
        [
            {
                "signal_id": "tfb-in-range",
                "direction": "long",
                "signal_time": START,
                "signal_close": 2500.0,
                "atr": 10.0,
            },
            {
                "signal_id": "tfb-at-end",
                "direction": "short",
                "signal_time": END,
                "signal_close": 2500.0,
                "atr": 10.0,
            },
        ]
    )

    selected = select_breakout_signals(signals)

    assert selected["signal_id"].tolist() == ["tfb-in-range"]


def test_select_breakout_signals_rejects_invalid_atr_and_duplicate_ids():
    base = {
        "signal_id": "tfb-1",
        "direction": "long",
        "signal_time": START,
        "signal_close": 2500.0,
        "atr": 10.0,
    }
    with pytest.raises(ValueError, match="Duplicate saved TFB signal_id"):
        select_breakout_signals(pd.DataFrame([base, base]))

    bad_atr = {**base, "signal_id": "tfb-2", "atr": 0.0}
    with pytest.raises(ValueError, match="non-positive ATR"):
        select_breakout_signals(pd.DataFrame([bad_atr]))


def test_combine_news_frames_removes_overlapping_source_rows():
    early = pd.DataFrame(
        [
            {"published_at": "2025-01-01T00:00:00Z", "event_at": None, "currency": "USD", "impact": "high", "title": "Fed"},
            {"published_at": "2025-02-01T00:00:00Z", "event_at": None, "currency": "USD", "impact": "high", "title": "CPI"},
        ]
    )
    recent = pd.DataFrame(
        [
            {"published_at": "2025-02-01T00:00:00Z", "event_at": None, "currency": "USD", "impact": "high", "title": "CPI"},
            {"published_at": "2026-02-01T00:00:00Z", "event_at": None, "currency": "USD", "impact": "high", "title": "FOMC"},
        ]
    )

    combined = combine_news_frames(early, recent)

    assert len(combined) == 3
    assert combined["title"].tolist() == ["Fed", "CPI", "FOMC"]


def test_partition_dp_plans_rejects_wrong_side_pivot_stops_without_moving_prices():
    plans = pd.DataFrame(
        [
            {
                "setup_id": "valid-long",
                "direction": "bullish",
                "entry_price": 100.0,
                "stop_price": 95.0,
                "target_price": 110.0,
            },
            {
                "setup_id": "valid-short",
                "direction": "bearish",
                "entry_price": 100.0,
                "stop_price": 105.0,
                "target_price": 90.0,
            },
            {
                "setup_id": "invalid-long",
                "direction": "bullish",
                "entry_price": 100.0,
                "stop_price": 101.0,
                "target_price": 102.0,
            },
            {
                "setup_id": "invalid-short",
                "direction": "bearish",
                "entry_price": 100.0,
                "stop_price": 99.0,
                "target_price": 98.0,
            },
        ]
    )

    executable, rejected = partition_david_paul_plans_by_stop_validity(plans)

    assert executable["setup_id"].tolist() == ["valid-long", "valid-short"]
    assert rejected["setup_id"].tolist() == ["invalid-long", "invalid-short"]
    assert rejected["stop_validation_reason"].tolist() == [
        "divergence_pivot_stop_on_wrong_side_of_entry",
        "divergence_pivot_stop_on_wrong_side_of_entry",
    ]
    # Diagnostic must never "repair" or mutate the source stop by moving it.
    assert rejected["stop_price"].tolist() == [101.0, 99.0]
    assert plans["setup_id"].tolist() == [
        "valid-long", "valid-short", "invalid-long", "invalid-short"
    ]


def test_partition_dp_plans_rejects_missing_prices_and_unsupported_direction():
    plans = pd.DataFrame(
        [
            {
                "setup_id": "missing-price",
                "direction": "bullish",
                "entry_price": float("nan"),
                "stop_price": 95.0,
                "target_price": 110.0,
            },
            {
                "setup_id": "unknown-direction",
                "direction": "sideways",
                "entry_price": 100.0,
                "stop_price": 95.0,
                "target_price": 110.0,
            },
        ]
    )

    executable, rejected = partition_david_paul_plans_by_stop_validity(plans)

    assert executable.empty
    assert rejected["setup_id"].tolist() == ["missing-price", "unknown-direction"]
    assert rejected["stop_validation_reason"].tolist() == [
        "missing_or_non_finite_entry_or_stop",
        "unsupported_direction",
    ]




def test_reanchor_invalid_dp_stops_to_prior_m5_structure_and_preserve_r_multiple():
    timestamps = pd.date_range("2026-01-01T00:00:00Z", periods=4, freq="5min")
    bars = pd.DataFrame(
        [
            {"timestamp": timestamps[0], "high": 102.0, "low": 98.0},
            {"timestamp": timestamps[1], "high": 103.0, "low": 97.0},
            {"timestamp": timestamps[2], "high": 104.0, "low": 96.0},
            # This entry-time bar is deliberately extreme. It must not be used
            # for stop calculation because its timestamp may be the bar-open time.
            {"timestamp": timestamps[3], "high": 150.0, "low": 50.0},
        ]
    )
    invalid_plans = pd.DataFrame(
        [
            {
                "setup_id": "invalid-long",
                "direction": "bullish",
                "entry_time": timestamps[3],
                "entry_price": 100.0,
                "stop_price": 105.0,
                "target_price": 110.0,  # 2R from the original (wrong-side) stop distance
                "stop_basis": "divergence_pivot_extreme",
            },
            {
                "setup_id": "invalid-short",
                "direction": "bearish",
                "entry_time": timestamps[3],
                "entry_price": 100.0,
                "stop_price": 95.0,
                "target_price": 90.0,  # 2R from the original (wrong-side) stop distance
                "stop_basis": "divergence_pivot_extreme",
            },
        ]
    )

    repaired, audit = reanchor_invalid_dp_stops_to_m5_structure(
        invalid_plans,
        bars,
        lookback_bars=3,
        stop_buffer_price=0.02,
    )

    assert repaired["setup_id"].tolist() == ["invalid-long", "invalid-short"]
    assert repaired["stop_price"].tolist() == pytest.approx([95.98, 104.02])
    assert repaired["target_price"].tolist() == pytest.approx([108.04, 91.96])
    assert repaired["stop_repair_applied"].all()
    assert repaired["stop_basis"].eq("m5_recent_12_bar_extreme_reanchored").all()
    assert audit["repair_status"].tolist() == ["reanchored", "reanchored"]
    assert audit["bars_available"].tolist() == [3, 3]
    assert audit["new_stop_price"].tolist() == pytest.approx([95.98, 104.02])
    # Neither the trigger bar's 50 low nor 150 high is used.
    assert 50.0 not in repaired["stop_price"].tolist()
    assert 150.0 not in repaired["stop_price"].tolist()


def test_reanchor_invalid_dp_stops_leaves_plan_unresolved_with_insufficient_history():
    timestamp = pd.Timestamp("2026-01-01T00:10:00Z")
    invalid_plans = pd.DataFrame(
        [
            {
                "setup_id": "insufficient-history",
                "direction": "bullish",
                "entry_time": timestamp,
                "entry_price": 100.0,
                "stop_price": 105.0,
                "target_price": 110.0,
            }
        ]
    )
    bars = pd.DataFrame(
        [
            {"timestamp": pd.Timestamp("2026-01-01T00:00:00Z"), "high": 101.0, "low": 99.0},
            {"timestamp": pd.Timestamp("2026-01-01T00:05:00Z"), "high": 102.0, "low": 98.0},
            # The entry timestamp itself cannot count as prior completed history.
            {"timestamp": timestamp, "high": 150.0, "low": 50.0},
        ]
    )

    repaired, audit = reanchor_invalid_dp_stops_to_m5_structure(
        invalid_plans,
        bars,
        lookback_bars=3,
    )

    assert repaired.empty
    assert audit.loc[0, "repair_status"] == "unresolved"
    assert audit.loc[0, "repair_reason"] == "insufficient_completed_m5_history"
    assert audit.loc[0, "bars_available"] == 2
