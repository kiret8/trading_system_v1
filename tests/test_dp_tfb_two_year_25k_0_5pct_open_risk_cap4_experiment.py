import pandas as pd

from scripts.dp_tfb_two_year_25k_1pct_open_risk_cap4_experiment import (
    AGGREGATE_OPEN_RISK_CAP as CAP1_OPEN_RISK,
    RISK_FRACTION as RISK1,
    build_execution_config as build_1pct_config,
)
from scripts.dp_tfb_two_year_25k_0_5pct_open_risk_cap4_experiment import (
    AGGREGATE_OPEN_RISK_CAP,
    END,
    INITIAL_CAPITAL,
    RISK_FRACTION,
    START,
    build_daily_drawdown_analysis,
    build_execution_config,
    deterministic_spread_points,
    build_monthly_account_performance,
    summarize_daily_drawdowns,
)


def test_half_percent_risk_config_keeps_four_percent_cap_and_baseline_unchanged():
    baseline = build_1pct_config()
    half_percent = build_execution_config()

    assert RISK1 == 0.01
    assert CAP1_OPEN_RISK == 0.04
    assert baseline.risk_fraction == 0.01
    assert baseline.max_total_open_risk == 0.04

    assert RISK_FRACTION == 0.005
    assert AGGREGATE_OPEN_RISK_CAP == 0.04
    assert INITIAL_CAPITAL == 25_000.0
    assert half_percent.initial_capital == 25_000.0
    assert half_percent.risk_fraction == 0.005
    assert half_percent.risk_tiers == (0.005,)
    assert half_percent.max_total_open_risk == 0.04
    assert half_percent.breakout_max_positions is None
    assert half_percent.remove_stops_during_rollover is True


def test_execution_config_supports_three_point_five_percent_open_risk_limit_with_active_rollover_stops():
    config = build_execution_config(
        keep_stops_during_rollover=True,
        open_risk_limit_pct=3.5,
    )

    assert config.initial_capital == 25_000.0
    assert config.risk_fraction == 0.005
    assert config.risk_tiers == (0.005,)
    assert config.max_total_open_risk == 0.035
    assert config.remove_stops_during_rollover is False


def test_execution_config_rejects_invalid_open_risk_limit():
    import pytest

    with pytest.raises(ValueError, match="open_risk_limit_pct"):
        build_execution_config(open_risk_limit_pct=0.0)
    with pytest.raises(ValueError, match="open_risk_limit_pct"):
        build_execution_config(open_risk_limit_pct=100.1)


def test_execution_config_keeps_fifteen_minute_news_lock_with_seven_minute_exit():
    config = build_execution_config(news_exit_pre_minutes=7)

    assert config.force_close_on_high_impact_news is True
    assert config.news_exit_pre_minutes == 7
    assert config.pre_news_minutes == 15
    assert config.post_news_minutes == 15


def test_execution_config_supports_zero_commission_no_news_exit_and_scaled_swap():
    config = build_execution_config(
        commission_rate_override=0.0,
        force_close_on_high_impact_news=False,
        swap_enabled=True,
        swap_long_usd_per_001_lot=-0.525,
        swap_short_usd_per_001_lot=0.36,
    )

    assert config.engine_config().commission_rate_override == 0.0
    assert config.force_close_on_high_impact_news is False
    assert config.pre_news_minutes == 15
    assert config.post_news_minutes == 15
    assert config.swap_enabled is True
    assert config.contract_size == 100.0
    assert config.swap_long_points == -52.5
    assert config.swap_short_points == 36.0


def test_execution_config_can_disable_weekend_force_close_without_changing_risk_caps():
    config = build_execution_config(
        open_risk_limit_pct=4.0,
        force_close_on_high_impact_news=False,
        force_close_on_weekend=False,
        commission_rate_override=0.0,
        swap_enabled=True,
        swap_long_usd_per_001_lot=-0.525,
        swap_short_usd_per_001_lot=0.36,
    )

    assert config.initial_capital == 25_000.0
    assert config.risk_fraction == 0.005
    assert config.max_total_open_risk == 0.04
    assert config.force_close_on_high_impact_news is False
    assert config.force_close_on_weekend is False
    assert config.pre_news_minutes == 15
    assert config.post_news_minutes == 15


def test_seeded_spread_is_reproducible_and_inclusive_of_both_bounds():
    timestamps = pd.Series(pd.date_range("2025-01-01", periods=100, freq="min"))

    first = deterministic_spread_points(
        timestamps, minimum=12, maximum=15, seed=20261117
    )
    second = deterministic_spread_points(
        timestamps, minimum=12, maximum=15, seed=20261117
    )

    assert first.min() == 12
    assert first.max() == 15
    pd.testing.assert_series_equal(first, second)


def test_daily_drawdown_analysis_detects_five_percent_intraday_and_day_start_losses():
    times = pd.to_datetime(
        [
            "2024-09-10T00:00:00Z",
            "2024-09-10T00:01:00Z",
            "2024-09-10T00:02:00Z",
            "2024-09-11T00:00:00Z",
        ],
        utc=True,
    )
    equity = pd.DataFrame(
        {
            "timestamp": times,
            "equity": [25_000.0, 26_000.0, 24_500.0, 23_000.0],
        }
    )

    daily = build_daily_drawdown_analysis(equity, initial_capital=25_000.0)
    summary = summarize_daily_drawdowns(daily)

    assert daily["date_utc"].tolist() == ["2024-09-10", "2024-09-11"]
    assert daily.loc[0, "day_start_loss_hit_5pct"] == False
    assert daily.loc[0, "intraday_drawdown_hit_5pct"] == True
    assert daily.loc[1, "day_start_loss_hit_5pct"] == True
    assert summary["any_day_hit_5pct"] is True
    assert summary["days_at_or_beyond_threshold_by_day_start_loss"] == 1
    assert summary["days_at_or_beyond_threshold_by_intraday_peak_to_trough"] == 2
    assert summary["days_at_or_beyond_threshold_by_either_measure"] == 2
    assert summary["first_day_hit_5pct"] == "2024-09-10"


def test_daily_drawdown_analysis_does_not_flag_losses_below_five_percent():
    equity = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2024-09-10T00:00:00Z",
                    "2024-09-10T00:01:00Z",
                    "2024-09-11T00:00:00Z",
                ],
                utc=True,
            ),
            "equity": [25_000.0, 24_000.0, 23_500.0],
        }
    )

    daily = build_daily_drawdown_analysis(equity, initial_capital=25_000.0)
    summary = summarize_daily_drawdowns(daily)

    assert summary["any_day_hit_5pct"] is False
    assert summary["days_at_or_beyond_threshold_by_either_measure"] == 0


def test_monthly_account_performance_covers_full_period_and_keeps_closed_trade_pnl():
    equity = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2024-09-10T00:00:00Z",
                    "2024-10-01T00:00:00Z",
                    "2026-09-09T23:59:00Z",
                ],
                utc=True,
            ),
            "equity": [25_100.0, 25_200.0, 27_000.0],
        }
    )
    trades = pd.DataFrame(
        [
            {
                "status": "closed",
                "exit_time": pd.Timestamp("2024-09-20T12:00:00Z"),
                "pnl": 100.0,
            },
            {
                "status": "open_at_end",
                "exit_time": pd.NaT,
                "pnl": None,
            },
        ]
    )
    daily = build_daily_drawdown_analysis(equity, initial_capital=25_000.0)
    monthly = build_monthly_account_performance(
        equity, trades, daily, initial_capital=25_000.0
    )

    assert len(monthly) == 25
    sep_2024 = monthly.loc[monthly["month"].eq("2024-09")].iloc[0]
    assert sep_2024["closed_trades"] == 1
    assert sep_2024["realized_closed_trade_net_pnl"] == 100.0
    assert monthly.iloc[-1]["month"] == "2026-09"
    assert START == pd.Timestamp("2024-09-10T00:00:00Z")
    assert END == pd.Timestamp("2026-09-10T00:00:00Z")



def test_rollover_audit_summary_identifies_stop_cross_and_position_loss_contribution():
    from scripts.dp_tfb_two_year_25k_0_5pct_open_risk_cap4_experiment import (
        build_rollover_audit_summary,
    )

    peak_ts = "2025-10-09T20:45:00+00:00"
    cross_ts = "2025-10-09T20:55:00+00:00"
    trough_ts = "2025-10-09T21:05:00+00:00"
    audit = {
        "window_start_utc": "2025-10-08T00:00:00+00:00",
        "window_end_utc": "2025-10-11T00:00:00+00:00",
        "bars": [
            {
                "timestamp_utc": peak_ts,
                "timestamp_sk": "2025-10-09T22:45:00+02:00",
                "rollover_active": True,
                "balance": 25_500.0,
                "equity": 26_000.0,
                "floating_pnl_at_close_mark": 500.0,
                "open_positions": 1,
            },
            {
                "timestamp_utc": cross_ts,
                "timestamp_sk": "2025-10-09T22:55:00+02:00",
                "rollover_active": True,
                "balance": 25_500.0,
                "equity": 25_000.0,
                "floating_pnl_at_close_mark": -500.0,
                "open_positions": 1,
            },
            {
                "timestamp_utc": trough_ts,
                "timestamp_sk": "2025-10-09T23:05:00+02:00",
                "rollover_active": True,
                "balance": 25_500.0,
                "equity": 24_530.0,
                "floating_pnl_at_close_mark": -970.0,
                "open_positions": 1,
            },
        ],
        "positions": [
            {
                "timestamp_utc": peak_ts,
                "timestamp_sk": "2025-10-09T22:45:00+02:00",
                "rollover_active": True,
                "setup_id": "dp-1",
                "strategy": "david_paul_reverse_divergence",
                "position_type": "plan",
                "direction": "long",
                "entry_time_utc": "2025-10-09T20:43:00+00:00",
                "entry_price": 2500.0,
                "current_stop": None,
                "saved_pre_rollover_stop": 2490.0,
                "stop_is_removed": True,
                "stop_moved_to_be": False,
                "original_stop": 2490.0,
                "volume_lots": 0.1,
                "actual_risk": 100.0,
                "remaining_fraction": 1.0,
                "floating_pnl_at_close_mark": 500.0,
                "float_mark_price": 2550.0,
            },
            {
                "timestamp_utc": trough_ts,
                "timestamp_sk": "2025-10-09T23:05:00+02:00",
                "rollover_active": True,
                "setup_id": "dp-1",
                "strategy": "david_paul_reverse_divergence",
                "position_type": "plan",
                "direction": "long",
                "entry_time_utc": "2025-10-09T20:43:00+00:00",
                "entry_price": 2500.0,
                "current_stop": None,
                "saved_pre_rollover_stop": 2490.0,
                "stop_is_removed": True,
                "stop_moved_to_be": False,
                "original_stop": 2490.0,
                "volume_lots": 0.1,
                "actual_risk": 100.0,
                "remaining_fraction": 1.0,
                "floating_pnl_at_close_mark": -970.0,
                "float_mark_price": 2403.0,
            },
        ],
        "events": [
            {
                "timestamp_utc": "2025-10-09T20:45:00+00:00",
                "timestamp_sk": "2025-10-09T22:45:00+02:00",
                "event": "stop_removed_for_rollover",
                "setup_id": "dp-1",
                "strategy": "david_paul_reverse_divergence",
                "direction": "long",
                "stop_before_rollover": 2490.0,
                "stop_after_event": None,
            },
            {
                "timestamp_utc": cross_ts,
                "timestamp_sk": "2025-10-09T22:55:00+02:00",
                "event": "price_crossed_saved_stop_while_stop_removed",
                "setup_id": "dp-1",
                "strategy": "david_paul_reverse_divergence",
                "direction": "long",
                "entry_time_utc": "2025-10-09T20:43:00+00:00",
                "stop_before_rollover": 2490.0,
                "m1_open": 2500.0,
                "m1_high": 2501.0,
                "m1_low": 2485.0,
                "m1_close": 2490.0,
            },
        ],
    }
    daily = pd.DataFrame(
        [
            {
                "date_utc": "2025-10-09",
                "max_intraday_peak_to_trough_pct": -0.0565,
                "max_intraday_peak_to_trough_dollars": -1470.0,
                "intraday_peak_timestamp_utc": peak_ts,
                "intraday_peak_equity": 26_000.0,
                "intraday_trough_timestamp_utc": trough_ts,
                "intraday_trough_equity": 24_530.0,
            }
        ]
    )
    trades = pd.DataFrame(
        [
            {
                "setup_id": "dp-1",
                "strategy": "david_paul_reverse_divergence",
                "direction": "long",
                "status": "closed",
                "entry_time": pd.Timestamp("2025-10-09T20:43:00Z"),
                "exit_time": pd.Timestamp(trough_ts),
                "resolution": "stop",
                "pnl": -970.0,
                "initial_stop": 2490.0,
                "final_stop": 2490.0,
                "stop_updates": 0,
            }
        ]
    )

    summary = build_rollover_audit_summary(
        audit, daily, trades, target_date_utc="2025-10-09"
    )

    assert summary["rollover_overlaps_peak_to_trough_window"] is True
    assert summary["saved_stop_cross_event_count_in_audit_window"] == 1
    assert summary["saved_stop_cross_count_between_peak_and_trough"] == 1
    assert summary["closed_trade_count_between_peak_and_trough"] == 1
    assert summary["balance_change_peak_to_trough"] == 0.0
    assert summary["floating_pnl_change_peak_to_trough"] == -1470.0
    assert summary["positions_with_largest_peak_to_trough_floating_pnl_drops"][0]["setup_id"] == "dp-1"


def test_shared_replay_rollover_audit_logs_removed_stop_touch_and_restoration(monkeypatch):
    from scripts import combined_pa_no_h1_rejection_dp_tfb_experiment as engine

    monkeypatch.setattr(engine, "START", START)
    monkeypatch.setattr(engine, "END", END)
    start = pd.Timestamp("2025-10-09T20:43:00Z")
    timestamps = pd.date_range(start, periods=95, freq="min")
    bars = []
    for ts in timestamps:
        if ts < pd.Timestamp("2025-10-09T20:45:00Z"):
            o, h, l, close = 2500.0, 2502.0, 2498.0, 2500.0
        elif ts < pd.Timestamp("2025-10-09T22:15:00Z"):
            if ts == pd.Timestamp("2025-10-09T20:45:00Z"):
                o, h, l, close = 2500.0, 2501.0, 2480.0, 2485.0
            else:
                o, h, l, close = 2485.0, 2490.0, 2478.0, 2480.0
        elif ts == pd.Timestamp("2025-10-09T22:15:00Z"):
            o, h, l, close = 2478.0, 2482.0, 2470.0, 2475.0
        else:
            o, h, l, close = 2475.0, 2478.0, 2470.0, 2475.0
        bars.append(
            {"timestamp": ts, "open": o, "high": h, "low": l, "close": close}
        )
    m1 = pd.DataFrame(bars)
    plans = pd.DataFrame(
        [
            {
                "setup_id": "rollover-audit-plan-1",
                "strategy": "david_paul_reverse_divergence",
                "direction": "bullish",
                "entry_time": start,
                "entry_price": 2500.0,
                "stop_price": 2490.0,
                "target_price": 2600.0,
                "reward_r": 10.0,
            }
        ]
    )
    config = engine.SharedExecutionConfig(
        initial_capital=25_000.0,
        risk_fraction=0.005,
        risk_tiers=(0.005,),
        max_total_open_risk=0.04,
        entry_slippage_price=0.02,
        breakout_max_positions=None,
    )
    equity_audit, trades, result = engine.run_shared_replay(
        plans,
        pd.DataFrame(),
        m1=m1,
        h4_atr=pd.DataFrame(columns=["close_time", "atr"]),
        news_events=None,
        config=config,
        strategies={"david_paul_reverse_divergence"},
        audit_window_utc=(
            pd.Timestamp("2025-10-09T20:40:00Z"),
            pd.Timestamp("2025-10-09T22:20:00Z"),
        ),
    )
    equity_plain, trades_plain, plain_result = engine.run_shared_replay(
        plans,
        pd.DataFrame(),
        m1=m1,
        h4_atr=pd.DataFrame(columns=["close_time", "atr"]),
        news_events=None,
        config=config,
        strategies={"david_paul_reverse_divergence"},
    )
    pd.testing.assert_frame_equal(equity_audit, equity_plain)
    pd.testing.assert_frame_equal(trades, trades_plain)
    assert {key: value for key, value in result.items() if key != "_rollover_audit"} == plain_result

    audit = result["_rollover_audit"]
    event_types = [event["event"] for event in audit["events"]]
    assert "stop_removed_for_rollover" in event_types
    assert "price_crossed_saved_stop_while_stop_removed" in event_types
    assert "stop_restored_after_rollover" in event_types
    assert trades.loc[trades["setup_id"].eq("rollover-audit-plan-1"), "status"].iloc[0] == "closed"



def test_shared_replay_keeps_plan_stop_active_during_rollover_when_opted_in(monkeypatch):
    from scripts import combined_pa_no_h1_rejection_dp_tfb_experiment as engine
    from scripts.dp_tfb_two_year_25k_0_5pct_open_risk_cap4_experiment import (
        build_execution_config,
    )

    monkeypatch.setattr(engine, "START", START)
    monkeypatch.setattr(engine, "END", END)
    start = pd.Timestamp("2025-10-09T20:43:00Z")
    timestamps = pd.date_range(start, periods=5, freq="min")
    bars = []
    for ts in timestamps:
        if ts < pd.Timestamp("2025-10-09T20:45:00Z"):
            o, h, low, close = 2500.0, 2502.0, 2498.0, 2500.0
        elif ts == pd.Timestamp("2025-10-09T20:45:00Z"):
            # First Skopje rollover minute: price crosses the plan's saved stop.
            o, h, low, close = 2500.0, 2501.0, 2480.0, 2485.0
        else:
            o, h, low, close = 2485.0, 2488.0, 2478.0, 2480.0
        bars.append({"timestamp": ts, "open": o, "high": h, "low": low, "close": close})
    m1 = pd.DataFrame(bars)
    plans = pd.DataFrame(
        [
            {
                "setup_id": "always-active-rollover-plan-1",
                "strategy": "david_paul_reverse_divergence",
                "direction": "bullish",
                "entry_time": start,
                "entry_price": 2500.0,
                "stop_price": 2490.0,
                "target_price": 2600.0,
                "reward_r": 10.0,
            }
        ]
    )
    config = build_execution_config(keep_stops_during_rollover=True)
    assert config.remove_stops_during_rollover is False

    equity, trades, result = engine.run_shared_replay(
        plans,
        pd.DataFrame(),
        m1=m1,
        h4_atr=pd.DataFrame(columns=["close_time", "atr"]),
        news_events=None,
        config=config,
        strategies={"david_paul_reverse_divergence"},
        audit_window_utc=(
            pd.Timestamp("2025-10-09T20:40:00Z"),
            pd.Timestamp("2025-10-09T20:50:00Z"),
        ),
    )

    trade = trades.loc[trades["setup_id"].eq("always-active-rollover-plan-1")].iloc[0]
    assert trade["status"] == "closed"
    assert trade["resolution"] == "stop"
    assert pd.Timestamp(trade["exit_time"]) == pd.Timestamp("2025-10-09T20:45:00Z")
    events = result["_rollover_audit"]["events"]
    event_types = [event["event"] for event in events]
    assert "stop_removed_for_rollover" not in event_types
    assert "price_crossed_saved_stop_while_stop_removed" not in event_types
    assert not equity.empty



def test_daily_balance_equity_summary_uses_local_day_open_and_close_references():
    from scripts.dp_tfb_two_year_25k_0_5pct_open_risk_cap4_experiment import (
        build_daily_balance_equity_summary,
    )

    equity = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2025-10-08T21:59:00Z",  # 23:59 in Skopje on Oct 8
                    "2025-10-08T22:00:00Z",  # 00:00 in Skopje on Oct 9
                    "2025-10-09T16:40:00Z",
                    "2025-10-09T21:59:00Z",  # 23:59 in Skopje on Oct 9
                    "2025-10-09T22:00:00Z",  # 00:00 in Skopje on Oct 10
                ],
                utc=True,
            ),
            "balance": [30_000.0, 30_000.0, 30_100.0, 30_050.0, 30_050.0],
            "equity": [31_000.0, 31_200.0, 29_000.0, 30_050.0, 30_050.0],
        }
    )

    daily = build_daily_balance_equity_summary(equity, initial_capital=25_000.0)
    day = daily.loc[daily["date_local"].eq("2025-10-09")].iloc[0]

    assert day["opening_reference_basis"] == "prior_available_M1_close"
    assert day["opening_balance"] == 30_000.0
    assert day["closing_balance"] == 30_050.0
    assert day["balance_change"] == 50.0
    assert day["opening_equity"] == 31_000.0
    assert day["closing_equity"] == 30_050.0
    assert day["equity_change"] == -950.0
    assert not bool(day["partial_day_at_period_start"])
    assert not bool(day["partial_day_at_period_end"])
