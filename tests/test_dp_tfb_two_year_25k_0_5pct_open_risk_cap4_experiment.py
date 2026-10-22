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
