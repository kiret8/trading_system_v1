import numpy as np
import pandas as pd
import pytest

from scripts.combined_pa_no_h1_rejection_dp_tfb_experiment import (
    BREAKOUT_NAME,
    EXPERIMENT_SCENARIOS,
    RISK_LADDER_1_TO_5_PERCENT,
    SharedExecutionConfig,
    _max_metrics,
    fixed_risk_volume,
    run_shared_replay,
    size_for_risk_policy,
)
from trading_system.fundamental.replay import setup_reading_allowed
from trading_system.strategy_v33.trend_following_breakout import (
    attach_fundamental_context,
)

T0 = pd.Timestamp("2026-01-06T10:00:00Z")


def _bars(times, opens, highs=None, lows=None, closes=None, spreads=None):
    count = len(times)
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(times, utc=True),
            "open": opens,
            "high": highs if highs is not None else opens,
            "low": lows if lows is not None else opens,
            "close": closes if closes is not None else opens,
            "spread": spreads if spreads is not None else [0.0] * count,
        }
    )


def _plan(setup_id="p1", strategy="price_action", time=T0, direction="bullish"):
    return {
        "setup_id": setup_id,
        "strategy": strategy,
        "direction": direction,
        "entry_time": time,
        "entry_price": 2000.0,
        "stop_price": 1999.0 if direction == "bullish" else 2001.0,
        "target_price": 2002.0 if direction == "bullish" else 1998.0,
        "reward_r": 2.0,
    }


def _run(plans, bars, *, signals=None, h4_atr=None, news=None, config=None):
    return run_shared_replay(
        pd.DataFrame(plans),
        pd.DataFrame(signals or []),
        m1=bars,
        h4_atr=h4_atr
        if h4_atr is not None
        else pd.DataFrame(columns=["close_time", "atr"]),
        news_events=news if news is not None else pd.DataFrame(),
        config=config or SharedExecutionConfig(initial_capital=10_000, risk_fraction=0.01),
    )


def test_fixed_risk_rounds_down_and_skips_when_minimum_lot_exceeds_budget():
    sized = fixed_risk_volume(
        equity=10_000,
        risk_fraction=0.005,
        entry=2000.02,
        stop=1990.0,
    )
    assert sized["intended_risk"] == pytest.approx(50.0)
    assert sized["volume_lots"] == pytest.approx(0.04)
    assert sized["actual_risk"] <= sized["intended_risk"]

    too_small = fixed_risk_volume(
        equity=100,
        risk_fraction=0.005,
        entry=2000.02,
        stop=1990.0,
    )
    assert too_small["volume_lots"] == 0
    assert too_small["minimum_lot_risk"] > too_small["intended_risk"]

    _, trades, _ = _run(
        [_plan()],
        _bars([T0], [2000.0]),
        config=SharedExecutionConfig(initial_capital=100, risk_fraction=0.005),
    )
    assert trades.iloc[0]["status"] == "skipped_minimum_lot_exceeds_risk_budget"
    assert trades.iloc[0]["volume_lots"] == 0


def test_strict_040_percent_opens_only_within_budget_and_preserves_structural_stop():
    config = SharedExecutionConfig(
        initial_capital=25_000,
        risk_fraction=0.004,
        risk_tiers=(0.004,),
        max_total_open_risk=0.04,
    )
    _, trades, _ = _run([_plan()], _bars([T0], [2000.0]), config=config)
    trade = trades.loc[trades["status"].eq("open_at_end")].iloc[0]
    assert trade["selected_risk_tier_percent"] == pytest.approx(0.4)
    assert trade["intended_risk"] == pytest.approx(100.0)
    assert trade["actual_risk"] <= trade["intended_risk"]
    assert trade["logical_sl"] == pytest.approx(1999.0)
    assert trade["structural_stop_distance"] == pytest.approx(1.0)
    assert trade["execution_stop_distance"] > trade["structural_stop_distance"]

    too_wide = _plan("wide-stop")
    too_wide["stop_price"] = 1900.0
    _, skipped, _ = _run([too_wide], _bars([T0], [2000.0]), config=config)
    assert skipped.iloc[0]["status"] == "skipped_minimum_lot_exceeds_risk_budget"
    assert skipped.iloc[0]["reason"] == "minimum_lot_exceeds_fixed_risk_budget"
    assert skipped.iloc[0]["logical_stop"] == pytest.approx(1900.0)


@pytest.mark.parametrize("expected_tier", RISK_LADDER_1_TO_5_PERCENT)
def test_adaptive_sizer_selects_each_lowest_executable_tier(expected_tier):
    equity = 1_000.0
    minimum_risk_fraction = (
        0.0075 if expected_tier == RISK_LADDER_1_TO_5_PERCENT[0] else expected_tier - 0.0025
    )
    target_minimum_risk = equity * minimum_risk_fraction
    low_distance, high_distance = 0.01, 100.0
    for _ in range(80):
        distance = (low_distance + high_distance) / 2
        minimum_risk = fixed_risk_volume(
            equity=equity,
            risk_fraction=0.01,
            entry=2000.0,
            stop=2000.0 - distance,
        )["minimum_lot_risk"]
        if minimum_risk < target_minimum_risk:
            low_distance = distance
        else:
            high_distance = distance
    sized = size_for_risk_policy(
        equity=equity,
        risk_tiers=RISK_LADDER_1_TO_5_PERCENT,
        entry=2000.0,
        stop=2000.0 - (low_distance + high_distance) / 2,
    )
    assert sized["selected_risk_fraction"] == pytest.approx(expected_tier)
    assert sized["volume_lots"] >= 0.01
    assert sized["actual_risk"] <= sized["intended_risk"]
    assert sized["risk_tier_index"] == RISK_LADDER_1_TO_5_PERCENT.index(expected_tier)


def test_adaptive_five_percent_ceiling_skips_without_forcing_minimum_lot():
    config = SharedExecutionConfig(
        initial_capital=1_000,
        risk_fraction=0.01,
        risk_tiers=RISK_LADDER_1_TO_5_PERCENT,
        max_total_open_risk=None,
    )
    wide_stop = _plan("over-five")
    wide_stop["stop_price"] = 1940.0
    _, trades, result = _run([wide_stop], _bars([T0], [2000.0]), config=config)
    assert trades.iloc[0]["status"] == "skipped_minimum_lot_risk_exceeds_5pct"
    assert trades.iloc[0]["reason"] == "minimum_lot_risk_exceeds_5pct"
    assert trades.iloc[0]["volume_lots"] == 0
    assert trades.iloc[0]["risk_tiers_attempted"] == "1%;1.5%;2%;2.5%;3%;3.5%;4%;4.5%;5%"
    assert result["aggregate_open_risk_cap_enabled"] is False
    assert result["risk_cap_fraction"] is None


def test_no_cap_scenario_can_exceed_four_percent_but_strict_scenario_keeps_cap():
    scenario_a, scenario_b = EXPERIMENT_SCENARIOS
    assert scenario_a["max_total_open_risk"] == pytest.approx(0.04)
    assert scenario_b["max_total_open_risk"] is None

    plans = [_plan("pa", "price_action"), _plan("dp", "david_paul_reverse_divergence")]
    bars = _bars([T0, T0 + pd.Timedelta(minutes=1)], [2000.0, 2000.0])
    equity, trades, result = _run(
        plans,
        bars,
        config=SharedExecutionConfig(
            initial_capital=1_000,
            risk_fraction=0.03,
            risk_tiers=(0.03,),
            max_total_open_risk=None,
        ),
    )
    assert trades["status"].tolist().count("open_at_end") == 2
    assert result["aggregate_open_risk_cap_enabled"] is False
    assert equity["reserved_open_risk_fraction_of_marked_equity"].max() > 0.04


def test_cash_and_percentage_drawdowns_track_independent_peak_trough_pairs():
    equity = pd.DataFrame(
        {
            "timestamp": pd.date_range(T0, periods=4, freq="min"),
            "balance": [10_000.0, 8_000.0, 20_000.0, 17_500.0],
            "equity": [10_000.0, 8_000.0, 20_000.0, 17_500.0],
        }
    )
    metrics = _max_metrics(equity, pd.DataFrame(), 1_000.0)
    assert metrics["max_drawdown_dollars"] == pytest.approx(-2_500.0)
    assert metrics["max_drawdown_peak_equity"] == pytest.approx(20_000.0)
    assert metrics["max_drawdown_trough_equity"] == pytest.approx(17_500.0)
    assert metrics["max_drawdown_percent"] == pytest.approx(-0.2)
    assert metrics["max_drawdown_percent_peak_equity"] == pytest.approx(10_000.0)
    assert metrics["max_drawdown_percent_trough_equity"] == pytest.approx(8_000.0)


def test_shared_risk_cap_competes_across_strategies_without_global_position_limit():
    plans = [
        _plan("pa", "price_action"),
        _plan("dp", "david_paul_reverse_divergence"),
    ]
    bars = _bars([T0, T0 + pd.Timedelta(minutes=1)], [2000.0, 2000.0])
    _, trades, result = _run(
        plans,
        bars,
        config=SharedExecutionConfig(
            initial_capital=1_000,
            risk_fraction=0.01,
            max_total_open_risk=0.015,
        ),
    )
    assert result["risk_cap_rejections"] == 1
    assert trades["status"].tolist().count("open_at_end") == 1
    assert trades["status"].tolist().count("skipped_max_total_open_risk") == 1
    assert trades.loc[trades["status"].eq("open_at_end"), "strategy"].iloc[0] == (
        "david_paul_reverse_divergence"
    )
    assert result["max_open_positions_observed"] == 1


def test_four_percent_cap_allows_multiple_non_breakout_positions():
    plans = [
        _plan("pa", "price_action"),
        _plan("dp", "david_paul_reverse_divergence"),
    ]
    bars = _bars([T0, T0 + pd.Timedelta(minutes=1)], [2000.0, 2000.0])
    _, trades, result = _run(
        plans,
        bars,
        config=SharedExecutionConfig(
            initial_capital=1_000,
            risk_fraction=0.01,
            max_total_open_risk=0.04,
        ),
    )
    assert trades["status"].tolist().count("open_at_end") == 2
    assert result["max_open_positions_observed"] == 2


def test_breakout_trailing_stop_ratchets_after_bar_and_activates_next_m1():
    bars = _bars(
        [T0, T0 + pd.Timedelta(minutes=1), T0 + pd.Timedelta(minutes=2)],
        [2000.0, 2000.0, 2005.0],
        highs=[2000.0, 2010.0, 2006.0],
        lows=[2000.0, 2000.0, 2003.0],
        closes=[2000.0, 2005.0, 2004.0],
    )
    signals = [
        {
            "signal_id": "tfb1",
            "direction": "long",
            "signal_time": T0,
            "signal_close": 2000.0,
            "atr": 5.0,
            "fundamental_available": False,
        }
    ]
    h4_atr = pd.DataFrame(
        [{"close_time": T0 - pd.Timedelta(hours=1), "atr": 2.0}]
    )
    _, trades, _ = _run(
        [],
        bars,
        signals=signals,
        h4_atr=h4_atr,
        config=SharedExecutionConfig(initial_capital=10_000, risk_fraction=0.01),
    )
    trade = trades.loc[trades["status"].eq("closed")].iloc[0]
    assert trade["strategy"] == BREAKOUT_NAME
    assert trade["initial_stop"] == pytest.approx(1990.02)
    assert trade["final_stop"] == pytest.approx(2004.0)
    assert trade["exit_time"] == T0 + pd.Timedelta(minutes=2)
    assert trade["exit_price"] == pytest.approx(2004.0)
    assert trade["resolution"] == "stop"


def test_breakout_concurrency_is_limited_to_one_without_limiting_other_strategies():
    bars = _bars([T0, T0 + pd.Timedelta(minutes=1)], [2000.0, 2000.0])
    signals = [
        {
            "signal_id": signal_id,
            "direction": "long",
            "signal_time": T0,
            "signal_close": 2000.0,
            "atr": 2.0,
        }
        for signal_id in ("tfb-a", "tfb-b")
    ]
    h4_atr = pd.DataFrame(
        [{"close_time": T0 - pd.Timedelta(hours=1), "atr": 2.0}]
    )
    _, trades, result = _run(
        [],
        bars,
        signals=signals,
        h4_atr=h4_atr,
    )
    assert result["max_open_positions_observed"] == 1
    assert trades["status"].tolist().count("open_at_end") == 1
    assert trades["status"].tolist().count(
        "skipped_breakout_position_already_open"
    ) == 1


def test_breakout_concurrency_can_be_unlimited_when_configured_none():
    bars = _bars([T0, T0 + pd.Timedelta(minutes=1)], [2000.0, 2000.0])
    signals = [
        {
            "signal_id": signal_id,
            "direction": "long",
            "signal_time": T0,
            "signal_close": 2000.0,
            "atr": 2.0,
        }
        for signal_id in ("tfb-unlimited-a", "tfb-unlimited-b")
    ]
    h4_atr = pd.DataFrame(
        [{"close_time": T0 - pd.Timedelta(hours=1), "atr": 2.0}]
    )
    config = SharedExecutionConfig(
        initial_capital=25_000.0,
        risk_fraction=0.01,
        risk_tiers=(0.01,),
        max_total_open_risk=None,
        breakout_max_positions=None,
    )

    _, trades, result = _run([], bars, signals=signals, h4_atr=h4_atr, config=config)

    assert result["max_open_positions_observed"] == 2
    assert trades["status"].tolist().count("open_at_end") == 2
    assert "skipped_breakout_position_already_open" not in trades["status"].tolist()


def test_news_lock_is_scheduled_only_and_t3_exit_applies_to_breakout():
    event_time = pd.Timestamp("2026-01-06T12:00:00Z")
    scheduled = pd.DataFrame(
        [
            {
                "published_at": "2026-01-06T10:30:00Z",
                "event_at": event_time,
                "impact": "high",
                "currency": "USD",
                "scheduled": True,
            },
            {
                "published_at": "2026-01-06T12:16:00Z",
                "event_at": pd.NaT,
                "impact": "high",
                "currency": "USD",
                "scheduled": False,
            },
        ]
    )
    assert setup_reading_allowed(
        pd.Timestamp("2026-01-06T11:44:59Z"), scheduled
    )[0]
    assert not setup_reading_allowed(
        pd.Timestamp("2026-01-06T11:45:00Z"), scheduled
    )[0]
    assert setup_reading_allowed(
        pd.Timestamp("2026-01-06T12:16:00Z"), scheduled
    )[0]

    start = pd.Timestamp("2026-01-06T11:00:00Z")
    times = pd.date_range(start, pd.Timestamp("2026-01-06T11:57:00Z"), freq="min")
    bars = _bars(times, [2000.0] * len(times))
    signals = [
        {
            "signal_id": "tfb-news",
            "direction": "long",
            "signal_time": start,
            "signal_close": 2000.0,
            "atr": 2.0,
        }
    ]
    h4_atr = pd.DataFrame([{"close_time": start, "atr": 2.0}])
    _, trades, _ = _run(
        [],
        bars,
        signals=signals,
        h4_atr=h4_atr,
        news=scheduled,
    )
    trade = trades.loc[trades["status"].eq("closed")].iloc[0]
    assert trade["strategy"] == BREAKOUT_NAME
    assert trade["exit_time"] == pd.Timestamp("2026-01-06T11:57:00Z")
    assert trade["resolution"] == "high_impact_news_force_close_scheduled"


def test_scheduled_news_force_close_uses_configured_seven_minute_cutoff():
    event_time = pd.Timestamp("2026-01-06T12:00:00Z")
    scheduled = pd.DataFrame(
        [
            {
                "published_at": "2026-01-06T10:30:00Z",
                "event_at": event_time,
                "impact": "high",
                "currency": "USD",
                "scheduled": True,
            }
        ]
    )
    start = pd.Timestamp("2026-01-06T11:00:00Z")
    cutoff = pd.Timestamp("2026-01-06T11:53:00Z")
    times = pd.date_range(start, cutoff, freq="min")
    bars = _bars(times, [2000.0] * len(times))
    config = SharedExecutionConfig(
        initial_capital=10_000,
        risk_fraction=0.01,
        news_exit_pre_minutes=7,
    )

    _, trades, _ = _run([_plan(time=start)], bars, news=scheduled, config=config)
    trade = trades.loc[trades["status"].eq("closed")].iloc[0]

    assert trade["exit_time"] == cutoff
    assert trade["resolution"] == "high_impact_news_force_close_scheduled"


def test_news_force_close_can_be_disabled_without_disabling_entry_lock():
    event_time = pd.Timestamp("2026-01-06T12:00:00Z")
    scheduled = pd.DataFrame(
        [
            {
                "published_at": "2026-01-06T10:30:00Z",
                "event_at": event_time,
                "impact": "high",
                "currency": "USD",
                "scheduled": True,
            }
        ]
    )
    start = pd.Timestamp("2026-01-06T11:00:00Z")
    end = pd.Timestamp("2026-01-06T12:16:00Z")
    times = pd.date_range(start, end, freq="min")
    bars = _bars(times, [2000.0] * len(times))
    plans = [
        _plan("before-lock", time=start),
        _plan("inside-lock", time=pd.Timestamp("2026-01-06T11:57:00Z")),
        _plan("after-lock", time=end),
    ]
    config = SharedExecutionConfig(
        initial_capital=10_000,
        risk_fraction=0.01,
        force_close_on_high_impact_news=False,
    )

    _, trades, _ = _run(plans, bars, news=scheduled, config=config)
    trades_by_id = trades.set_index("setup_id")

    assert trades_by_id.loc["before-lock", "status"] == "open_at_end"
    assert trades_by_id.loc["inside-lock", "status"] == "skipped_news_entry_lock"
    assert trades_by_id.loc["after-lock", "status"] == "open_at_end"


def test_weekend_force_close_can_be_disabled_for_positions_held_over_weekend():
    start = pd.Timestamp("2026-01-09T21:40:00Z")
    boundary = pd.Timestamp("2026-01-09T21:45:00Z")
    bars = _bars(
        pd.date_range(start, boundary + pd.Timedelta(minutes=2), freq="min"),
        [2000.0] * 8,
    )
    config = SharedExecutionConfig(
        initial_capital=10_000,
        risk_fraction=0.01,
        force_close_on_weekend=False,
        remove_stops_during_rollover=False,
    )

    _, trades, _ = _run([_plan(time=start)], bars, config=config)
    trade = trades.loc[trades["setup_id"].eq("p1")].iloc[0]

    assert trade["status"] == "open_at_end"
    assert trade["resolution"] == "end_of_data"


def test_zero_commission_override_is_reported_as_disabled():
    bars = _bars(
        [T0, T0 + pd.Timedelta(minutes=1)],
        [2000.0, 2000.0],
    )
    config = SharedExecutionConfig(
        initial_capital=10_000,
        risk_fraction=0.01,
        commission_rate_override=0.0,
    )

    _, _, result = _run([_plan()], bars, config=config)

    assert result["commission_model"] == "disabled"
    assert result["commission_rate_override"] == 0.0
    assert result["commission_total_paid_usd"] == 0.0


def test_stop_first_when_m1_touches_stop_and_target():
    bars = _bars([T0], [2000.0], highs=[2003.0], lows=[1998.0])
    _, trades, _ = _run([_plan()], bars)
    trade = trades.loc[trades["status"].eq("closed")].iloc[0]
    assert trade["resolution"] == "stop"
    assert trade["exit_price"] == pytest.approx(1999.0)
    assert trade["pnl"] < 0


def test_open_trade_is_marked_at_last_bar_without_synthetic_close():
    bars = _bars(
        [T0, T0 + pd.Timedelta(minutes=1)],
        [2000.0, 2000.0],
        closes=[2000.0, 2001.0],
    )
    equity, trades, result = _run([_plan()], bars)
    trade = trades.loc[trades["status"].eq("open_at_end")].iloc[0]
    assert pd.isna(trade["exit_time"])
    assert trade["floating_pnl"] > 0
    assert equity.iloc[-1]["equity"] > 10_000
    assert result["end_of_data_open_positions"] == 1


def test_breakout_fundamental_snapshot_does_not_use_future_daily_context():
    signals = pd.DataFrame(
        [
            {
                "signal_id": "before",
                "direction": "long",
                "signal_time": "2026-01-06T11:59:00Z",
                "atr": 2.0,
            },
            {
                "signal_id": "after",
                "direction": "long",
                "signal_time": "2026-01-06T12:00:00Z",
                "atr": 2.0,
            },
        ]
    )
    daily = pd.DataFrame(
        [
            {
                "day": "2026-01-06",
                "available_at": "2026-01-06T12:00:00Z",
                "gold_bias": "bullish",
                "usd_bias": "neutral",
                "gold_relevance": 0.9,
                "usd_relevance": 0.1,
                "confidence": 0.9,
            }
        ]
    )
    enriched = attach_fundamental_context(signals, pd.DataFrame(), daily_context=daily)
    assert len(enriched) == len(signals)
    assert not bool(enriched.loc[0, "fundamental_available"])
    assert bool(enriched.loc[1, "fundamental_available"])
    assert np.isfinite(enriched["fundamental_score"]).all()
