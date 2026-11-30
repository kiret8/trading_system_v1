import numpy as np
import pandas as pd
import pytest

from trading_system.strategy_v33.trend_following_breakout import (
    VARIANT_OPPOSITE_D1,
    VARIANT_TRAILING_ONLY,
    TrendFollowingBreakoutConfig,
    attach_fundamental_context,
    bar_close_times,
    compute_metrics,
    d1_regime_table,
    generate_signals,
    h4_breakout_table,
    map_signal_to_m1,
    regime_at,
    simulate_trend_following,
    size_position,
    trail_stop,
    wilder_atr,
)

T0 = pd.Timestamp("2026-01-06T10:00:00Z")  # Tuesday 11:00 Skopje: no lock, no rollover.
CFG = TrendFollowingBreakoutConfig(commission_rate_override=0.0, entry_slippage_price=0.0)
DEFAULT_ATR = ((T0 - pd.Timedelta(hours=1), 2.0),)


def _m1(times, opens, highs=None, lows=None, closes=None, spread=0.0):
    highs = highs or opens
    lows = lows or opens
    closes = closes or opens
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(times, utc=True),
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "spread": [spread] * len(opens),
        }
    )


def _minutes(n, start=T0):
    return [start + pd.Timedelta(minutes=i) for i in range(n)]


def _signal(time=T0, direction="long", atr=5.0):
    return pd.DataFrame(
        [{"signal_id": "s1", "direction": direction, "signal_time": time, "atr": atr}]
    )


def _h4_atr(*rows):
    return pd.DataFrame(rows, columns=["close_time", "atr"])


def _d1(*rows):
    return pd.DataFrame(rows, columns=["close_time", "regime"])


def _run(signals, m1, *, atr=DEFAULT_ATR, regimes=(), news=None, cfg=CFG):
    return simulate_trend_following(
        signals,
        m1=m1,
        h4_atr=_h4_atr(*atr),
        d1_regimes=_d1(*regimes),
        news_events=news,
        config=cfg,
    )


# ------------------------------------------------------------- indicators

def test_wilder_atr_uses_sma_seed_then_wilder_smoothing() -> None:
    high = [10, 12, 13, 12, 14, 15]
    low = [8, 9, 11, 10, 11, 13]
    close = [9, 11, 12, 11, 13, 14]
    atr = wilder_atr(high, low, close, period=3)

    assert np.isnan(atr[:3]).all()
    assert atr[3] == pytest.approx(7 / 3)  # mean of TR[1..3] = (3+2+2)/3
    assert atr[4] == pytest.approx(23 / 9)  # (7/3 * 2 + 3) / 3
    assert atr[5] == pytest.approx(64 / 27)  # (23/9 * 2 + 2) / 3


def _flat_h4(n, high=100.0, low=90.0, close=95.0):
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01T01:00:00Z", periods=n, freq="4h"),
            "open": close,
            "high": [high] * n,
            "low": [low] * n,
            "close": [close] * n,
        }
    )


def test_breakout_window_is_previous_20_bars_and_excludes_signal_bar() -> None:
    h4 = _flat_h4(22)
    h4.loc[20, ["high", "close"]] = [102.0, 101.0]  # closes above prior 20 highs (100)
    h4.loc[21, ["high", "close"]] = [101.5, 101.5]  # below the 102 high of bar 20

    table = h4_breakout_table(h4)

    assert (table["breakout"].iloc[:20] == "").all()
    assert table["breakout"].iloc[20] == "long"
    assert table["window_high"].iloc[20] == 100.0  # own 102 high is excluded
    assert table["window_high"].iloc[21] == 102.0  # but later bars see it
    assert table["breakout"].iloc[21] == ""

    equal = _flat_h4(21)
    equal.loc[20, "close"] = 100.0  # equals the prior max: strict inequality required
    assert h4_breakout_table(equal)["breakout"].iloc[20] == ""


def test_short_breakout_below_previous_20_lows() -> None:
    h4 = _flat_h4(21)
    h4.loc[20, ["low", "close"]] = [88.0, 89.0]
    table = h4_breakout_table(h4)
    assert table["breakout"].iloc[20] == "short"
    assert table["window_low"].iloc[20] == 90.0


def _d1_frame(closes):
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01T21:00:00Z", periods=len(closes), freq="1D"),
            "close": closes,
        }
    )


def test_d1_regime_bullish_bearish_and_neutral_on_slope() -> None:
    up = d1_regime_table(_d1_frame(np.linspace(1000, 1300, 260)))
    down = d1_regime_table(_d1_frame(np.linspace(1300, 1000, 260)))
    assert up["regime"].iloc[-1] == "bullish"
    assert down["regime"].iloc[-1] == "bearish"
    assert (up["regime"].iloc[:199] == "neutral").all()  # EMA warm-up

    # Close is above a falling EMA200: the slope condition must veto bullish.
    closes = [1000.0] * 200 + list(np.linspace(1000, 960, 25)[1:]) + [1100.0]
    mixed = d1_regime_table(_d1_frame(closes))
    last = mixed.iloc[-1]
    assert last["close"] > last["ema"]
    assert last["ema"] < last["ema_prev"]
    assert last["regime"] == "neutral"


def test_regime_is_only_known_after_the_d1_bar_closes() -> None:
    table = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2026-01-05T21:00Z", "2026-01-06T21:00Z"]),
            "close_time": pd.to_datetime(["2026-01-06T21:00Z", "2026-01-07T21:00Z"]),
            "regime": ["bullish", "bearish"],
        }
    )
    assert regime_at(table, pd.Timestamp("2026-01-06T20:59:59Z")) == "neutral"
    assert regime_at(table, pd.Timestamp("2026-01-06T21:00:00Z")) == "bullish"
    assert regime_at(table, pd.Timestamp("2026-01-07T20:59:59Z")) == "bullish"
    assert regime_at(table, pd.Timestamp("2026-01-07T21:00:00Z")) == "bearish"


def test_generate_signals_requires_regime_alignment_and_uses_close_time() -> None:
    h4 = _flat_h4(21)
    h4.loc[20, ["high", "close"]] = [102.0, 101.0]
    h4_table = h4_breakout_table(h4)
    d1_table = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2026-01-01T21:00Z"]),
            "close_time": pd.to_datetime(["2026-01-02T21:00Z"]),
            "regime": ["bullish"],
        }
    )
    expected_close = h4_table["close_time"].iloc[20]
    assert expected_close == h4_table["timestamp"].iloc[20] + pd.Timedelta(hours=4)

    signals, stats = generate_signals(d1_table, h4_table, start="2026-01-01", end="2027-01-01")
    assert list(signals["direction"]) == ["long"]
    assert signals["signal_time"].iloc[0] == expected_close
    assert stats["blocked_by_d1_regime"] == 0

    d1_table["regime"] = ["bearish"]
    signals, stats = generate_signals(d1_table, h4_table, start="2026-01-01", end="2027-01-01")
    assert signals.empty
    assert stats["blocked_by_d1_regime"] == 1


def test_bar_close_time_is_bounded_by_next_open() -> None:
    ts = pd.Series(pd.to_datetime(["2026-01-05T17:00Z", "2026-01-05T19:00Z", "2026-01-05T23:00Z"]))
    closes = bar_close_times(ts, pd.Timedelta(hours=4))
    assert list(closes) == list(pd.to_datetime(["2026-01-05T19:00Z", "2026-01-05T23:00Z", "2026-01-06T03:00Z"]))


# --------------------------------------------------------- signal mapping

def test_signal_maps_to_first_m1_at_or_after_h4_close() -> None:
    times = pd.to_datetime(["2026-01-06T11:58Z", "2026-01-06T11:59Z", "2026-01-06T12:01Z", "2026-01-06T12:02Z"])
    assert map_signal_to_m1(times, pd.Timestamp("2026-01-06T11:59Z")) == 1
    assert map_signal_to_m1(times, pd.Timestamp("2026-01-06T12:00Z")) == 2  # 12:00 bar missing
    assert map_signal_to_m1(times, pd.Timestamp("2026-01-06T12:03Z")) is None


def test_entry_uses_mapped_m1_open_not_signal_bar_close() -> None:
    signal_time = pd.Timestamp("2026-01-06T12:00:00Z")
    m1 = _m1(
        ["2026-01-06T11:59Z", "2026-01-06T12:01Z", "2026-01-06T12:02Z"],
        [1900.0, 2000.0, 2000.0],
        spread=2,
    )
    _, trades, decisions, _ = _run(_signal(signal_time), m1, atr=((signal_time - pd.Timedelta(hours=1), 2.0),))

    assert pd.Timestamp(decisions.iloc[0]["entry_bar_time"]) == pd.Timestamp("2026-01-06T12:01Z")
    assert decisions.iloc[0]["entry_delay_minutes"] == pytest.approx(1.0)
    assert trades.iloc[0]["entry_price"] == pytest.approx(2000.02)  # Ask = Bid open + 2 points


# --------------------------------------------------------- trailing stop

def test_trail_stop_only_ratchets_in_profit_direction() -> None:
    assert trail_stop("long", 1990.0, 2010.0, 2.0, 3.0) == 2004.0
    assert trail_stop("long", 2004.0, 2005.0, 2.0, 3.0) == 2004.0  # lower candidate ignored
    assert trail_stop("long", 2004.0, 2010.0, 10.0, 3.0) == 2004.0  # wider ATR never loosens
    assert trail_stop("short", 2010.0, 1990.0, 2.0, 3.0) == 1996.0
    assert trail_stop("short", 1996.0, 1995.0, 2.0, 3.0) == 1996.0
    assert trail_stop("short", 1996.0, 1990.0, 10.0, 3.0) == 1996.0


def test_trailing_stop_tightens_and_never_widens_with_atr_growth() -> None:
    m1 = _m1(
        _minutes(3),
        [2000.0, 2000.0, 2005.0],
        highs=[2000.0, 2010.0, 2006.0],
        lows=[2000.0, 2001.0, 2005.0],
    )
    atr = ((T0 - pd.Timedelta(hours=1), 2.0), (T0 + pd.Timedelta(minutes=2), 10.0))
    _, trades, _, _ = _run(_signal(), m1, atr=atr)

    row = trades.iloc[0]
    assert row["initial_sl"] == pytest.approx(1990.0)  # entry - 2 * signal ATR(5)
    assert row["status"] == "open_at_end"
    assert row["final_sl"] == pytest.approx(2004.0)  # 2010 - 3 * 2; ATR jump to 10 does not loosen it
    assert row["sl_updates"] == 2


def test_tightened_stop_is_not_retroactive_and_stop_first_wins() -> None:
    # Bar 1 makes a 2010 high (trail -> 2004) and also touches the OLD stop 1994.
    m1 = _m1(
        _minutes(3),
        [2000.0, 2000.0, 2000.0],
        highs=[2000.0, 2010.0, 2000.0],
        lows=[2000.0, 1993.0, 2000.0],
    )
    _, trades, _, _ = _run(_signal(), m1)
    row = trades.iloc[0]
    assert row["exit_reason"] == "stop"
    assert pd.Timestamp(row["exit_time"]) == T0 + pd.Timedelta(minutes=1)
    assert row["exit_price"] == pytest.approx(1994.0)


def test_stop_tightened_by_bar_is_active_only_from_next_bar() -> None:
    # Bar 1: high 2010 tightens the stop to 2004 and its low (2000) is below that, but must not stop out.
    m1 = _m1(
        _minutes(3),
        [2000.0, 2000.0, 2005.0],
        highs=[2000.0, 2010.0, 2006.0],
        lows=[2000.0, 2000.0, 2003.0],
    )
    _, trades, _, _ = _run(_signal(), m1)
    row = trades.iloc[0]
    assert row["exit_reason"] == "stop"
    assert pd.Timestamp(row["exit_time"]) == T0 + pd.Timedelta(minutes=2)
    assert row["exit_price"] == pytest.approx(2004.0)
    assert row["pnl"] == pytest.approx(4.0 * 100 * row["volume_lots"])


def test_short_trailing_stop_fills_on_ask() -> None:
    m1 = _m1(
        _minutes(3),
        [2000.0, 2000.0, 1990.0],
        highs=[2000.0, 2000.0, 1999.0],
        lows=[2000.0, 1990.0, 1989.0],
    )
    _, trades, _, _ = _run(_signal(direction="short"), m1)
    row = trades.iloc[0]
    assert row["initial_sl"] == pytest.approx(2010.0)
    # low 1990 -> trail 1996 from bar 2; ask high 1999 >= 1996 hits it, fill at max(ask open, stop).
    assert row["exit_reason"] == "stop"
    assert row["exit_price"] == pytest.approx(1996.0)


# --------------------------------------------------------------- rollover

def test_position_is_not_force_closed_at_friday_weekend_cutoff() -> None:
    # 21:30 UTC = 22:30 Skopje on Friday in January; entry is before rollover.
    times = pd.to_datetime(
        [
            "2026-01-09T20:30Z",  # Friday 21:30 Skopje: entry allowed
            "2026-01-09T21:45Z",  # Friday 22:45 Skopje: previous forced-close cutoff
            "2026-01-09T23:15Z",  # Saturday 00:15 Skopje: rollover ends
            "2026-01-10T12:00Z",  # Saturday
            "2026-01-11T12:00Z",  # Sunday
            "2026-01-12T10:00Z",  # Monday
        ]
    )
    m1 = _m1(
        times,
        [2000.0] * len(times),
        highs=[2000.5] * len(times),
        lows=[1999.5] * len(times),
    )

    _, trades, _, result = _run(_signal(times[0]), m1)
    row = trades.iloc[0]

    assert row["status"] == "open_at_end"
    assert row["exit_reason"] == "end_of_data"
    assert pd.isna(row["exit_time"])
    assert "weekend_force_closes" not in result or result["weekend_force_closes"] == 0


def test_stop_remains_active_and_can_close_position_during_rollover() -> None:
    times = pd.to_datetime(
        [
            "2026-01-06T21:40Z",  # 22:40 Skopje: entry allowed
            "2026-01-06T21:41Z",  # trail tightens from 1990 to 2004
            "2026-01-06T21:45Z",  # 22:45 Skopje: rollover begins, stop stays active
            "2026-01-06T22:00Z",
            "2026-01-06T23:15Z",  # 00:15 Skopje
        ]
    )
    m1 = _m1(
        times,
        [2000.0, 2000.0, 2000.0, 2000.0, 2001.0],
        highs=[2000.0, 2010.0, 2005.0, 2000.0, 2002.0],
        lows=[2000.0, 2000.0, 1980.0, 1950.0, 2000.5],
    )
    signal_time = times[0]
    _, trades, _, result = _run(
        _signal(signal_time), m1, atr=((signal_time - pd.Timedelta(hours=1), 2.0),)
    )

    row = trades.iloc[0]
    assert row["status"] == "closed"
    assert row["exit_reason"] == "stop"
    assert pd.Timestamp(row["exit_time"]) == times[2]
    # The bar opens below the tightened 2004 stop, so the gap-aware fill is the open.
    assert row["final_sl"] == pytest.approx(2004.0)
    assert row["exit_price"] == pytest.approx(2000.0)
    assert result["rollover_stop_suspensions"] == 0


# ----------------------------------------------------------------- sizing

def test_sizing_is_strictly_within_one_percent_including_commissions() -> None:
    free = size_position(equity=10_000, entry=2000.0, stop=1990.0, commission_rate=0.0, cfg=CFG)
    assert free["risk_budget"] == pytest.approx(100.0)
    assert free["volume"] == pytest.approx(0.10)
    assert free["risk_with_costs"] <= 100.0 + 1e-9

    costly = size_position(equity=10_000, entry=2000.0, stop=1990.0, commission_rate=7e-6, cfg=CFG)
    assert costly["volume"] == pytest.approx(0.09)  # commissions push 0.10 lots over budget
    assert costly["risk_with_costs"] <= 100.0


def test_risk_fraction_above_one_percent_is_rejected() -> None:
    with pytest.raises(ValueError):
        TrendFollowingBreakoutConfig(risk_fraction=0.015)


def test_min_lot_over_budget_skips_without_1_5_or_2_percent_fallback() -> None:
    # Stop distance 120 -> min lot risks $120 (1.2%): above 1% but inside a 1.5% fallback.
    m1 = _m1(_minutes(3), [2000.0] * 3)
    equity, trades, decisions, _ = _run(_signal(atr=60.0), m1)

    assert trades.empty
    row = decisions.iloc[0]
    assert row["decision"] == "skipped"
    assert row["reason"] == "min_lot_exceeds_1pct_risk_budget"
    assert row["risk_budget"] == pytest.approx(100.0)
    assert row["min_lot_risk"] == pytest.approx(120.0)
    assert equity["balance"].iloc[-1] == pytest.approx(10_000.0)


def test_opened_trade_risk_never_exceeds_one_percent_of_equity() -> None:
    cfg = TrendFollowingBreakoutConfig()  # real commission schedule and slippage
    m1 = _m1(_minutes(3), [2000.0] * 3, spread=13)
    _, trades, _, _ = _run(_signal(), m1, cfg=cfg)
    assert trades.iloc[0]["risk_with_costs"] <= 100.0 + 1e-9


# ------------------------------------------------------- rules and variants

def test_second_signal_is_skipped_when_single_position_limit_is_used() -> None:
    signals = pd.concat(
        [_signal(T0), _signal(T0 + pd.Timedelta(minutes=1)).assign(signal_id="s2")], ignore_index=True
    )
    _, trades, decisions, result = _run(signals, _m1(_minutes(4), [2000.0] * 4))
    assert len(trades) == 1
    assert decisions.set_index("signal_id").loc["s2", "reason"] == "position_already_open"
    assert result["max_open_positions_observed"] == 1


def test_multiple_positions_can_open_without_exceeding_four_percent_reserved_risk() -> None:
    times = _minutes(6)
    signals = pd.concat(
        [_signal(times[i]).assign(signal_id=f"s{i + 1}") for i in range(5)],
        ignore_index=True,
    )
    cfg = TrendFollowingBreakoutConfig(
        max_open_positions=4,
        max_total_open_risk=0.04,
        commission_rate_override=0.0,
        entry_slippage_price=0.0,
    )
    _, trades, decisions, result = _run(signals, _m1(times, [2000.0] * len(times)), cfg=cfg)

    assert len(trades) == 4
    assert (trades["status"] == "open_at_end").sum() == 4
    assert result["max_open_positions_observed"] == 4
    assert result["max_open_risk_amount_observed"] <= 400.0 + 1e-9
    assert result["max_open_risk_fraction_at_entry_check"] <= 0.04 + 1e-9
    assert decisions.set_index("signal_id").loc["s5", "reason"] == "max_open_positions_reached"
    assert (pd.to_numeric(trades["risk_with_costs"]) <= 100.0 + 1e-9).all()


def test_portfolio_risk_cap_rejects_new_entry_before_it_exceeds_cap() -> None:
    times = _minutes(4)
    signals = pd.concat(
        [_signal(times[i]).assign(signal_id=f"s{i + 1}") for i in range(4)],
        ignore_index=True,
    )
    cfg = TrendFollowingBreakoutConfig(
        max_open_positions=5,
        max_total_open_risk=0.025,
        commission_rate_override=0.0,
        entry_slippage_price=0.0,
    )
    _, trades, decisions, result = _run(signals, _m1(times, [2000.0] * len(times)), cfg=cfg)

    decision_by_id = decisions.set_index("signal_id")
    assert decision_by_id.loc["s1", "decision"] == "opened"
    assert decision_by_id.loc["s2", "decision"] == "opened"
    assert decision_by_id.loc["s3", "reason"] == "max_total_open_risk"
    assert decision_by_id.loc["s4", "reason"] == "max_total_open_risk"
    assert len(trades) == 2
    assert result["max_open_positions_observed"] == 2
    assert result["max_open_risk_amount_observed"] <= 200.0 + 1e-9
    assert result["max_open_risk_fraction_at_entry_check"] <= 0.025 + 1e-9
    assert result["portfolio_risk_cap_rejections"] == 2


def test_high_impact_news_blocks_new_entries_but_does_not_force_close_existing() -> None:
    event = T0 + pd.Timedelta(minutes=30)
    news = pd.DataFrame(
        [{"published_at": event, "event_at": event, "impact": "high", "currency": "USD",
          "scheduled": True, "importance_stars": 3}]
    )
    m1 = _m1(_minutes(60), [2000.0] * 60)

    # An existing position remains open through the event because news is entry-lock-only.
    _, trades, _, _ = _run(_signal(T0), m1, news=news)
    assert len(trades) == 1
    assert trades.iloc[0]["status"] == "open_at_end"
    assert trades.iloc[0]["exit_reason"] == "end_of_data"

    # New entries remain blocked in both the 15-minute pre-event and post-event windows.
    for locked_time in (
        event - pd.Timedelta(minutes=10),
        event + pd.Timedelta(minutes=10),
    ):
        locked = _signal(locked_time)
        _, locked_trades, decisions, _ = _run(locked, m1, news=news)
        assert locked_trades.empty
        assert decisions.iloc[0]["reason"] == "high_impact_news_window"


def test_opposite_d1_regime_exit_variant_vs_trailing_only() -> None:
    times = _minutes(6)
    m1 = _m1(times, [2000.0] * 6, highs=[2000.5] * 6, lows=[1999.9] * 6)
    regimes = (
        (T0 - pd.Timedelta(hours=1), "bullish"),
        (times[2], "neutral"),  # neutral is not an exit
        (times[4], "bearish"),
    )
    trailing_cfg = CFG.variant(VARIANT_TRAILING_ONLY)
    d1_cfg = CFG.variant(VARIANT_OPPOSITE_D1)

    _, base, _, _ = _run(_signal(), m1, regimes=regimes, cfg=trailing_cfg)
    _, exits, _, _ = _run(_signal(), m1, regimes=regimes, cfg=d1_cfg)

    assert base.iloc[0]["status"] == "open_at_end"
    row = exits.iloc[0]
    assert row["exit_reason"] == "opposite_d1_regime"
    assert pd.Timestamp(row["exit_time"]) == times[4]
    assert row["exit_price"] == pytest.approx(2000.0)



def test_fundamental_snapshot_score_and_alignment_are_logged_without_filtering_signal() -> None:
    signals = _signal(T0, direction="long")
    news = pd.DataFrame([{
        "published_at": T0 - pd.Timedelta(minutes=2),
        "source": "historical_macro_feed",
        "title": "Central bank signals a dovish policy stance",
        "summary": "Rate expectations ease while geopolitical risk stays elevated.",
        "event_at": pd.NaT,
        "impact": "high",
        "currency": "USD",
        "scheduled": False,
        "gold_bias": "bullish",
        "usd_bias": "bearish",
        "gold_relevance": 1.0,
        "usd_relevance": 0.8,
        "confidence": 1.0,
        "topics": ["geopolitics", "inflation", "monetary_policy"],
    }])

    enriched = attach_fundamental_context(signals, news)

    assert len(enriched) == len(signals) == 1
    row = enriched.iloc[0]
    assert bool(row["fundamental_available"])
    assert bool(row["fundamental_score_available"])
    assert row["fundamental_alignment"] == "supportive"
    assert row["fundamental_gold_bias"] == "bullish"
    assert row["fundamental_usd_bias"] == "bearish"
    assert row["fundamental_geopolitical_risk"] == "high"
    assert row["fundamental_inflation_pressure"] == "high"
    assert row["fundamental_monetary_policy_bias"] == "dovish"
    assert row["fundamental_score"] > 50.0
    assert "monetary_policy" in row["fundamental_topics"]
    assert "Central bank signals a dovish policy stance" in row["fundamental_recent_news"]
    assert row["fundamental_event_count_lookback"] == 1

    _, trades, decisions, _ = _run(enriched, _m1(_minutes(3), [2000.0] * 3), news=news)
    assert decisions.iloc[0]["fundamental_alignment"] == "supportive"
    assert trades.iloc[0]["fundamental_alignment"] == "supportive"
    assert "Rate expectations ease" in trades.iloc[0]["fundamental_recent_news"]


def test_future_news_is_not_used_in_fundamental_snapshot() -> None:
    future_news = pd.DataFrame([{
        "published_at": T0 + pd.Timedelta(minutes=1),
        "event_at": pd.NaT,
        "impact": "high",
        "currency": "USD",
        "scheduled": False,
        "gold_bias": "bullish",
        "usd_bias": "bearish",
        "gold_relevance": 1.0,
        "usd_relevance": 0.8,
        "confidence": 1.0,
        "topics": ["geopolitics"],
    }])

    enriched = attach_fundamental_context(_signal(T0, direction="long"), future_news)

    assert not bool(enriched.iloc[0]["fundamental_available"])
    assert not bool(enriched.iloc[0]["fundamental_score_available"])
    assert enriched.iloc[0]["fundamental_alignment"] == "neutral"
    assert enriched.iloc[0]["fundamental_score"] == pytest.approx(50.0)



def test_stale_news_outside_lookback_is_neutral_and_unavailable() -> None:
    old_news = pd.DataFrame([{
        "published_at": T0 - pd.Timedelta(days=5),
        "event_at": pd.NaT,
        "impact": "high",
        "currency": "USD",
        "scheduled": False,
        "gold_bias": "bearish",
        "usd_bias": "bullish",
        "gold_relevance": 1.0,
        "usd_relevance": 1.0,
        "confidence": 1.0,
        "topics": ["monetary_policy", "yields"],
    }])

    row = attach_fundamental_context(_signal(T0, direction="long"), old_news).iloc[0]

    assert not bool(row["fundamental_available"])
    assert not bool(row["fundamental_score_available"])
    assert row["fundamental_score"] == pytest.approx(50.0)
    assert row["fundamental_alignment"] == "neutral"
    assert row["fundamental_event_count_lookback"] == 0

def test_unavailable_daily_context_does_not_count_as_fundamental_evidence() -> None:
    unavailable_daily = pd.DataFrame([{
        "day": "2026-01-05",
        "availability_status": "unavailable",
        "availability_error": "upstream timeout",
        "gold_bias": "bullish",
        "usd_bias": "bearish",
        "gold_relevance": 1.0,
        "usd_relevance": 1.0,
        "confidence": 1.0,
        "topics": ["geopolitics"],
        "title": "Unavailable daily geopolitical context",
    }])

    row = attach_fundamental_context(
        _signal(T0, direction="long"),
        news_events=None,
        daily_context=unavailable_daily,
    ).iloc[0]

    assert not bool(row["fundamental_available"])
    assert not bool(row["fundamental_score_available"])
    assert row["fundamental_score"] == pytest.approx(50.0)
    assert row["fundamental_alignment"] == "neutral"
    assert row["fundamental_event_count_lookback"] == 0
    assert "geopolitics" not in row["fundamental_topics"]


def test_unrestricted_mode_ignores_news_weekend_and_rollover_entry_locks() -> None:
    rollover = pd.Timestamp("2026-01-06T21:45:00Z")  # 22:45 Skopje: rollover boundary
    saturday = pd.Timestamp("2026-01-10T12:00:00Z")
    times = [
        rollover,
        rollover + pd.Timedelta(minutes=1),
        saturday,
        saturday + pd.Timedelta(minutes=1),
        saturday + pd.Timedelta(minutes=2),
    ]
    signals = pd.concat([
        _signal(times[0]).assign(signal_id="rollover_entry"),
        _signal(times[2]).assign(signal_id="weekend_entry"),
        _signal(times[3]).assign(signal_id="news_window_entry"),
    ], ignore_index=True)
    event_time = times[3]
    news = pd.DataFrame([{
        "published_at": saturday - pd.Timedelta(minutes=2),
        "event_at": event_time,
        "impact": "high",
        "currency": "USD",
        "scheduled": True,
        "importance_stars": 3,
    }])
    cfg = TrendFollowingBreakoutConfig(
        max_open_positions=None,
        max_total_open_risk=None,
        entry_locks_enabled=False,
        commission_rate_override=0.0,
        entry_slippage_price=0.0,
    )

    _, trades, decisions, result = _run(
        signals, _m1(times, [2000.0] * len(times)), news=news, cfg=cfg
    )

    assert len(trades) == 3
    assert (decisions["decision"] == "opened").all()
    assert result["max_open_positions_observed"] == 3
    assert result["entry_locks_enabled"] is False
    assert result["max_open_positions_limit"] is None
    assert result["max_total_open_risk_limit"] is None


def test_position_risk_uses_current_balance_not_floating_equity() -> None:
    times = _minutes(3)
    signals = pd.concat([
        _signal(times[0]).assign(signal_id="s1"),
        _signal(times[1]).assign(signal_id="s2"),
    ], ignore_index=True)
    m1 = _m1(
        times,
        [2000.0, 2010.0, 2010.0],
        highs=[2000.0, 2010.0, 2010.0],
        lows=[2000.0, 2009.0, 2009.0],
    )
    cfg = TrendFollowingBreakoutConfig(
        max_open_positions=None,
        max_total_open_risk=None,
        entry_locks_enabled=False,
        commission_rate_override=0.0,
        entry_slippage_price=0.0,
    )

    _, _, decisions, _ = _run(signals, m1, cfg=cfg)

    second = decisions.set_index("signal_id").loc["s2"]
    # The first long is already marked roughly $100 in profit at the second entry,
    # but its unrealized profit must not inflate the second trade's risk budget.
    assert second["balance_before_entry"] == pytest.approx(10_000.0)
    assert second["risk_budget"] == pytest.approx(100.0)
    assert second["volume"] == pytest.approx(0.10)


# ---------------------------------------------------------------- metrics

def test_max_drawdown_pct_is_true_minimum_not_pct_at_largest_cash_drawdown() -> None:
    eq = [200.0, 150.0, 1000.0, 900.0]  # -25% / -$50 first, then -10% / -$100
    equity = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-06", periods=4, freq="1min", tz="UTC"),
            "equity": eq,
            "equity_adverse": eq,
        }
    )
    empty = pd.DataFrame(columns=["status"])
    metrics = compute_metrics(
        variant="v", signals_count=0, decisions=empty, trades=empty, equity=equity, initial_capital=100.0
    )
    assert metrics["max_drawdown_amount"] == pytest.approx(-100.0)
    assert metrics["max_drawdown_pct"] == pytest.approx(-0.25)
