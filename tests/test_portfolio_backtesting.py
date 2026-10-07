import pandas as pd
import pytest

from trading_system.backtesting.portfolio import (
    PortfolioBacktestConfig,
    simulate_portfolio_backtest,
)


def _bars(times, *, opens=None, highs=None, lows=None, closes=None, spreads=None):
    n = len(times)
    opens = opens or [100.0] * n
    highs = highs or opens
    lows = lows or opens
    closes = closes or opens
    spreads = spreads or [2.0] * n
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(times, utc=True),
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "spread": spreads,
        }
    )


def _plan(setup_id, entry_time, *, direction="bullish", entry=100.0, stop=99.0, target=102.0):
    return {
        "setup_id": setup_id,
        "strategy": "price_action",
        "direction": direction,
        "entry_time": pd.Timestamp(entry_time),
        "entry_price": entry,
        "stop_price": stop,
        "target_price": target,
        "reward_r": 2.0,
    }


def test_portfolio_keeps_positions_open_concurrently_and_caps_risk() -> None:
    entries = pd.date_range("2026-01-05T01:00:00Z", periods=9, freq="1min")
    exits = entries + pd.Timedelta(minutes=20)
    plans = pd.DataFrame([
        _plan(f"p{i}", entries[i])
        for i in range(9)
    ])
    bars = _bars(
        pd.date_range("2026-01-05T00:59:00Z", "2026-01-05T01:25:00Z", freq="1min")
    )
    equity, log, result = simulate_portfolio_backtest(
        plans,
        m1=bars,
        config=PortfolioBacktestConfig(
            initial_capital=100_000,
            risk_fraction=0.005,
            max_total_open_risk=0.04,
            min_trading_days=1,
        ) if False else PortfolioBacktestConfig(),
    )
    skipped = log[log["status"] == "skipped_max_total_open_risk"]
    assert len(skipped) >= 1
    assert result["trades_opened"] == 8
    assert equity["open_positions"].max() == 8


def test_execution_slippage_is_applied_without_delaying_entry() -> None:
    plans = pd.DataFrame([_plan(
        "slippage-long",
        "2026-01-05T01:00:00Z",
        entry=100.0,
        stop=99.0,
        target=102.0,
    )])
    bars = _bars(
        [
            "2026-01-05T01:00:00Z",
            "2026-01-05T01:01:00Z",
            "2026-01-05T01:02:00Z",
        ],
        opens=[100.0, 100.0, 100.0],
        highs=[100.0, 100.0, 102.5],
        lows=[100.0, 99.5, 100.5],
        closes=[100.0, 100.0, 102.0],
    )

    _, log, result = simulate_portfolio_backtest(
        plans,
        m1=bars,
        config=PortfolioBacktestConfig(entry_slippage_price=0.02),
    )
    closed = log[log["status"] == "closed"]
    assert len(closed) == 1
    row = closed.iloc[0]

    # Entry time remains the plan's entry time; only execution price changes.
    assert pd.Timestamp(row["entry_time"]) == pd.Timestamp("2026-01-05T01:00:00Z")
    assert row["strategy_entry_price"] == pytest.approx(100.00)
    assert row["execution_entry_price"] == pytest.approx(100.04)
    assert row["entry_price"] == pytest.approx(100.04)
    assert row["logical_sl"] == pytest.approx(99.00)
    assert row["execution_sl"] == pytest.approx(98.98)
    assert row["slippage_price"] == pytest.approx(0.02)
    # Entry Ask plus slippage and the outward-buffered execution stop set risk.
    assert row["volume_lots"] == pytest.approx(4.71)
    assert result["trades_opened"] == 1


def test_commission_rate_can_be_overridden_to_zero() -> None:
    plans = pd.DataFrame([_plan(
        "zero-commission",
        "2026-01-05T01:00:00Z",
        entry=100.0,
        stop=99.0,
        target=102.0,
    )])
    bars = _bars(
        ["2026-01-05T01:00:00Z", "2026-01-05T01:01:00Z"],
        highs=[100.0, 102.5],
        lows=[100.0, 100.0],
        spreads=[2.0, 2.0],
    )

    _, log, result = simulate_portfolio_backtest(
        plans,
        m1=bars,
        config=PortfolioBacktestConfig(
            initial_capital=1_000,
            risk_fraction=0.01,
            max_total_open_risk=0.04,
            commission_rate_override=0.0,
            entry_slippage_price=0.02,
        ),
    )

    closed = log[log["status"] == "closed"]
    assert result["trades_opened"] == 1
    assert len(closed) == 1
    row = closed.iloc[0]
    assert row["volume_lots"] > 0
    assert row["slippage_price"] == pytest.approx(0.02)
    assert row["costs"] == pytest.approx(0.0)


@pytest.mark.parametrize("rate", [-0.1, float("nan"), float("inf")])
def test_commission_rate_override_must_be_finite_and_non_negative(rate) -> None:
    with pytest.raises(ValueError, match="commission_rate_override"):
        simulate_portfolio_backtest(
            pd.DataFrame(),
            m1=_bars(["2026-01-05T01:00:00Z"]),
            config=PortfolioBacktestConfig(commission_rate_override=rate),
        )


def test_execution_mark_does_not_replace_strategy_entry() -> None:
    plans = pd.DataFrame([{
        **_plan(
            "execution-mark-only",
            "2026-01-05T01:00:00Z",
            entry=100.0,
            stop=99.0,
            target=102.0,
        ),
        # Informational only; it must not become the simulated entry price.
        "execution_mark_price_m1_open": 101.0,
    }])
    bars = _bars(
        [
            "2026-01-05T01:00:00Z",
            "2026-01-05T01:01:00Z",
            "2026-01-05T01:02:00Z",
        ],
        opens=[101.0, 101.0, 101.0],
        highs=[101.0, 101.0, 102.5],
        lows=[101.0, 99.5, 100.5],
        closes=[101.0, 100.5, 102.0],
    )

    _, log, result = simulate_portfolio_backtest(plans, m1=bars)
    closed = log[log["status"] == "closed"]

    assert len(closed) == 1
    row = closed.iloc[0]

    # The strategy entry remains separately recorded; execution uses the M1 Ask.
    assert row["logical_entry"] == 100.0
    assert row["entry_price"] == pytest.approx(101.02)
    assert row["volume_lots"] == pytest.approx(2.45)
    assert row["risk_amount"] == pytest.approx(500.0)
    assert row["gross_pnl"] == pytest.approx((102.0 - 101.02) * 100 * 2.45)
    assert result["trades_opened"] == 1


def test_portfolio_target_closes_position_from_m1_path() -> None:
    plans = pd.DataFrame([_plan("p1", "2026-01-05T01:00:00Z", target=102.0)])
    bars = _bars(
        [
            "2026-01-05T01:00:00Z",
            "2026-01-05T01:01:00Z",
            "2026-01-05T01:02:00Z",
        ],
        opens=[100.0, 100.0, 101.0],
        highs=[100.0, 101.0, 102.5],
        lows=[100.0, 99.5, 100.5],
        closes=[100.0, 100.5, 102.0],
    )
    _, log, result = simulate_portfolio_backtest(plans, m1=bars)
    closed = log[log["status"] == "closed"]
    assert len(closed) == 1
    assert closed.iloc[0]["resolution"] == "targets"
    assert closed.iloc[0]["pnl"] > 0
    assert result["trades_opened"] == 1


def _zero_cost_config(**kwargs):
    return PortfolioBacktestConfig(
        initial_capital=10_000.0,
        risk_fraction=0.01,
        max_total_open_risk=0.04,
        commission_rate_override=0.0,
        entry_slippage_price=0.02,
        **kwargs,
    )


def test_long_entry_candle_execution_stop_closes_at_bid_stop() -> None:
    entry_time = "2026-01-05T01:00:00Z"
    plans = pd.DataFrame([
        _plan("long-entry-stop", entry_time, entry=100, stop=99, target=110)
    ])
    bars = _bars(
        [entry_time, "2026-01-05T01:01:00Z"],
        opens=[100, 100],
        highs=[100.5, 100],
        lows=[98.5, 100],
        spreads=[2, 2],
    )

    _, log, result = simulate_portfolio_backtest(
        plans, m1=bars, config=_zero_cost_config()
    )
    row = log.loc[log["setup_id"] == "long-entry-stop"].iloc[0]

    assert row["status"] == "closed"
    assert row["resolution"] == "stop"
    assert pd.Timestamp(row["exit_time"]) == pd.Timestamp(entry_time)
    assert row["entry_price"] == pytest.approx(100.04)  # Ask open + 0.02 slippage.
    assert row["execution_sl"] == pytest.approx(98.98)
    assert row["exit_price"] == pytest.approx(98.98)  # Stop is filled on Bid.
    assert row["execution_risk_amount"] == pytest.approx(
        (100.04 - 98.98) * 100 * row["volume_lots"]
    )
    assert result["open_positions_at_end"] == 0


def test_short_entry_candle_stop_uses_ask_high_and_ask_stop_fill() -> None:
    entry_time = "2026-01-05T01:00:00Z"
    plans = pd.DataFrame([
        _plan(
            "short-entry-stop",
            entry_time,
            direction="bearish",
            entry=100,
            stop=101,
            target=90,
        )
    ])
    bars = _bars(
        [entry_time, "2026-01-05T01:01:00Z"],
        opens=[100, 100],
        highs=[101.1, 100],
        lows=[99.9, 100],
        spreads=[2, 2],
    )

    _, log, _ = simulate_portfolio_backtest(
        plans, m1=bars, config=_zero_cost_config()
    )
    row = log.loc[log["setup_id"] == "short-entry-stop"].iloc[0]

    assert row["status"] == "closed"
    assert row["resolution"] == "stop"
    assert pd.Timestamp(row["exit_time"]) == pd.Timestamp(entry_time)
    assert row["entry_price"] == pytest.approx(99.98)  # Bid open - slippage.
    assert row["execution_sl"] == pytest.approx(101.02)
    assert row["exit_price"] == pytest.approx(101.02)  # Stop is filled on Ask.


def test_entry_candle_target_uses_bid_quote_and_closes_once() -> None:
    entry_time = "2026-01-05T01:00:00Z"
    plans = pd.DataFrame([
        _plan("long-entry-target", entry_time, entry=100, stop=99, target=100.5)
    ])
    bars = _bars(
        [entry_time, "2026-01-05T01:01:00Z"],
        opens=[100, 100],
        highs=[100.6, 100],
        lows=[99.5, 100],
        spreads=[2, 2],
    )

    _, log, _ = simulate_portfolio_backtest(
        plans, m1=bars, config=_zero_cost_config()
    )
    row = log.loc[log["setup_id"] == "long-entry-target"].iloc[0]

    assert row["status"] == "closed"
    assert row["resolution"] == "targets"
    assert pd.Timestamp(row["exit_time"]) == pd.Timestamp(entry_time)
    assert row["exit_price"] == pytest.approx(100.5)
    assert len(log.loc[log["setup_id"] == "long-entry-target"]) == 1


def test_short_entry_candle_target_uses_ask_quote() -> None:
    entry_time = "2026-01-05T01:00:00Z"
    plans = pd.DataFrame([
        _plan(
            "short-entry-target",
            entry_time,
            direction="bearish",
            entry=100,
            stop=101,
            target=99.5,
        )
    ])
    bars = _bars(
        [entry_time, "2026-01-05T01:01:00Z"],
        opens=[100, 100],
        highs=[100.1, 100],
        lows=[99.4, 100],
        spreads=[2, 2],
    )

    _, log, _ = simulate_portfolio_backtest(
        plans, m1=bars, config=_zero_cost_config()
    )
    row = log.loc[log["setup_id"] == "short-entry-target"].iloc[0]

    assert row["status"] == "closed"
    assert row["resolution"] == "targets"
    assert pd.Timestamp(row["exit_time"]) == pd.Timestamp(entry_time)
    assert row["entry_price"] == pytest.approx(99.98)
    assert row["exit_price"] == pytest.approx(99.5)


def test_entry_candle_both_touch_resolves_stop_first() -> None:
    entry_time = "2026-01-05T01:00:00Z"
    plans = pd.DataFrame([
        _plan("ambiguous-entry-bar", entry_time, entry=100, stop=99, target=101)
    ])
    # M1 OHLC cannot reveal whether target or stop came first; the replay
    # deliberately resolves this same-candle ambiguity as STOP FIRST.
    bars = _bars(
        [entry_time, "2026-01-05T01:01:00Z"],
        opens=[100, 100],
        highs=[101.5, 100],
        lows=[98.5, 100],
        spreads=[2, 2],
    )

    _, log, _ = simulate_portfolio_backtest(
        plans, m1=bars, config=_zero_cost_config()
    )
    row = log.loc[log["setup_id"] == "ambiguous-entry-bar"].iloc[0]

    assert row["status"] == "closed"
    assert row["resolution"] == "stop"
    assert row["exit_price"] == pytest.approx(98.98)
    assert len(log.loc[log["setup_id"] == "ambiguous-entry-bar"]) == 1


def test_entry_open_on_execution_stop_is_not_a_post_entry_cross() -> None:
    entry_time = "2026-01-05T01:00:00Z"
    plans = pd.DataFrame([
        _plan("open-only-touch", entry_time, entry=100, stop=99, target=110)
    ])
    bars = _bars(
        [entry_time],
        opens=[98.98],
        highs=[98.98],
        lows=[98.98],
        spreads=[2],
    )

    _, log, result = simulate_portfolio_backtest(
        plans, m1=bars, config=_zero_cost_config()
    )
    row = log.loc[log["setup_id"] == "open-only-touch"].iloc[0]

    assert row["status"] == "open_at_end"
    assert result["open_positions_at_end"] == 1


def test_entry_bar_without_touch_continues_to_next_bar() -> None:
    entry_time = "2026-01-05T01:00:00Z"
    next_time = "2026-01-05T01:01:00Z"
    plans = pd.DataFrame([
        _plan("next-bar-stop", entry_time, entry=100, stop=99, target=110)
    ])
    bars = _bars(
        [entry_time, next_time, "2026-01-05T01:02:00Z"],
        opens=[100, 100, 100],
        highs=[100.5, 100.5, 100],
        lows=[99.5, 98.5, 100],
        spreads=[2, 2, 2],
    )

    _, log, _ = simulate_portfolio_backtest(
        plans, m1=bars, config=_zero_cost_config()
    )
    row = log.loc[log["setup_id"] == "next-bar-stop"].iloc[0]

    assert row["status"] == "closed"
    assert row["resolution"] == "stop"
    assert pd.Timestamp(row["exit_time"]) == pd.Timestamp(next_time)


def test_same_candle_stop_releases_risk_before_later_entries() -> None:
    entry_time = "2026-01-05T01:00:00Z"
    plans = pd.DataFrame([
        _plan("a-immediate-stop", entry_time, entry=100, stop=99, target=110),
        *[
            _plan(f"{letter}-held", entry_time, entry=100, stop=90, target=110)
            for letter in "bcdef"
        ],
    ])
    bars = _bars(
        [entry_time, "2026-01-05T01:01:00Z"],
        opens=[100, 100],
        highs=[100.5, 100],
        lows=[98.5, 100],
        spreads=[2, 2],
    )

    equity, log, result = simulate_portfolio_backtest(
        plans, m1=bars, config=_zero_cost_config()
    )

    stopped = log.loc[log["setup_id"] == "a-immediate-stop"].iloc[0]
    assert stopped["status"] == "closed"
    assert pd.Timestamp(stopped["exit_time"]) == pd.Timestamp(entry_time)
    assert result["trades_opened"] == 5
    assert result["trades_skipped_max_total_open_risk"] == 1
    assert result["open_positions_at_end"] == 4
    assert equity["open_risk_fraction"].max() == pytest.approx(0.04)
    assert log.loc[log["setup_id"] == "f-held", "status"].iloc[0] == (
        "skipped_max_total_open_risk"
    )


def test_rollover_removes_stop_until_0015() -> None:
    plans = pd.DataFrame([_plan("p1", "2026-01-05T20:40:00Z", target=150.0)])
    times = [
        "2026-01-05T21:40:00Z",
        "2026-01-05T21:41:00Z",
        "2026-01-05T22:45:00Z",
        "2026-01-05T23:15:00Z",
        "2026-01-06T00:15:00Z",
        "2026-01-06T00:16:00Z",
    ]
    # 22:45 UTC = 00:45 Skopje; the test date is wintertime UTC+1.
    # The actual rollover starts at 21:45 UTC on this date, so use an
    # entry before that and an adverse move during the locked interval.
    times = [
        "2026-01-05T20:40:00Z",
        "2026-01-05T20:41:00Z",
        "2026-01-05T21:45:00Z",
        "2026-01-05T22:15:00Z",
        "2026-01-05T23:15:00Z",
    ]
    bars = _bars(
        times,
        opens=[100.0, 100.0, 100.0, 100.0, 100.0],
        highs=[100.0, 100.0, 100.0, 100.0, 100.0],
        lows=[100.0, 100.0, 99.5, 99.5, 98.0],
        closes=[100.0, 100.0, 99.5, 99.5, 98.0],
    )
    _, log, result = simulate_portfolio_backtest(plans, m1=bars)
    assert result["trades_opened"] == 1
    closed = log[log["status"] == "closed"]
    assert len(closed) == 1
    assert closed.iloc[0]["resolution"] == "stop"
    assert pd.Timestamp(closed.iloc[0]["exit_time"]) == pd.Timestamp("2026-01-05T23:15:00Z")


def test_session_lock_blocks_2300_skopje_entry() -> None:
    plans = pd.DataFrame([_plan("p1", "2026-01-05T22:00:00Z")])  # 23:00 Skopje in winter.
    bars = _bars(["2026-01-05T22:00:00Z", "2026-01-05T22:01:00Z"])
    _, log, result = simulate_portfolio_backtest(plans, m1=bars)
    assert result["trades_opened"] == 0
    assert "p1" not in set(log.get("setup_id", pd.Series(dtype=str)).astype(str))


def test_fixed_risk_is_current_equity_percentage() -> None:
    plans = pd.DataFrame([
        _plan("p1", "2026-01-05T01:00:00Z", target=102.0),
        _plan("p2", "2026-01-06T01:00:00Z", target=102.0),
    ])
    bars = _bars(
        [
            "2026-01-05T01:00:00Z",
            "2026-01-05T01:01:00Z",
            "2026-01-05T01:02:00Z",
            "2026-01-06T01:00:00Z",
            "2026-01-06T01:01:00Z",
            "2026-01-06T01:02:00Z",
        ],
        opens=[100.0, 100.0, 101.5, 100.0, 100.0, 101.5],
        highs=[100.0, 100.0, 102.5, 100.0, 100.0, 102.5],
        lows=[100.0, 99.5, 101.0, 100.0, 99.5, 101.0],
        closes=[100.0, 100.0, 102.0, 100.0, 100.0, 102.0],
    )
    _, log, result = simulate_portfolio_backtest(plans, m1=bars)
    closed = log[log["status"] == "closed"]
    assert len(closed) == 2
    assert closed.iloc[1]["risk_amount"] > closed.iloc[0]["risk_amount"]


def test_news_t3_force_close_closes_any_position_still_open_at_cutoff() -> None:
    plans = pd.DataFrame([
        _plan("p1", "2026-01-05T20:00:00Z", target=150.0),
        _plan("p2", "2026-01-05T20:10:00Z", target=150.0),
    ])
    bars = _bars(
        [
            "2026-01-05T20:00:00Z",
            "2026-01-05T20:10:00Z",
            "2026-01-05T20:57:00Z",  # T-3 for the 21:00 event
        ],
        opens=[100.0, 100.0, 100.0],
        highs=[100.0, 100.0, 100.0],
        lows=[100.0, 100.0, 100.0],
        closes=[100.0, 100.0, 100.0],
    )
    news = pd.DataFrame([{
        "published_at": "2026-01-05T20:00:00Z",
        "event_at": "2026-01-05T21:00:00Z",
        "currency": "USD",
        "impact": "high",
        "scheduled": True,
    }])
    _, log, result = simulate_portfolio_backtest(plans, m1=bars, news_events=news)
    forced = log[(log["status"] == "closed") & (log["resolution"] == "high_impact_news_force_close_scheduled")]
    assert len(forced) == 2
    assert set(forced["setup_id"].astype(str)) == {"p1", "p2"}
    assert all(pd.Timestamp(x) == pd.Timestamp("2026-01-05T20:57:00Z") for x in forced["exit_time"])
    assert result["trades_opened"] == 2


@pytest.mark.parametrize(
    ("stop", "expected_risk_fraction"),
    [
        (90.0, 0.01),   # 1% already buys the 0.01-lot minimum.
        (89.0, 0.015),  # 1% is too small; 1.5% is the first valid tier.
        (82.0, 0.02),   # 1% and 1.5% are too small; 2% is the first valid tier.
    ],
)
def test_small_account_risk_ladder_uses_lowest_valid_tier(stop, expected_risk_fraction) -> None:
    entry_time = "2026-01-05T01:00:00Z"
    entry = 100.0
    plans = pd.DataFrame([_plan(
        f"risk-ladder-{expected_risk_fraction}",
        entry_time,
        entry=entry,
        stop=stop,
        target=200.0,
    )])
    bars = _bars(
        [entry_time, "2026-01-05T01:01:00Z"],
        opens=[entry, entry],
        highs=[entry, 200.5],
        lows=[entry, entry],
        closes=[entry, 200.0],
        spreads=[0.0, 0.0],
    )

    _, log, result = simulate_portfolio_backtest(
        plans,
        m1=bars,
        config=PortfolioBacktestConfig(
            initial_capital=1_000,
            risk_fraction=0.01,
            max_total_open_risk=0.04,
            commission_rate_override=0.0,
            entry_slippage_price=0.0,
        ),
    )

    closed = log[log["status"] == "closed"]
    assert len(closed) == 1
    row = closed.iloc[0]
    assert row["risk_fraction"] == pytest.approx(expected_risk_fraction)
    assert row["volume_lots"] == pytest.approx(0.01)
    assert row["risk_amount"] == pytest.approx(1_000 * expected_risk_fraction)
    assert result["trades_opened"] == 1


def test_small_account_risk_ladder_does_not_bypass_max_open_risk() -> None:
    plans = pd.DataFrame([
        _plan("risk-a", "2026-01-05T01:00:00Z", entry=100.0, stop=89.0, target=200.0),
        _plan("risk-b", "2026-01-05T01:01:00Z", entry=100.0, stop=89.0, target=200.0),
        _plan("risk-c", "2026-01-05T01:02:00Z", entry=100.0, stop=89.0, target=200.0),
    ])
    bars = _bars(
        [
            "2026-01-05T01:00:00Z",
            "2026-01-05T01:01:00Z",
            "2026-01-05T01:02:00Z",
            "2026-01-05T01:03:00Z",
        ],
        opens=[100.0] * 4,
        highs=[100.0] * 4,
        lows=[100.0] * 4,
        closes=[100.0] * 4,
        spreads=[0.0] * 4,
    )

    _, log, result = simulate_portfolio_backtest(
        plans,
        m1=bars,
        config=PortfolioBacktestConfig(
            initial_capital=1_000,
            risk_fraction=0.01,
            max_total_open_risk=0.04,
            commission_rate_override=0.0,
            entry_slippage_price=0.0,
        ),
    )

    opened = log[log["status"] == "open_at_end"]
    skipped = log[log["status"] == "skipped_max_total_open_risk"]
    assert len(opened) == 2
    assert all(
        float(value) == pytest.approx(0.015)
        for value in opened["risk_fraction"]
    )
    assert len(skipped) == 1
    assert result["trades_opened"] == 2
    assert result["trades_skipped_max_total_open_risk"] == 1


def test_risk_ladder_is_not_activated_for_non_1_percent_base_risk() -> None:
    plans = pd.DataFrame([_plan(
        "no-small-account-fallback",
        "2026-01-05T01:00:00Z",
        entry=100.0,
        stop=89.0,
        target=200.0,
    )])
    bars = _bars(
        ["2026-01-05T01:00:00Z", "2026-01-05T01:01:00Z"],
        opens=[100.0, 100.0],
        highs=[100.0, 100.0],
        lows=[100.0, 100.0],
        closes=[100.0, 100.0],
        spreads=[0.0, 0.0],
    )

    _, log, result = simulate_portfolio_backtest(
        plans,
        m1=bars,
        config=PortfolioBacktestConfig(
            initial_capital=1_000,
            risk_fraction=0.005,
            max_total_open_risk=0.04,
            commission_rate_override=0.0,
            entry_slippage_price=0.0,
        ),
    )

    skipped = log[log["status"] == "skipped_volume_below_min"]
    assert len(skipped) == 1
    assert result["trades_opened"] == 0
    assert result["trades_skipped"] == 1


def test_small_account_risk_ladder_skips_only_when_2_percent_still_misses_minimum_lot() -> None:
    plans = pd.DataFrame([_plan(
        "risk-ladder-skip",
        "2026-01-05T01:00:00Z",
        entry=100.0,
        stop=79.0,  # 2% risk still sizes below 0.01 lot.
        target=200.0,
    )])
    bars = _bars(
        ["2026-01-05T01:00:00Z"],
        opens=[100.0],
        highs=[100.0],
        lows=[100.0],
        closes=[100.0],
        spreads=[0.0],
    )

    _, log, result = simulate_portfolio_backtest(
        plans,
        m1=bars,
        config=PortfolioBacktestConfig(
            initial_capital=1_000,
            risk_fraction=0.01,
            max_total_open_risk=0.04,
            commission_rate_override=0.0,
            entry_slippage_price=0.0,
        ),
    )

    skipped = log[log["status"] == "skipped_volume_below_min"]
    assert len(skipped) == 1
    assert skipped.iloc[0]["risk_amount"] == pytest.approx(20.0)
    assert result["trades_opened"] == 0
    assert result["trades_skipped"] == 1
