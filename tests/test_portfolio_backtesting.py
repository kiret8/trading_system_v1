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
    # A buy fills at M1 Ask (100.02) plus adverse slippage (0.02); the
    # execution stop is one spread farther below the logical stop.
    assert row["execution_entry_price"] == pytest.approx(100.04)
    assert row["execution_sl"] == pytest.approx(98.98)
    # $500 / (1.06 * 100) = 4.7169 lots, stepped down to 4.71.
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
    # Spread is reflected in executable Ask/Bid prices, not debited again as
    # a synthetic spread cost.
    assert row["costs"] == pytest.approx(0.0)
    assert row["gross_pnl"] == pytest.approx(
        (102.0 - row["execution_entry"]) * 100.0 * row["volume_lots"]
    )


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
        # The M1 open is the historical Bid quote used to simulate a market fill.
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

    # Logical strategy entry remains unchanged; the buy executes at Ask.
    assert row["logical_entry"] == 100.0
    assert row["execution_entry"] == pytest.approx(101.02)
    assert row["volume_lots"] == pytest.approx(2.45)
    assert row["risk_amount"] == pytest.approx(500.0)
    assert row["execution_sl"] == pytest.approx(98.98)
    assert row["gross_pnl"] == pytest.approx(240.1)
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
