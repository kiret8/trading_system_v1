import pandas as pd
import pytest

from trading_system.analysis.ftmo import FTMOConfig, simulate_ftmo_challenge


def _m1(times, *, price=100.0):
    ts = pd.to_datetime(times, utc=True)
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": [price] * len(ts),
            "high": [price] * len(ts),
            "low": [price] * len(ts),
            "close": [price] * len(ts),
        }
    )


def test_fixed_percent_risk_uses_current_equity() -> None:
    trades = pd.DataFrame(
        {
            "trade_event_id": ["a", "b"],
            "strategy_id": ["price_action", "price_action"],
            "direction": ["long", "long"],
            "event_timestamp": pd.to_datetime(
                ["2026-01-05T01:00:00Z", "2026-01-06T01:00:00Z"]
            ),
            "exit_timestamp": pd.to_datetime(
                ["2026-01-05T01:05:00Z", "2026-01-06T01:05:00Z"]
            ),
            "entry_price": [100.0, 100.0],
            "stop_price": [90.0, 90.0],
            "net_r": [1.0, 1.0],
            "result": ["WIN", "WIN"],
            "resolution": ["targets", "targets"],
        }
    )
    m1 = _m1(
        [
            "2026-01-05T01:00:00Z",
            "2026-01-05T01:01:00Z",
            "2026-01-05T01:05:00Z",
            "2026-01-06T01:00:00Z",
            "2026-01-06T01:01:00Z",
            "2026-01-06T01:05:00Z",
        ]
    )
    equity, trade_log, result = simulate_ftmo_challenge(
        trades,
        m1=m1,
        config=FTMOConfig(min_trading_days=1),
    )
    closed = trade_log.loc[trade_log["status"] == "closed"]
    assert len(closed) == 2
    assert closed.iloc[0]["risk_amount"] == pytest.approx(500.0)
    assert closed.iloc[1]["risk_amount"] > closed.iloc[0]["risk_amount"]
    # The 2026 trade date uses the FTMO metals commission rate of 0.0007%
    # per side, so the commission-aware final balance is slightly below the
    # gross 101,002.50 expectation.
    assert result["final_balance"] == pytest.approx(101_002.359300049, abs=1e-6)


def test_max_total_open_risk_blocks_ninth_trade() -> None:
    entries = pd.date_range("2026-01-05T01:00:00Z", periods=9, freq="5min")
    exits = entries + pd.Timedelta(hours=1)
    trades = pd.DataFrame(
        {
            "trade_event_id": [f"t{i}" for i in range(9)],
            "strategy_id": ["price_action"] * 9,
            "direction": ["long"] * 9,
            "event_timestamp": entries,
            "exit_timestamp": exits,
            "entry_price": [100.0] * 9,
            "stop_price": [90.0] * 9,
            "net_r": [0.0] * 9,
            "result": ["WIN"] * 9,
            "resolution": ["end_of_data"] * 9,
        }
    )
    m1 = _m1(pd.date_range("2026-01-05T00:55:00Z", "2026-01-05T03:00:00Z", freq="1min"))
    _, trade_log, result = simulate_ftmo_challenge(
        trades,
        m1=m1,
        config=FTMOConfig(min_trading_days=1),
    )
    skipped = trade_log.loc[trade_log["status"] == "skipped_max_total_open_risk"]
    assert len(skipped) == 1
    assert result["trades_opened"] == 8


def test_daily_loss_breach_uses_floating_equity() -> None:
    trades = pd.DataFrame(
        {
            "trade_event_id": ["loss"],
            "strategy_id": ["price_action"],
            "direction": ["long"],
            "event_timestamp": pd.to_datetime(["2026-01-05T01:00:00Z"]),
            "exit_timestamp": pd.to_datetime(["2026-01-05T05:00:00Z"]),
            "entry_price": [100.0],
            "stop_price": [90.0],
            "net_r": [-1.0],
            "result": ["LOSS"],
            "resolution": ["end_of_data"],
        }
    )
    ts = pd.date_range("2026-01-05T01:00:00Z", "2026-01-05T05:00:00Z", freq="1min")
    lows = [100.0] * len(ts)
    # 0.0 would place equity exactly on the FTMO floor; FTMO describes a
    # violation as equity dropping below the limit, so use a value just beyond it.
    lows[1] = -1.0
    m1 = pd.DataFrame(
        {
            "timestamp": ts,
            "open": [100.0] * len(ts),
            "high": [100.0] * len(ts),
            "low": lows,
            "close": [100.0] * len(ts),
        }
    )
    _, _, result = simulate_ftmo_challenge(
        trades,
        m1=m1,
        config=FTMOConfig(min_trading_days=1),
    )
    assert result["status"] == "failed"
    assert result["fail_reason"] == "maximum_daily_loss"
