from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

from trading_system.backtesting.portfolio import (
    PortfolioBacktestConfig,
    simulate_portfolio_backtest,
)
from trading_system.fundamental.replay import (
    weekend_close_due,
)
from trading_system.live_mt5.market_data import MarketDataConfig


def _load_true_replay_module():
    path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "simulate_true_from_scratch_portfolio_backtest.py"
    )
    spec = importlib.util.spec_from_file_location("true_replay_test_module", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load replay module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _m1_bars(start: str, periods: int) -> pd.DataFrame:
    ts = pd.date_range(start, periods=periods, freq="1min", tz="UTC")
    close = pd.Series([2000.0 + i * 0.1 for i in range(periods)])
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": close,
            "high": close + 0.2,
            "low": close - 0.2,
            "close": close,
            "spread": 10,
        }
    )


def test_friday_weekend_boundary_is_after_2245_skopje() -> None:
    # 20:45 UTC = 22:45 Europe/Skopje on 2026-10-02.
    assert weekend_close_due(pd.Timestamp("2026-10-02 20:45:00+00:00")) is True
    assert weekend_close_due(pd.Timestamp("2026-10-02 20:44:00+00:00")) is False

    # Monday and Thursday are ordinary overnight days.
    assert weekend_close_due(pd.Timestamp("2026-09-28 20:45:00+00:00")) is False
    assert weekend_close_due(pd.Timestamp("2026-10-01 20:45:00+00:00")) is False


def test_portfolio_forces_weekend_close_without_carry() -> None:
    m1 = _m1_bars("2026-10-02 20:40:00+00:00", 8)
    plans = pd.DataFrame(
        [
            {
                "setup_id": "weekend-test",
                "strategy": "price_action",
                "direction": "long",
                "entry_time": pd.Timestamp("2026-10-02 20:40:00+00:00"),
                "entry_price": 2000.0,
                "stop_price": 1990.0,
                "target_price": 2020.0,
                "reward_r": 2.0,
            }
        ]
    )

    equity, trade_log, result = simulate_portfolio_backtest(
        plans,
        m1=m1,
        news_events=pd.DataFrame(),
        config=PortfolioBacktestConfig(),
    )

    assert result["open_positions_at_end"] == 0
    closed = trade_log[trade_log["status"] == "closed"]
    assert len(closed) == 1
    assert closed.iloc[0]["resolution"] == "weekend_force_close"
    assert pd.Timestamp(closed.iloc[0]["exit_time"]) == pd.Timestamp(
        "2026-10-02 20:45:00+00:00"
    )
    assert not equity.empty


def test_true_replay_uses_only_fully_closed_higher_timeframe_bars() -> None:
    # At 12:35, the 12:00 H1 candle is still forming; only through 11:00
    # can be consumed. The live M5 12:30 candle closes exactly at 12:35.
    h1 = pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2026-10-02 10:00:00",
                periods=4,
                freq="1h",
                tz="UTC",
            ),
            "open": [1.0] * 4,
            "high": [2.0] * 4,
            "low": [0.0] * 4,
            "close": [1.5] * 4,
        }
    )

    out = _load_true_replay_module()._causal_closed_window(
        h1,
        observation_time=pd.Timestamp("2026-10-02 12:35:00+00:00"),
        timeframe="H1",
        max_bars=10,
    )

    assert list(out["timestamp"]) == [
        pd.Timestamp("2026-10-02 10:00:00+00:00"),
        pd.Timestamp("2026-10-02 11:00:00+00:00"),
    ]
    assert MarketDataConfig().resolved_counts() == {
        "D1": 120,
        "H4": 300,
        "H1": 750,
        "M15": 1500,
        "M5": 3000,
    }
