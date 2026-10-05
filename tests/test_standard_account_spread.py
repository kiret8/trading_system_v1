import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from trading_system.backtesting.portfolio import (
    PortfolioBacktestConfig,
    _spread_cost,
    simulate_portfolio_backtest,
    standard_account_spread_points,
)


def _bars(times, *, highs, lows, spreads):
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(times, utc=True),
            "open": [100.0] * len(times),
            "high": highs,
            "low": lows,
            "close": [100.0] * len(times),
            "spread": spreads,
        }
    )


def test_standard_spread_is_limited_deterministic_and_timestamp_derived():
    timestamps = pd.Series(
        pd.date_range("2025-09-10T00:00:00Z", periods=300, freq="1min")
    )

    spreads = standard_account_spread_points(timestamps)

    assert set(spreads.unique()) == {12, 13, 14}
    assert spreads.tolist() == standard_account_spread_points(timestamps).tolist()
    repeated_timestamp = timestamps.iloc[[1, 1, 2, 1]].reset_index(drop=True)
    repeated_spreads = standard_account_spread_points(repeated_timestamp)
    assert repeated_spreads.iloc[0] == repeated_spreads.iloc[1] == repeated_spreads.iloc[3]


def test_standard_spread_is_stable_across_fresh_processes():
    repo_root = Path(__file__).resolve().parents[1]
    source_root = repo_root / "src"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(source_root), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    code = (
        "import pandas as pd; "
        "from trading_system.backtesting.portfolio import "
        "standard_account_spread_points; "
        "ts=pd.Series(pd.date_range('2025-09-10T00:00:00Z', periods=9, freq='1min')); "
        "print(','.join(map(str, standard_account_spread_points(ts).tolist())))"
    )

    first = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    second = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    assert first == second
    assert set(map(int, first.split(","))) == {12, 13, 14}


@pytest.mark.parametrize(
    ("points", "expected_cost"),
    [(12, 6.0), (13, 6.5), (14, 7.0)],
)
def test_standard_spread_points_convert_to_price_cost(points, expected_cost):
    assert _spread_cost(
        points,
        point=0.01,
        contract_size=100.0,
        volume_lots=1.0,
    ) == pytest.approx(expected_cost)


def test_standard_spread_portfolio_costs_are_spread_only_and_raw_data_is_preserved():
    original_bars = _bars(
        ["2025-09-10T10:00:00Z", "2025-09-10T10:01:00Z"],
        highs=[100.0, 102.5],
        lows=[100.0, 100.0],
        spreads=[0, 2290],
    )
    portfolio_bars = original_bars.copy()
    portfolio_bars["spread"] = standard_account_spread_points(
        portfolio_bars["timestamp"]
    )
    plan = pd.DataFrame(
        [
            {
                "setup_id": "standard-account",
                "strategy": "price_action",
                "direction": "bullish",
                "entry_time": pd.Timestamp("2025-09-10T10:00:00Z"),
                "entry_price": 100.0,
                "stop_price": 99.0,
                "target_price": 102.0,
                "reward_r": 2.0,
            }
        ]
    )

    _, trade_log, result = simulate_portfolio_backtest(
        plan,
        m1=portfolio_bars,
        config=PortfolioBacktestConfig(
            initial_capital=1_000,
            risk_fraction=0.01,
            max_total_open_risk=0.04,
            commission_rate_override=0.0,
            entry_slippage_price=0.02,
        ),
    )

    trade = trade_log.iloc[0]
    expected_entry_ask = (
        float(portfolio_bars["open"].iloc[0])
        + float(portfolio_bars["spread"].iloc[0]) * 0.01
        + 0.02
    )
    assert set(portfolio_bars["spread"].unique()) <= {12, 13, 14}
    assert original_bars["spread"].tolist() == [0, 2290]
    assert trade["status"] == "closed"
    assert trade["volume_lots"] > 0
    assert trade["slippage_price"] == pytest.approx(0.02)
    assert trade["spread_points"] == pytest.approx(
        float(portfolio_bars["spread"].iloc[0])
    )
    assert trade["execution_entry"] == pytest.approx(expected_entry_ask)
    assert trade["execution_sl"] == pytest.approx(
        99.0 - float(portfolio_bars["spread"].iloc[0]) * 0.01
    )
    # The quote-side prices already include spread; no separate spread debit
    # is applied to P/L.
    assert trade["costs"] == pytest.approx(0.0)
    assert result["commission_rate_override"] == 0.0
    assert result["trades_opened"] == 1
