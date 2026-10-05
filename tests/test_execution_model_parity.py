from types import SimpleNamespace

import pandas as pd
import pytest

from trading_system.backtesting.portfolio import (
    PortfolioBacktestConfig,
    simulate_portfolio_backtest,
)
from trading_system.live_mt5 import runner as runner_module
from trading_system.live_mt5.execution import ExecutionResult, MT5Executor
from trading_system.live_mt5.risk import LiveRiskManager


class _MT5:
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    ORDER_FILLING_FOK = 0
    ORDER_FILLING_IOC = 1
    ORDER_FILLING_RETURN = 2
    TRADE_ACTION_DEAL = 1
    ORDER_TIME_GTC = 0
    TRADE_RETCODE_DONE = 10009

    def __init__(self, *, bid=2000.0, ask=2000.13, equity=10_000.0):
        self.tick = SimpleNamespace(bid=bid, ask=ask)
        self.equity = equity
        self.requests = []

    def account_info(self):
        return SimpleNamespace(equity=self.equity)

    def symbol_info(self, _symbol):
        return SimpleNamespace(
            point=0.01,
            digits=2,
            filling_mode=1,
            volume_min=0.01,
            volume_max=100.0,
            volume_step=0.01,
        )

    def symbol_info_tick(self, _symbol):
        return self.tick

    def positions_get(self, **_kwargs):
        return []

    def order_calc_profit(self, _side, _symbol, volume, entry, stop):
        return (stop - entry) * volume * 100.0

    def last_error(self):
        return (0, "ok")

    def order_check(self, request):
        self.requests.append(dict(request))
        return SimpleNamespace(retcode=0, comment="ok")

    def order_send(self, request):
        self.requests.append(dict(request))
        return SimpleNamespace(
            retcode=10009, order=1, deal=2, price=request["price"]
        )


def _plan(
    direction="bullish",
    *,
    entry=100.0,
    stop=99.0,
    target=102.0,
):
    return {
        "setup_id": "execution-parity",
        "strategy": "price_action",
        "direction": direction,
        "entry_time": pd.Timestamp("2026-01-05T01:00:00Z"),
        "entry_price": entry,
        "stop_price": stop,
        "target_price": target,
        "reward_r": 2.0,
    }


def _bars(*, lows, highs, spreads, opens=None):
    timestamps = pd.date_range(
        "2026-01-05T01:00:00Z", periods=len(lows), freq="1min"
    )
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": opens or [100.0] * len(lows),
            "high": highs,
            "low": lows,
            "close": [100.0] * len(lows),
            "spread": spreads,
        }
    )


@pytest.mark.parametrize(
    ("direction", "logical_entry", "logical_sl", "expected_entry", "expected_sl"),
    [
        ("bullish", 2000.0, 1990.0, 2000.13, 1989.87),
        ("bearish", 2000.0, 2010.0, 2000.0, 2010.13),
    ],
)
def test_live_risk_uses_executable_side_and_spread_adjusted_stop(
    direction,
    logical_entry,
    logical_sl,
    expected_entry,
    expected_sl,
):
    decision = LiveRiskManager(
        _MT5(),
        "XAUUSD",
        risk_fraction=0.005,
    ).decide(
        entry_price=logical_entry,
        stop_price=logical_sl,
        target_price=2020.0,
        direction=direction,
        positions=[],
    )

    assert decision.allowed
    assert decision.execution_entry_price == pytest.approx(expected_entry)
    assert decision.execution_stop_price == pytest.approx(expected_sl)
    assert decision.execution_target_price == pytest.approx(2020.0)
    assert decision.spread_points == pytest.approx(13.0)
    assert decision.risk_amount == pytest.approx(50.0)


@pytest.mark.parametrize(
    ("direction", "entry", "stop"),
    [("bullish", 100.0, 100.0), ("bearish", 100.0, 100.0)],
)
def test_live_risk_rejects_malformed_logical_stop(direction, entry, stop):
    decision = LiveRiskManager(
        _MT5(),
        "XAUUSD",
        risk_fraction=0.005,
    ).decide(
        entry_price=entry,
        stop_price=stop,
        direction=direction,
        positions=[],
    )

    assert not decision.allowed
    assert decision.reason == "invalid_logical_stop"


def test_replay_uses_m1_quote_fill_and_records_logical_execution_levels():
    bars = _bars(
        lows=[100.0, 99.5, 100.5],
        highs=[100.0, 100.5, 102.5],
        spreads=[13.0, 13.0, 13.0],
    )
    _, log, result = simulate_portfolio_backtest(
        pd.DataFrame([_plan()]),
        m1=bars,
        config=PortfolioBacktestConfig(
            initial_capital=1_000,
            risk_fraction=0.01,
            max_total_open_risk=0.04,
            point=0.01,
            commission_rate_override=0.0,
            entry_slippage_price=0.02,
        ),
    )

    trade = log.iloc[0]
    assert result["trades_opened"] == 1
    assert trade["logical_entry"] == pytest.approx(100.0)
    assert trade["execution_entry"] == pytest.approx(100.15)
    assert trade["logical_sl"] == pytest.approx(99.0)
    assert trade["execution_sl"] == pytest.approx(98.87)
    assert trade["logical_tp"] == pytest.approx(102.0)
    assert trade["execution_tp"] == pytest.approx(102.0)
    assert trade["spread_points"] == pytest.approx(13.0)
    assert trade["slippage_price"] == pytest.approx(0.02)
    assert trade["risk_before_execution"] == pytest.approx(10.0)
    assert trade["volume_lots"] == pytest.approx(0.07)
    assert trade["direction"] == "long"


def test_live_risk_and_replay_size_same_broker_facing_plan_equivalently():
    live_mt5 = _MT5(bid=100.0, ask=100.13, equity=1_000.0)
    live = LiveRiskManager(
        live_mt5,
        "XAUUSD",
        risk_fraction=0.01,
    ).decide(
        entry_price=100.0,
        stop_price=99.0,
        target_price=102.0,
        direction="bullish",
        positions=[],
    )
    _, log, _ = simulate_portfolio_backtest(
        pd.DataFrame([_plan()]),
        m1=_bars(
            lows=[100.0, 99.5],
            highs=[100.0, 102.5],
            spreads=[13.0, 13.0],
        ),
        config=PortfolioBacktestConfig(
            initial_capital=1_000,
            risk_fraction=0.01,
            max_total_open_risk=0.04,
            point=0.01,
            commission_rate_override=0.0,
            entry_slippage_price=0.0,
        ),
    )
    replay_trade = log.iloc[0]

    assert live.allowed
    assert replay_trade["execution_entry"] == pytest.approx(
        live.execution_entry_price
    )
    assert replay_trade["execution_sl"] == pytest.approx(
        live.execution_stop_price
    )
    assert replay_trade["execution_tp"] == pytest.approx(
        live.execution_target_price
    )
    assert replay_trade["volume_lots"] == pytest.approx(live.volume)
    assert replay_trade["execution_risk_amount"] == pytest.approx(
        abs(live_mt5.order_calc_profit(
            live_mt5.ORDER_TYPE_BUY,
            "XAUUSD",
            live.volume,
            live.execution_entry_price,
            live.execution_stop_price,
        ))
    )
    assert replay_trade["gross_pnl"] == pytest.approx(
        live_mt5.order_calc_profit(
            live_mt5.ORDER_TYPE_BUY,
            "XAUUSD",
            live.volume,
            live.execution_entry_price,
            live.execution_target_price,
        )
    )


def test_short_replay_uses_bid_entry_and_ask_exit_quote():
    _, log, result = simulate_portfolio_backtest(
        pd.DataFrame(
            [
                _plan(
                    direction="bearish",
                    entry=100.0,
                    stop=101.0,
                    target=98.0,
                )
            ]
        ),
        m1=_bars(
            lows=[100.0, 97.8],
            highs=[100.0, 100.5],
            spreads=[13.0, 13.0],
        ),
        config=PortfolioBacktestConfig(
            initial_capital=1_000,
            risk_fraction=0.01,
            max_total_open_risk=0.04,
            point=0.01,
            commission_rate_override=0.0,
        ),
    )

    trade = log.iloc[0]
    assert result["trades_opened"] == 1
    assert trade["direction"] == "short"
    assert trade["execution_entry"] == pytest.approx(100.0)
    assert trade["execution_sl"] == pytest.approx(101.13)
    assert trade["execution_tp"] == pytest.approx(98.0)
    assert trade["exit_price"] == pytest.approx(98.0)
    assert trade["gross_pnl"] == pytest.approx(
        (100.0 - 98.0) * 100.0 * trade["volume_lots"]
    )


def test_replay_rejects_execution_stop_inverted_by_market_gap():
    _, log, result = simulate_portfolio_backtest(
        pd.DataFrame([_plan()]),
        m1=_bars(
            lows=[98.0],
            highs=[98.2],
            spreads=[13.0],
            opens=[98.0],
        ),
        config=PortfolioBacktestConfig(
            initial_capital=1_000,
            risk_fraction=0.01,
            max_total_open_risk=0.04,
            point=0.01,
            commission_rate_override=0.0,
        ),
    )

    trade = log.iloc[0]
    assert result["trades_opened"] == 0
    assert trade["status"] == "skipped_invalid_stop"
    assert trade["reason"] == "invalid_execution_stop"
    assert trade["execution_entry"] < trade["execution_sl"]


def test_executor_submits_quote_used_for_risk_and_execution_levels():
    mt5 = _MT5()
    result = MT5Executor(
        mt5,
        symbol="XAUUSD",
        dry_run=False,
    ).market_entry(
        setup_id="same-quote",
        strategy="price_action",
        direction="bullish",
        volume=0.04,
        stop_price=1989.87,
        target_price=2020.0,
        executable_entry_price=2000.13,
    )

    assert result.success
    assert len(mt5.requests) == 2
    assert mt5.requests[-1]["price"] == pytest.approx(2000.13)
    assert mt5.requests[-1]["sl"] == pytest.approx(1989.87)
    assert mt5.requests[-1]["tp"] == pytest.approx(2020.0)


def test_live_runner_submits_risk_prices_and_audits_actual_fill(monkeypatch):
    from types import SimpleNamespace

    from trading_system.live_mt5.risk import RiskDecision

    decision = RiskDecision(
        True,
        0.04,
        40.0,
        0.04,
        "ok",
        execution_entry_price=100.13,
        execution_stop_price=98.87,
        execution_target_price=102.0,
        spread_points=13.0,
        risk_before_execution=40.0,
    )

    class Risk:
        def decide(self, **_kwargs):
            return decision

    request = {}

    class Executor:
        def market_entry(self, **kwargs):
            request.update(kwargs)
            return ExecutionResult(
                True,
                10009,
                1,
                2,
                "filled",
                SimpleNamespace(price=100.14, volume=0.03),
            )

    audit_events = []
    persisted = {}
    runner = object.__new__(runner_module.LiveMT5Runner)
    runner.config = runner_module.LiveConfig(dry_run=True)
    runner.connection = SimpleNamespace(mt5=object())
    runner.state_store = SimpleNamespace(
        state=SimpleNamespace(executed_setups=set()),
        mark_setup_executed=lambda setup_id, record: persisted.update(
            setup_id=setup_id, record=record
        ),
        save=lambda: None,
    )
    runner.audit = SimpleNamespace(
        write=lambda event, **fields: audit_events.append((event, fields))
    )
    runner.news = SimpleNamespace(
        fundamental_snapshot=lambda _now: SimpleNamespace(
            available=True,
            gold_bias="neutral",
            usd_bias="neutral",
            macro_confidence=0.0,
            macro_conflict=False,
            news_lock_active=False,
        )
    )
    runner._positions = lambda: []
    runner._executor = lambda: Executor()
    monkeypatch.setattr(
        runner_module,
        "setup_reading_allowed",
        lambda *_args, **_kwargs: (True, "allowed"),
    )
    monkeypatch.setattr(
        runner_module,
        "LiveRiskManager",
        lambda *_args, **_kwargs: Risk(),
    )

    plan = SimpleNamespace(
        setup_id="runner-execution-parity",
        strategy="price_action",
        direction="bullish",
        entry_time=pd.Timestamp("2026-01-05T01:00:00Z"),
        entry_price=100.0,
        stop_price=99.0,
        target_price=102.0,
    )
    runner._execute_plan(
        plan,
        pd.Timestamp("2026-01-05T01:05:00Z"),
        pd.DataFrame(),
    )

    assert request["volume"] == pytest.approx(0.04)
    assert request["executable_entry_price"] == pytest.approx(100.13)
    assert request["stop_price"] == pytest.approx(98.87)
    assert request["target_price"] == pytest.approx(102.0)
    order_audit = next(fields for event, fields in audit_events if event == "order_result")
    assert order_audit["requested_execution_entry"] == pytest.approx(100.13)
    assert order_audit["actual_executed_volume"] == pytest.approx(0.03)
    assert persisted["record"]["requested_volume"] == pytest.approx(0.04)
    assert persisted["record"]["actual_executed_volume"] == pytest.approx(0.03)


@pytest.mark.parametrize(
    ("direction", "entry", "stop"),
    [("bullish", 100.0, 101.0), ("bearish", 100.0, 99.0)],
)
def test_replay_records_and_rejects_malformed_logical_stop(
    direction, entry, stop
):
    _, log, result = simulate_portfolio_backtest(
        pd.DataFrame(
            [
                _plan(
                    direction,
                    entry=entry,
                    stop=stop,
                    target=102.0 if direction == "bullish" else 98.0,
                )
            ]
        ),
        m1=_bars(lows=[100.0], highs=[100.0], spreads=[13.0]),
        config=PortfolioBacktestConfig(
            initial_capital=1_000,
            risk_fraction=0.01,
            max_total_open_risk=0.04,
            commission_rate_override=0.0,
        ),
    )

    trade = log.iloc[0]
    assert result["trades_opened"] == 0
    assert trade["status"] == "skipped_invalid_stop"
    assert trade["reason"] == "invalid_logical_stop"
    assert trade["volume_lots"] == 0
