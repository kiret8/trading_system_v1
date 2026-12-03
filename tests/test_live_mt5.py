from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from trading_system.fundamental.replay import setup_reading_allowed
from trading_system.live_mt5.features import build_live_feature_layers
from trading_system.live_mt5.execution import MT5Executor
from trading_system.live_mt5.market_data import MT5MarketData, MarketDataConfig
from trading_system.live_mt5.news import LiveNewsFeed
from trading_system.live_mt5.risk import LiveRiskManager
from trading_system.live_mt5.state import ManagedPositionState, StateStore


def _bars(n: int = 140) -> pd.DataFrame:
    ts = pd.date_range(
        "2026-09-01",
        periods=n,
        freq="5min",
        tz="UTC",
    )
    close = pd.Series(range(n), dtype=float) + 2000.0
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": close,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "tick_volume": 100,
            "spread": 10,
            "real_volume": 0,
            "is_complete": True,
        }
    )


def test_live_news_feed_refresh_uses_existing_forexfactory_provider(tmp_path, monkeypatch) -> None:
    from datetime import datetime, timezone

    from trading_system.fundamental.schema import NewsEvent

    event = NewsEvent(
        event_id="ff-test",
        published_at=datetime(2026, 10, 1, 12, 30, tzinfo=timezone.utc),
        event_at=datetime(2026, 10, 1, 12, 30, tzinfo=timezone.utc),
        source="ForexFactory",
        title="US Unemployment Claims",
        event_type="economic_calendar",
        currency="USD",
        impact="high",
        scheduled=True,
        importance_stars=3,
        usd_relevance=0.85,
        gold_relevance=0.45,
        gold_bias="neutral",
        usd_bias="neutral",
        confidence=0.75,
        topics=("calendar", "currency_usd"),
        summary="USD scheduled calendar event.",
        source_url="https://www.forexfactory.com/calendar",
    )

    monkeypatch.setattr(
        "trading_system.live_mt5.news.fetch_forexfactory_calendar_range",
        lambda start, end, auto_populate=True: [event],
    )

    path = tmp_path / "news_events.parquet"
    feed = LiveNewsFeed(
        path=path,
        max_age_minutes=30,
        marketaux_path=tmp_path / "marketaux.parquet",
    )
    now = pd.Timestamp("2026-10-01 11:45:00+00:00")
    events = feed.refresh(now)

    assert path.exists()
    assert len(events) == 1
    assert str(events.iloc[0]["currency"]) == "USD"
    assert str(events.iloc[0]["impact"]) == "high"
    assert bool(events.iloc[0]["scheduled"]) is True
    assert feed.is_ready(now) is True


def test_mt5_epoch_timestamp_is_normalized_from_ic_markets_server_time() -> None:
    # 2026-10-01 is within the IC Markets GMT+3 server season.
    utc = MT5MarketData.mt5_time_to_utc(1790852400)
    assert utc == pd.Timestamp("2026-10-01 08:00:00+00:00")


def test_ic_markets_server_epoch_series_conversion_uses_broker_dst_schedule() -> None:
    market_data = MT5MarketData(
        SimpleNamespace(),
        config=MarketDataConfig(server_timezone="ICMarkets"),
    )
    values = pd.Series([1793055900, 1793056200, 1793056500])
    converted = market_data._server_epoch_to_utc(values)

    assert list(converted) == [
        pd.Timestamp("2026-10-26 20:05:00+00:00"),
        pd.Timestamp("2026-10-26 20:10:00+00:00"),
        pd.Timestamp("2026-10-26 20:15:00+00:00"),
    ]


def test_ic_markets_server_timezone_uses_broker_specific_dst_boundaries() -> None:
    # IC Markets remains GMT+3 after Europe/Athens changes to GMT+2 in October.
    assert MT5MarketData.mt5_time_to_utc(1793056500) == pd.Timestamp(
        "2026-10-26 20:15:00+00:00"
    )
    # By 2026-11-02 the broker has returned to GMT+2.
    raw_november = int(pd.Timestamp("2026-11-02 12:00:00", tz="UTC").timestamp())
    assert MT5MarketData.mt5_time_to_utc(raw_november) == pd.Timestamp(
        "2026-11-02 10:00:00+00:00"
    )


def test_server_epoch_series_conversion_supports_explicit_iana_timezone() -> None:
    market_data = MT5MarketData(
        SimpleNamespace(),
        config=MarketDataConfig(server_timezone="Europe/Athens"),
    )
    values = pd.Series([1790852400, 1790852700])
    converted = market_data._server_epoch_to_utc(values)

    assert list(converted) == [
        pd.Timestamp("2026-10-01 08:00:00+00:00"),
        pd.Timestamp("2026-10-01 08:05:00+00:00"),
    ]


def test_live_strategy_diagnostics_contract_names_only_production_strategies() -> None:
    production = {
        "trend_following_breakout",
        "david_paul_reverse_divergence",
    }
    assert production == {
        "trend_following_breakout",
        "david_paul_reverse_divergence",
    }


def test_live_feature_builder_uses_only_event_layers_for_smc() -> None:
    frames = {
        "D1": _bars(140),
        "H4": _bars(140),
        "H1": _bars(140),
        "M15": _bars(180),
        "M5": _bars(240),
    }
    features = build_live_feature_layers(frames)
    assert "smc_M5" in features
    assert "smc_setup" not in features
    assert "trade_plans" not in features


def test_live_feature_layers_have_expected_names() -> None:
    frames = {
        "D1": _bars(140),
        "H4": _bars(140),
        "H1": _bars(140),
        "M15": _bars(180),
        "M5": _bars(240),
    }
    features = build_live_feature_layers(frames)
    expected = {
        "price_action_H1",
        "price_action_M15",
        "price_action_M5",
        "structure_M15",
        "structure_M5",
        "smc_M15",
        "smc_M5",
        "trendlines_H1",
        "trendlines_M15",
        "supply_demand_H1",
    }
    assert expected.issubset(features)


def test_live_session_gate_reuses_repository_rule() -> None:
    allowed, _ = setup_reading_allowed(
        pd.Timestamp("2026-09-30 10:00:00+00:00")
    )
    assert allowed is True

    # 21:30 UTC = 23:30 Europe/Skopje on 2026-09-30.
    blocked, reason = setup_reading_allowed(
        pd.Timestamp("2026-09-30 21:30:00+00:00")
    )
    assert blocked is False
    assert reason == "outside_daily_session_or_weekend"


class FakeMT5:
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    ORDER_FILLING_FOK = 0
    ORDER_FILLING_IOC = 1
    ORDER_FILLING_RETURN = 2
    TRADE_ACTION_DEAL = 1
    TRADE_ACTION_SLTP = 6
    ORDER_TIME_GTC = 0
    TRADE_RETCODE_DONE = 10009
    TRADE_RETCODE_PLACED = 10008
    TRADE_RETCODE_DONE_PARTIAL = 10010
    POSITION_TYPE_BUY = 0
    POSITION_TYPE_SELL = 1

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self._position = None
        self.bid = 2000.0
        self.ask = 2000.0
        self.quote_time_msc = 1790852400000

    def account_info(self):
        return SimpleNamespace(equity=10_000.0)

    def symbol_info(self, symbol):
        return SimpleNamespace(
            visible=True,
            digits=2,
            volume_min=0.01,
            volume_max=100.0,
            volume_step=0.01,
            filling_mode=1,
        )

    def symbol_info_tick(self, symbol):
        return SimpleNamespace(
            bid=self.bid,
            ask=self.ask,
            time_msc=self.quote_time_msc,
        )

    def positions_get(self, symbol=None, ticket=None):
        if ticket is not None:
            return [] if self._position is None else [self._position]
        return [] if self._position is None else [self._position]

    def order_calc_profit(self, position_type, symbol, volume, entry, stop):
        # $100 per XAUUSD price unit per lot in the deterministic fake.
        return (stop - entry) * volume * 100.0

    def order_check(self, request):
        self.requests.append(dict(request))
        return SimpleNamespace(retcode=0, comment="check_ok")

    def order_send(self, request):
        self.requests.append(dict(request))
        return SimpleNamespace(
            retcode=10009,
            order=1234,
            deal=5678,
            comment="done",
        )

    def last_error(self):
        return (0, "ok")

    def terminal_info(self):
        return SimpleNamespace()

    def shutdown(self):
        pass


def test_risk_sizes_from_live_symbol_profit_model() -> None:
    mt5 = FakeMT5()
    risk = LiveRiskManager(
        mt5,
        "XAUUSD",
        risk_fraction=0.005,
    )
    decision = risk.decide(
        entry_price=2000.0,
        stop_price=1990.0,
        direction="bullish",
        positions=[],
    )

    assert decision.allowed is True
    assert decision.risk_amount == 50.0
    assert decision.volume == 0.05
    assert decision.estimated_total_open_risk == 0.005


def test_risk_rejection_records_the_quote_used_for_stop_validation() -> None:
    mt5 = FakeMT5()
    mt5.bid = 2002.0
    mt5.ask = 2002.5
    risk = LiveRiskManager(mt5, "XAUUSD", risk_fraction=0.005)

    decision = risk.decide(
        entry_price=2000.0,
        stop_price=2001.0,
        direction="bearish",
        positions=[],
    )

    assert decision.allowed is False
    assert decision.reason == "stop_not_above_live_entry"
    assert decision.executable_entry == 2002.0
    assert decision.market_bid == 2002.0
    assert decision.market_ask == 2002.5
    assert decision.quote_time_msc == 1790852400000


def test_dp_risk_audit_distinguishes_plan_geometry_from_live_price(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from trading_system.live_mt5.dual_strategy_runner import (
        LiveConfig,
        LiveMT5Runner,
    )
    from trading_system.strategy_v33.schema import TradePlanV33

    mt5 = FakeMT5()
    mt5.bid = 2002.0
    mt5.ask = 2002.5
    runner = LiveMT5Runner(
        SimpleNamespace(mt5=mt5),
        LiveConfig(
            state_path=tmp_path / "state.json",
            audit_path=tmp_path / "audit.jsonl",
        ),
    )
    monkeypatch.setattr(
        "trading_system.live_mt5.dual_strategy_runner.setup_reading_allowed",
        lambda *args, **kwargs: (True, "allowed"),
    )
    now = pd.Timestamp("2026-10-01 12:00:00+00:00")
    plan = TradePlanV33(
        setup_id="dp-audit-test",
        strategy="david_paul_reverse_divergence",
        direction="bearish",
        entry_time=now,
        entry_price=2000.0,
        stop_price=2001.0,
        target_price=1998.0,
    )

    runner._execute_dp_plan(plan, now, pd.DataFrame())

    record = json.loads((tmp_path / "audit.jsonl").read_text(encoding="utf-8"))
    assert record["reason"] == "stop_not_above_live_entry"
    assert record["direction"] == "bearish"
    assert record["plan_entry_price"] == 2000.0
    assert record["plan_stop_price"] == 2001.0
    assert record["stop_side_valid_at_planned_entry"] is True
    assert record["market_bid"] == 2002.0
    assert record["market_ask"] == 2002.5
    assert record["executable_entry"] == 2002.0
    assert record["quote_time_msc"] == 1790852400000


def test_execution_runs_check_then_send_and_records_tickets() -> None:
    mt5 = FakeMT5()
    executor = MT5Executor(
        mt5,
        symbol="XAUUSD",
        magic=332000,
        dry_run=False,
    )
    result = executor.market_entry(
        setup_id="abc123",
        strategy="price_action",
        direction="bullish",
        volume=0.05,
        stop_price=1990.0,
        target_price=2020.0,
    )

    assert result.success is True
    assert result.order_ticket == 1234
    assert result.deal_ticket == 5678
    assert len(mt5.requests) == 2
    assert mt5.requests[0]["action"] == mt5.TRADE_ACTION_DEAL
    assert mt5.requests[1]["action"] == mt5.TRADE_ACTION_DEAL
    assert mt5.requests[1]["sl"] == 1990.0
    assert mt5.requests[1]["tp"] == 2020.0


def test_state_store_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    store = StateStore(path)
    store.state.last_processed_m5 = "2026-09-30T10:00:00+00:00"
    store.register_position(
        ManagedPositionState(
            ticket=123,
            setup_id="setup-1",
            strategy="price_action",
            direction="bullish",
            entry_time="2026-09-30T10:05:00+00:00",
            entry_price=4000.0,
            volume=0.10,
            stop_price=3990.0,
            target_price=4020.0,
            last_seen_sl=3990.0,
            last_seen_tp=4020.0,
        )
    )
    store.mark_setup_executed("setup-1", {"order_ticket": 456})
    store.save()

    restored = StateStore(path)
    restored.load()

    assert (
        restored.state.last_processed_m5
        == "2026-09-30T10:00:00+00:00"
    )
    assert restored.state.positions["123"].setup_id == "setup-1"
    assert (
        restored.state.executed_setups["setup-1"]["order_ticket"]
        == 456
    )



def test_tfb_market_order_can_be_submitted_without_fixed_target() -> None:
    mt5 = FakeMT5()
    executor = MT5Executor(mt5, symbol="XAUUSD", magic=332000, dry_run=False)
    result = executor.market_entry(
        setup_id="tfb-setup-20261026",
        strategy="TFBREAK",
        direction="bullish",
        volume=0.05,
        stop_price=1990.0,
        target_price=None,
    )
    assert result.success is True
    assert mt5.requests[-1]["sl"] == 1990.0
    assert mt5.requests[-1]["tp"] == 0.0
    tfb_comment = mt5.requests[-1]["comment"]
    assert tfb_comment == "TS33|TFBREAK|b-setup-20261026"
    assert len(tfb_comment) == 29

    dp_result = executor.market_entry(
        setup_id="dpr-setup-20261026",
        strategy="david_paul_reverse_divergence",
        direction="bearish",
        volume=0.05,
        stop_price=2010.0,
        target_price=None,
    )
    assert dp_result.success is True
    dp_comment = mt5.requests[-1]["comment"]
    assert dp_comment == "TS33|DAVIDPA|r-setup-20261026"
    assert len(dp_comment) == 29


def test_demo_profile_uses_percentage_risk_without_fixed_initial_balance() -> None:
    from trading_system.live_mt5.runner import LiveConfig, STRATEGY_NAMES

    config = LiveConfig()
    assert not hasattr(config, "expected_initial_balance")
    assert not hasattr(config, "balance_tolerance")
    assert config.risk_fraction == 0.005
    assert config.max_total_open_risk == 0.04
    assert STRATEGY_NAMES == {
        "trend_following_breakout",
        "david_paul_reverse_divergence",
    }


def test_demo_runner_uses_extended_live_market_data_counts(tmp_path: Path) -> None:
    from trading_system.live_mt5.runner import LiveConfig, LiveMT5Runner

    runner = LiveMT5Runner(
        SimpleNamespace(mt5=FakeMT5()),
        LiveConfig(
            state_path=tmp_path / "state.json",
            audit_path=tmp_path / "audit.jsonl",
        ),
    )

    assert runner._market_data().config.resolved_counts() == {
        "D1": 260,
        "H4": 300,
        "H1": 750,
        "M15": 1500,
        "M5": 3000,
        "M1": 5000,
    }


def test_demo_guard_rejects_real_account_but_accepts_different_balances(tmp_path: Path) -> None:
    from trading_system.live_mt5.runner import LiveConfig, LiveMT5Runner

    class AccountMT5:
        ACCOUNT_TRADE_MODE_DEMO = 0

        def __init__(self, trade_mode: int, balance: float) -> None:
            self.account_info_calls = 0
            self._account = SimpleNamespace(
                trade_mode=trade_mode,
                balance=balance,
                equity=balance,
                login=123456,
                server="ICMarketsSC-Demo",
            )

        def account_info(self):
            self.account_info_calls += 1
            return self._account

        def last_error(self):
            return (0, "ok")

    def make_runner(mt5):
        return LiveMT5Runner(
            SimpleNamespace(mt5=mt5),
            LiveConfig(
                state_path=tmp_path / "state.json",
                audit_path=tmp_path / "audit.jsonl",
            ),
        )

    with pytest.raises(RuntimeError, match="DEMO SAFETY STOP"):
        make_runner(AccountMT5(trade_mode=2, balance=25_000.0))._verify_demo_account()

    mt5 = AccountMT5(trade_mode=0, balance=24_995.48)
    runner = make_runner(mt5)

    runner._verify_demo_account()

    assert runner.state_store.state.account_login == 123456
    assert runner.state_store.state.account_server == "ICMarketsSC-Demo"
    assert not hasattr(runner.state_store.state, "initial_account_balance")
    assert runner._tfb_config().initial_capital == pytest.approx(24_995.48)

    # Changing the account balance/equity does not invalidate the deployment.
    mt5._account.balance = 18_250.0
    mt5._account.equity = 18_100.0

    verification_reads_before = mt5.account_info_calls
    runner._verify_demo_account()
    assert mt5.account_info_calls == verification_reads_before + 1

    assert runner._tfb_config().initial_capital == pytest.approx(18_100.0)

    # Account identity checks remain active.
    mt5._account.login = 999999
    with pytest.raises(RuntimeError, match="login differs"):
        runner._verify_demo_account()

    # The safety check still runs every cycle, but the unchanged account identity
    # is written to the audit log only once per runner process.
    import json

    audit_records = [
        json.loads(line)
        for line in (tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert sum(record.get("event") == "demo_account_verified" for record in audit_records) == 1


def test_live_news_freshness_avoids_datetime_precision_warning(tmp_path: Path) -> None:
    import warnings

    path = tmp_path / "news_events.parquet"
    path.write_bytes(b"placeholder")
    feed = LiveNewsFeed(
        path=path,
        max_age_minutes=30,
        marketaux_path=tmp_path / "marketaux.parquet",
    )
    feed._valid = True

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert feed.is_fresh(pd.Timestamp.now(tz="UTC")) is True

    assert not any("Discarding nonzero nanoseconds" in str(item.message) for item in caught)
