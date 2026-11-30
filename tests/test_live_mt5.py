from __future__ import annotations

from datetime import UTC
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from trading_system.fundamental.replay import setup_reading_allowed
from trading_system.live_mt5.execution import MT5Executor
from trading_system.live_mt5.features import build_live_feature_layers
from trading_system.live_mt5.market_data import MarketDataConfig, MT5MarketData
from trading_system.live_mt5.news import LiveNewsFeed
from trading_system.live_mt5.risk import LiveRiskManager
from trading_system.live_mt5.runner import (
    STRATEGY_NAMES,
    TFB_D1_HISTORY_BARS,
    LiveConfig,
    LiveMT5Runner,
)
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
    from datetime import datetime

    from trading_system.fundamental.schema import NewsEvent

    event = NewsEvent(
        event_id="ff-test",
        published_at=datetime(2026, 10, 1, 12, 30, tzinfo=UTC),
        event_at=datetime(2026, 10, 1, 12, 30, tzinfo=UTC),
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
        daily_context_path=tmp_path / "gdelt.parquet",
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
    # On the connected IC Markets terminal, raw MT5 epoch values correspond
    # to broker-server wall-clock time. Convert through the configured
    # server timezone before exposing canonical UTC to the strategy engine.
    utc = MT5MarketData.mt5_time_to_utc(
        1790852400,
        "Europe/Athens",
    )
    assert utc == pd.Timestamp("2026-10-01 08:00:00+00:00")


def test_server_epoch_series_conversion_uses_configured_server_timezone() -> None:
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
    assert STRATEGY_NAMES == {
        "price_action",
        "david_paul_reverse_divergence",
        "TrendFollowingBreakoutStrategy",
    }


def test_live_defaults_use_one_percent_risk_without_aggregate_cap() -> None:
    config = LiveConfig()
    assert config.risk_fraction == 0.01
    assert config.max_risk_fraction == 0.01
    assert config.max_total_open_risk is None
    assert MarketDataConfig().resolved_counts()["D1"] == 120
    assert TFB_D1_HISTORY_BARS >= 220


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

    def account_info(self):
        return SimpleNamespace(equity=10_000.0)

    def symbol_info(self, symbol):
        return SimpleNamespace(
            visible=True,
            digits=2,
            point=0.01,
            volume_min=0.01,
            volume_max=100.0,
            volume_step=0.01,
            filling_mode=1,
        )

    def symbol_info_tick(self, symbol):
        return SimpleNamespace(bid=2000.0, ask=2000.0)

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


def test_risk_allows_new_one_percent_trade_without_aggregate_cap() -> None:
    mt5 = FakeMT5()
    open_position = SimpleNamespace(
        sl=1900.0,
        type=mt5.POSITION_TYPE_BUY,
        price_open=2000.0,
        volume=1.0,
    )
    risk = LiveRiskManager(
        mt5,
        "XAUUSD",
        risk_fraction=0.01,
        max_total_open_risk=None,
    )
    decision = risk.decide(
        entry_price=2000.0,
        stop_price=1990.0,
        target_price=None,
        direction="bullish",
        positions=[open_position],
    )

    assert decision.allowed is True
    assert decision.risk_amount == 100.0
    assert decision.estimated_total_open_risk == 1.01
    assert decision.execution_target_price is None


def test_tfb_live_plan_uses_causal_d1_regime_and_h4_breakout() -> None:
    runner = object.__new__(LiveMT5Runner)
    runner.config = LiveConfig(risk_fraction=0.01)
    d1_times = pd.date_range(
        "2024-12-01",
        periods=260,
        freq="D",
        tz="UTC",
    )
    d1_close = pd.Series(range(1000, 1260), dtype=float)
    d1 = pd.DataFrame(
        {
            "timestamp": d1_times,
            "open": d1_close - 0.2,
            "high": d1_close + 1.0,
            "low": d1_close - 1.0,
            "close": d1_close,
        }
    )
    h4_times = pd.date_range(
        "2025-08-20",
        periods=50,
        freq="4h",
        tz="UTC",
    )
    h4_close = pd.Series(range(1300, 1350), dtype=float)
    h4 = pd.DataFrame(
        {
            "timestamp": h4_times,
            "open": h4_close - 0.2,
            "high": h4_close + 0.5,
            "low": h4_close - 0.5,
            "close": h4_close,
        }
    )
    end_at = h4_times[-1] + pd.Timedelta(hours=4)

    plans, stats = runner._new_tfb_plans(
        d1,
        h4,
        start_after=h4_times[20],
        end_at=end_at,
    )

    assert plans
    assert stats["long_signals"] > 0
    assert all(plan.strategy == "TrendFollowingBreakoutStrategy" for plan in plans)
    assert all(plan.target_price is None for plan in plans)
    assert all(
        plan.entry_price - plan.stop_price
        == pytest.approx(2.0 * plan.metadata["atr"])
        for plan in plans
    )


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


def test_execution_supports_tfb_without_fixed_take_profit() -> None:
    mt5 = FakeMT5()
    executor = MT5Executor(mt5, symbol="XAUUSD", dry_run=False)
    result = executor.market_entry(
        setup_id="tfb-setup",
        strategy="TrendFollowingBreakoutStrategy",
        direction="bullish",
        volume=0.01,
        stop_price=1990.0,
        target_price=None,
    )

    assert result.success is True
    assert mt5.requests[0]["tp"] == 0.0


def test_tfb_trailing_stop_ratchets_from_completed_m1_extremes(tmp_path: Path) -> None:
    mt5 = FakeMT5()
    timestamp = pd.Timestamp("2026-10-01T10:00:00Z")
    mt5._position = SimpleNamespace(
        ticket=123,
        symbol="XAUUSD",
        magic=332000,
        sl=100.0,
        tp=0.0,
        volume=0.01,
        type=mt5.POSITION_TYPE_BUY,
        price_open=100.0,
    )
    runner = LiveMT5Runner(
        SimpleNamespace(mt5=mt5),
        LiveConfig(
            state_path=tmp_path / "state.json",
            audit_path=tmp_path / "audit.jsonl",
            dry_run=False,
        ),
    )
    runner.state_store.register_position(
        ManagedPositionState(
            ticket=123,
            setup_id="tfb-setup",
            strategy="TrendFollowingBreakoutStrategy",
            direction="bullish",
            entry_time=timestamp.isoformat(),
            entry_price=100.0,
            volume=0.01,
            stop_price=100.0,
            target_price=0.0,
            trailing_extreme=105.0,
            last_seen_sl=100.0,
        )
    )

    runner._manage_tfb_trailing_stops(
        pd.Series(
            {
                "timestamp": timestamp,
                "high": 110.0,
                "low": 106.0,
            }
        ),
        pd.DataFrame(
            {
                "close_time": [timestamp - pd.Timedelta(hours=1)],
                "atr": [2.0],
            }
        ),
    )

    assert mt5.requests[-1]["sl"] == 104.0
    tracked = runner.state_store.state.positions["123"]
    assert tracked.stop_price == 104.0
    assert tracked.trailing_extreme == 110.0


def test_tfb_m1_empty_catchup_range_waits_for_next_cycle(tmp_path: Path) -> None:
    mt5 = FakeMT5()
    runner = LiveMT5Runner(
        SimpleNamespace(mt5=mt5),
        LiveConfig(
            state_path=tmp_path / "state.json",
            audit_path=tmp_path / "audit.jsonl",
        ),
    )
    last_processed = pd.Timestamp("2026-10-01T10:00:00Z")
    runner.state_store.state.last_processed_m1 = last_processed.isoformat()

    class EmptyRangeMarketData:
        def fetch_completed(self, timeframe: str, count: int | None = None):
            assert timeframe == "M1"
            return pd.DataFrame(
                {
                    "timestamp": pd.date_range(
                        "2026-10-01T10:05:00Z", periods=3, freq="min"
                    )
                }
            )

        def fetch_range(self, timeframe: str, start, end) -> pd.DataFrame:
            assert timeframe == "M1"
            return pd.DataFrame()

    runner._process_tfb_m1_cycle(
        EmptyRangeMarketData(),
        pd.Timestamp("2026-10-01T10:08:00Z"),
        pd.DataFrame(),
    )

    assert runner.state_store.state.last_processed_m1 == last_processed.isoformat()


def test_weekend_close_includes_tfb_managed_positions(tmp_path: Path) -> None:
    mt5 = FakeMT5()
    mt5._position = SimpleNamespace(
        ticket=321,
        symbol="XAUUSD",
        magic=332000,
        comment="TS33|TrendFol|tfb-setup",
        volume=0.01,
        sl=100.0,
        tp=0.0,
        type=mt5.POSITION_TYPE_BUY,
    )
    runner = LiveMT5Runner(
        SimpleNamespace(mt5=mt5),
        LiveConfig(
            state_path=tmp_path / "state.json",
            audit_path=tmp_path / "audit.jsonl",
        ),
    )

    class CloseRecorder:
        def __init__(self) -> None:
            self.tickets: list[int] = []

        def close_position(self, *, ticket: int):
            self.tickets.append(ticket)
            return SimpleNamespace(
                success=True,
                retcode=10009,
                comment="closed",
            )

    recorder = CloseRecorder()
    runner._executor = lambda: recorder
    runner._weekend_force_close(
        pd.Timestamp("2026-10-02 21:00:00+00:00")
    )

    assert recorder.tickets == [321]


def test_state_store_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    store = StateStore(path)
    store.state.last_processed_m5 = "2026-09-30T10:00:00+00:00"
    store.state.last_processed_m1 = "2026-09-30T10:04:00+00:00"
    store.state.last_processed_tfb_h4_close = "2026-09-30T08:00:00+00:00"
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
    assert (
        restored.state.last_processed_m1
        == "2026-09-30T10:04:00+00:00"
    )
    assert (
        restored.state.last_processed_tfb_h4_close
        == "2026-09-30T08:00:00+00:00"
    )
    assert restored.state.positions["123"].setup_id == "setup-1"
    assert (
        restored.state.executed_setups["setup-1"]["order_ticket"]
        == 456
    )
