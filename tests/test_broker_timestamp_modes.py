from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from trading_system.live_mt5.broker_clock import BrokerClock
from trading_system.live_mt5.market_data import (
    MT5MarketData,
    MarketDataConfig,
    MT5_TIMESTAMP_MODE_BROKER_WALL_CLOCK,
    MT5_TIMESTAMP_MODE_UTC_EPOCH,
    validate_timestamp_mode,
)
from trading_system.live_mt5.runner import LiveConfig, LiveMT5Runner


class FakeMonotonic:
    def __init__(self, value: float = 100.0) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value


class FakeTickMT5:
    def __init__(self, time_msc: int) -> None:
        self.tick = SimpleNamespace(
            time_msc=time_msc,
            time=time_msc // 1000,
            bid=4000.0,
            ask=4000.1,
        )

    def symbol_info_tick(self, symbol: str):
        return self.tick


def _naive_epoch(value: str) -> int:
    # Encode naive wall-clock fields without applying the test host's timezone.
    return int(pd.Timestamp(value).value // 1_000_000_000)


def test_timestamp_mode_validation_is_explicit() -> None:
    assert validate_timestamp_mode("UTC_EPOCH") == MT5_TIMESTAMP_MODE_UTC_EPOCH
    assert validate_timestamp_mode(" broker_wall_clock ") == MT5_TIMESTAMP_MODE_BROKER_WALL_CLOCK
    with pytest.raises(ValueError, match="Unknown MT5 timestamp mode"):
        validate_timestamp_mode("auto_guess")


def test_utc_epoch_mode_bypasses_broker_timezone_conversion() -> None:
    expected = pd.Timestamp("2026-11-01T02:30:00Z")
    epoch = int(expected.timestamp())

    market_data = MT5MarketData(
        SimpleNamespace(),
        config=MarketDataConfig(
            server_timezone="ICMarkets",
            timestamp_mode=MT5_TIMESTAMP_MODE_UTC_EPOCH,
        ),
    )

    assert market_data._server_epoch_to_utc([epoch])[0] == expected
    assert MT5MarketData.mt5_time_to_utc(
        epoch,
        "ICMarkets",
        MT5_TIMESTAMP_MODE_UTC_EPOCH,
    ) == expected


def test_utc_epoch_mode_is_independent_of_local_dst_ambiguity() -> None:
    expected = pd.Timestamp("2026-11-01T02:30:00Z")
    market_data = MT5MarketData(
        SimpleNamespace(),
        config=MarketDataConfig(
            server_timezone="ICMarkets",
            timestamp_mode=MT5_TIMESTAMP_MODE_UTC_EPOCH,
        ),
    )
    assert market_data._server_epoch_to_utc([int(expected.timestamp())])[0] == expected


def test_broker_wall_clock_mode_uses_the_configured_iana_timezone() -> None:
    # 12:00 server wall-clock in Athens during winter corresponds to 10:00 UTC.
    epoch = _naive_epoch("2026-01-15 12:00:00")
    market_data = MT5MarketData(
        SimpleNamespace(),
        config=MarketDataConfig(
            server_timezone="Europe/Athens",
            timestamp_mode=MT5_TIMESTAMP_MODE_BROKER_WALL_CLOCK,
        ),
    )

    assert market_data._server_epoch_to_utc([epoch])[0] == pd.Timestamp(
        "2026-01-15T10:00:00Z"
    )


def test_broker_wall_clock_mode_fails_closed_on_unresolved_iana_fall_back_time() -> None:
    # In Europe/Athens, 03:30 occurs twice when DST ends; one isolated sample
    # cannot identify which UTC instant it represents.
    epoch = _naive_epoch("2026-10-25 03:30:00")
    market_data = MT5MarketData(
        SimpleNamespace(),
        config=MarketDataConfig(
            server_timezone="Europe/Athens",
            timestamp_mode=MT5_TIMESTAMP_MODE_BROKER_WALL_CLOCK,
        ),
    )
    with pytest.raises(ValueError, match="Cannot safely normalize"):
        market_data._server_epoch_to_utc([epoch])


def test_broker_clock_utc_mode_does_not_wait_for_server_dst_fold() -> None:
    expected = pd.Timestamp("2026-11-01T02:30:00Z")
    base_msc = int(expected.value // 1_000_000)
    mt5 = FakeTickMT5(base_msc)
    monotonic = FakeMonotonic()

    clock = BrokerClock(
        mt5,
        server_timezone="ICMarkets",
        timestamp_mode=MT5_TIMESTAMP_MODE_UTC_EPOCH,
        monotonic_fn=monotonic,
    )

    initial = clock.prime()
    assert initial.ready is False
    assert initial.reason == "waiting_for_tick_advance"

    mt5.tick.time_msc = base_msc + 1_000
    mt5.tick.time = mt5.tick.time_msc // 1000
    monotonic.value += 1.0

    synchronized = clock.poll()
    assert synchronized.ready is True
    assert synchronized.fresh is True
    assert synchronized.last_tick_utc == expected + pd.Timedelta(seconds=1)


def _runner(tmp_path: Path, *, timestamp_mode: str, server_timezone: str = "ICMarkets"):
    connection = SimpleNamespace(
        mt5=SimpleNamespace(),
        ensure=lambda: None,
        last_error=lambda: (0, "ok"),
    )
    return LiveMT5Runner(
        connection,
        LiveConfig(
            mt5_timestamp_mode=timestamp_mode,
            mt5_server_timezone=server_timezone,
            state_path=tmp_path / "state.json",
            audit_path=tmp_path / "audit.jsonl",
        ),
    )


def test_live_config_propagates_timestamp_mode_to_market_data_and_clock(tmp_path: Path) -> None:
    runner = _runner(
        tmp_path,
        timestamp_mode=MT5_TIMESTAMP_MODE_UTC_EPOCH,
    )

    assert runner._market_data().config.timestamp_mode == MT5_TIMESTAMP_MODE_UTC_EPOCH
    assert runner._ensure_broker_clock().timestamp_mode == MT5_TIMESTAMP_MODE_UTC_EPOCH


def test_runner_pins_broker_time_profile_and_rejects_silent_mode_change(tmp_path: Path) -> None:
    first = _runner(
        tmp_path,
        timestamp_mode=MT5_TIMESTAMP_MODE_BROKER_WALL_CLOCK,
        server_timezone="ICMarkets",
    )
    first.state_store.load()
    first._verify_broker_time_profile()

    assert first.state_store.state.broker_timestamp_mode == MT5_TIMESTAMP_MODE_BROKER_WALL_CLOCK
    assert first.state_store.state.broker_server_timezone == "ICMarkets"

    changed = _runner(
        tmp_path,
        timestamp_mode=MT5_TIMESTAMP_MODE_UTC_EPOCH,
        server_timezone="ICMarkets",
    )
    changed.state_store.load()
    with pytest.raises(RuntimeError, match="BROKER TIME SAFETY STOP"):
        changed._verify_broker_time_profile()


def test_runner_pins_broker_timezone_and_rejects_silent_timezone_change(tmp_path: Path) -> None:
    first = _runner(
        tmp_path,
        timestamp_mode=MT5_TIMESTAMP_MODE_BROKER_WALL_CLOCK,
        server_timezone="Europe/Athens",
    )
    first.state_store.load()
    first._verify_broker_time_profile()

    changed = _runner(
        tmp_path,
        timestamp_mode=MT5_TIMESTAMP_MODE_BROKER_WALL_CLOCK,
        server_timezone="Europe/Skopje",
    )
    changed.state_store.load()
    with pytest.raises(RuntimeError, match="BROKER TIME SAFETY STOP"):
        changed._verify_broker_time_profile()


def test_live_config_rejects_unknown_timestamp_mode() -> None:
    with pytest.raises(ValueError, match="Unknown MT5 timestamp mode"):
        LiveConfig(mt5_timestamp_mode="guess_from_host_time")
