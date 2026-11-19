from __future__ import annotations

from types import SimpleNamespace

import pandas as pd

from trading_system.live_mt5.broker_clock import BrokerClock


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


def _server_wall_msc(value: str) -> int:
    return int(pd.Timestamp(value, tz="UTC").value // 1_000_000)


def _set_server_wall_tick(mt5: FakeTickMT5, value: str) -> None:
    tick_msc = _server_wall_msc(value)
    mt5.tick.time_msc = tick_msc
    mt5.tick.time = tick_msc // 1000


def test_broker_clock_resolves_icmarkets_fallback_when_running_continuously() -> None:
    mt5 = FakeTickMT5(_server_wall_msc("2026-11-01 01:59:58"))
    monotonic = FakeMonotonic()
    clock = BrokerClock(mt5, monotonic_fn=monotonic)

    initial = clock.prime()
    assert initial.ready is False
    assert initial.reason == "waiting_for_tick_advance"

    sequence = [
        ("2026-11-01 01:59:59", 1.0, "2026-10-31T22:59:59+00:00"),
        ("2026-11-01 02:00:00", 1.0, "2026-10-31T23:00:00+00:00"),
        ("2026-11-01 02:59:59", 3599.0, "2026-10-31T23:59:59+00:00"),
        ("2026-11-01 02:00:00", 1.0, "2026-11-01T00:00:00+00:00"),
        ("2026-11-01 02:00:01", 1.0, "2026-11-01T00:00:01+00:00"),
        ("2026-11-01 03:00:00", 3599.0, "2026-11-01T01:00:00+00:00"),
    ]

    for wall_time, elapsed, expected_utc in sequence:
        _set_server_wall_tick(mt5, wall_time)
        monotonic.value += elapsed
        snapshot = clock.poll()
        assert snapshot.ready is True
        assert snapshot.fresh is True
        assert snapshot.last_tick_utc == pd.Timestamp(expected_utc)


def test_broker_clock_started_inside_fallback_hour_waits_for_observable_rollback() -> None:
    mt5 = FakeTickMT5(_server_wall_msc("2026-11-01 02:30:00"))
    monotonic = FakeMonotonic()
    clock = BrokerClock(mt5, monotonic_fn=monotonic)

    initial = clock.prime()
    assert initial.ready is False
    assert initial.reason == "ambiguous_broker_time_waiting_for_resolution"

    _set_server_wall_tick(mt5, "2026-11-01 02:31:00")
    monotonic.value += 60.0
    assert clock.poll().ready is False

    _set_server_wall_tick(mt5, "2026-11-01 02:59:59")
    monotonic.value += 1739.0
    assert clock.poll().ready is False

    _set_server_wall_tick(mt5, "2026-11-01 02:00:00")
    monotonic.value += 1.0
    resolved = clock.poll()
    assert resolved.ready is True
    assert resolved.fresh is True
    assert resolved.last_tick_utc == pd.Timestamp("2026-11-01T00:00:00+00:00")


def test_broker_clock_started_inside_second_fallback_hour_recovers_at_0300() -> None:
    mt5 = FakeTickMT5(_server_wall_msc("2026-11-01 02:30:00"))
    monotonic = FakeMonotonic()
    clock = BrokerClock(mt5, monotonic_fn=monotonic)

    initial = clock.prime()
    assert initial.ready is False
    assert initial.reason == "ambiguous_broker_time_waiting_for_resolution"

    _set_server_wall_tick(mt5, "2026-11-01 03:00:00")
    monotonic.value += 1800.0
    resolved = clock.poll()

    assert resolved.ready is True
    assert resolved.fresh is True
    assert resolved.last_tick_utc == pd.Timestamp("2026-11-01T01:00:00+00:00")


def test_broker_clock_resolves_second_hour_after_gap_spanning_dst_rollback() -> None:
    mt5 = FakeTickMT5(_server_wall_msc("2026-11-01 01:59:59"))
    monotonic = FakeMonotonic()
    clock = BrokerClock(mt5, monotonic_fn=monotonic)
    clock.prime()

    _set_server_wall_tick(mt5, "2026-11-01 02:00:00")
    monotonic.value += 3601.0
    resolved = clock.poll()

    assert resolved.ready is True
    assert resolved.fresh is True
    assert resolved.last_tick_utc == pd.Timestamp("2026-11-01T00:00:00+00:00")


def test_broker_clock_does_not_mistake_an_unrelated_fallback_hour_regression_for_dst() -> None:
    mt5 = FakeTickMT5(_server_wall_msc("2026-11-01 01:59:59"))
    monotonic = FakeMonotonic()
    clock = BrokerClock(mt5, monotonic_fn=monotonic)
    clock.prime()

    _set_server_wall_tick(mt5, "2026-11-01 02:00:00")
    monotonic.value += 1.0
    assert clock.poll().ready is True

    _set_server_wall_tick(mt5, "2026-11-01 02:00:30")
    monotonic.value += 30.0
    assert clock.poll().ready is True

    _set_server_wall_tick(mt5, "2026-11-01 02:00:29")
    monotonic.value += 1.0
    regressed = clock.poll()

    assert regressed.ready is False
    assert regressed.fresh is False
    assert regressed.reason == "broker_tick_timestamp_regressed"
