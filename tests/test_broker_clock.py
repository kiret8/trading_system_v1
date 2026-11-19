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
    def __init__(self, time_msc: int | None) -> None:
        self.tick = (
            None
            if time_msc is None
            else SimpleNamespace(
                time_msc=time_msc,
                time=time_msc // 1000,
                bid=4000.0,
                ask=4000.1,
            )
        )

    def symbol_info_tick(self, symbol: str):
        return self.tick


def utc_converter(seconds: float) -> pd.Timestamp:
    return pd.Timestamp(pd.to_datetime(seconds, unit="s", utc=True))


def test_broker_clock_waits_for_tick_after_startup_baseline() -> None:
    base_msc = 1_800_000_000_000
    mt5 = FakeTickMT5(base_msc)
    monotonic = FakeMonotonic()

    clock = BrokerClock(
        mt5,
        timestamp_converter=utc_converter,
        monotonic_fn=monotonic,
    )

    initial = clock.prime()
    assert initial.ready is False
    assert initial.reason == "waiting_for_tick_advance"

    monotonic.value += 2.0
    unchanged = clock.poll()
    assert unchanged.ready is False

    mt5.tick.time_msc = base_msc + 2_000
    mt5.tick.time = (base_msc + 2_000) // 1000
    monotonic.value += 2.0

    synchronized = clock.poll()
    assert synchronized.ready is True
    assert synchronized.fresh is True
    assert synchronized.tick_age_seconds == 0.0
    assert synchronized.now_utc == utc_converter(
        (base_msc + 2_000) / 1000.0
    )


def test_broker_clock_advances_with_monotonic_time_without_new_tick() -> None:
    base_msc = 1_800_000_000_000
    mt5 = FakeTickMT5(base_msc)
    monotonic = FakeMonotonic()

    clock = BrokerClock(
        mt5,
        timestamp_converter=utc_converter,
        monotonic_fn=monotonic,
    )
    clock.prime()

    mt5.tick.time_msc = base_msc + 1_000
    mt5.tick.time = (base_msc + 1_000) // 1000
    monotonic.value += 1.0
    first = clock.poll()

    monotonic.value += 10.0
    second = clock.poll()

    assert second.now_utc == first.now_utc + pd.Timedelta(seconds=10)
    assert second.tick_age_seconds == 10.0
    assert second.fresh is True


def test_broker_clock_marks_tick_stale_after_configured_age() -> None:
    base_msc = 1_800_000_000_000
    mt5 = FakeTickMT5(base_msc)
    monotonic = FakeMonotonic()

    clock = BrokerClock(
        mt5,
        max_tick_age_seconds=30.0,
        timestamp_converter=utc_converter,
        monotonic_fn=monotonic,
    )
    clock.prime()

    mt5.tick.time_msc = base_msc + 1_000
    mt5.tick.time = (base_msc + 1_000) // 1000
    monotonic.value += 1.0
    clock.poll()

    monotonic.value += 31.0
    stale = clock.poll()

    assert stale.ready is True
    assert stale.fresh is False
    assert stale.reason == "tick_stale"
    assert stale.tick_age_seconds == 31.0


def test_broker_clock_resets_and_waits_after_timestamp_regression() -> None:
    base_msc = 1_800_000_000_000
    mt5 = FakeTickMT5(base_msc)
    monotonic = FakeMonotonic()

    clock = BrokerClock(
        mt5,
        timestamp_converter=utc_converter,
        monotonic_fn=monotonic,
    )
    clock.prime()

    mt5.tick.time_msc = base_msc + 1_000
    mt5.tick.time = (base_msc + 1_000) // 1000
    monotonic.value += 1.0
    assert clock.poll().ready is True

    mt5.tick.time_msc = base_msc - 1_000
    mt5.tick.time = (base_msc - 1_000) // 1000
    monotonic.value += 1.0

    regressed = clock.poll()
    assert regressed.ready is False
    assert regressed.fresh is False
    assert regressed.reason == "broker_tick_timestamp_regressed"


def test_broker_clock_handles_missing_tick_without_using_system_wall_clock() -> None:
    mt5 = FakeTickMT5(None)
    monotonic = FakeMonotonic()

    clock = BrokerClock(
        mt5,
        timestamp_converter=utc_converter,
        monotonic_fn=monotonic,
    )

    initial = clock.prime()
    assert initial.ready is False
    assert initial.reason == "tick_unavailable_at_startup"

    base_msc = 1_800_000_000_000
    mt5.tick = SimpleNamespace(
        time_msc=base_msc,
        time=base_msc // 1000,
        bid=4000.0,
        ask=4000.1,
    )

    first_tick = clock.poll()
    assert first_tick.ready is False
    assert first_tick.reason == "waiting_for_tick_advance"

    mt5.tick.time_msc = base_msc + 1_000
    mt5.tick.time = (base_msc + 1_000) // 1000
    monotonic.value += 1.0

    synchronized = clock.poll()
    assert synchronized.ready is True
    assert synchronized.fresh is True


def test_broker_clock_marks_an_unavailable_poll_not_fresh_even_when_last_tick_is_recent() -> None:
    base_msc = 1_800_000_000_000
    mt5 = FakeTickMT5(base_msc)
    monotonic = FakeMonotonic()
    clock = BrokerClock(
        mt5,
        timestamp_converter=utc_converter,
        monotonic_fn=monotonic,
    )
    clock.prime()

    mt5.tick.time_msc = base_msc + 1_000
    mt5.tick.time = (base_msc + 1_000) // 1000
    monotonic.value += 1.0
    synchronized = clock.poll()
    assert synchronized.ready is True
    assert synchronized.fresh is True

    # A temporarily missing current tick must block entries immediately rather
    # than inheriting freshness from the previous quote's age.
    mt5.tick = None
    monotonic.value += 1.0
    unavailable = clock.poll()

    assert unavailable.ready is True
    assert unavailable.fresh is False
    assert unavailable.reason == "tick_unavailable"
    assert clock.is_fresh is False
