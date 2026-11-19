from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd

import trading_system.live_mt5.dual_strategy_runner as runner_module
from trading_system.live_mt5.runner import LiveConfig, LiveMT5Runner
from trading_system.live_mt5.broker_clock import BrokerClockSnapshot


class FakeBrokerClock:
    def __init__(self, snapshot: BrokerClockSnapshot) -> None:
        self._snapshot = snapshot

    def prime(self) -> BrokerClockSnapshot:
        return self._snapshot

    def poll(self) -> BrokerClockSnapshot:
        return self._snapshot

    @property
    def snapshot(self) -> BrokerClockSnapshot:
        return self._snapshot

    @property
    def is_fresh(self) -> bool:
        return self._snapshot.ready and self._snapshot.fresh

    def now_utc(self) -> pd.Timestamp:
        if not self._snapshot.ready or self._snapshot.now_utc is None:
            raise RuntimeError("clock not ready")
        return self._snapshot.now_utc


def _runner(tmp_path: Path) -> LiveMT5Runner:
    connection = SimpleNamespace(
        mt5=SimpleNamespace(),
        ensure=lambda: None,
        last_error=lambda: (0, "ok"),
    )
    return LiveMT5Runner(
        connection,
        LiveConfig(
            state_path=tmp_path / "state.json",
            audit_path=tmp_path / "audit.jsonl",
        ),
    )


def test_runner_now_utc_comes_from_broker_clock_not_system_clock(tmp_path: Path) -> None:
    expected = pd.Timestamp("2026-11-02T10:15:00Z")
    runner = _runner(tmp_path)
    runner._broker_clock = FakeBrokerClock(
        BrokerClockSnapshot(expected, expected, 0.0, True, True, None)
    )

    assert runner._now_utc() == expected


def test_run_once_blocks_new_entries_when_broker_clock_is_not_ready_but_keeps_position_management(
    tmp_path: Path, monkeypatch
) -> None:
    runner = _runner(tmp_path)
    snapshot = BrokerClockSnapshot(
        now_utc=None,
        last_tick_utc=None,
        tick_age_seconds=None,
        ready=False,
        fresh=False,
        reason="waiting_for_tick_advance",
    )
    monkeypatch.setattr(
        runner_module,
        "BrokerClock",
        lambda *args, **kwargs: FakeBrokerClock(snapshot),
    )
    runner._verify_demo_account = lambda: None

    calls: list[str] = []
    runner._reconcile_positions = lambda: calls.append("reconcile")
    runner._weekend_force_close = lambda _now: calls.append("weekend_close")
    runner._news_force_close = lambda _now, _events: calls.append("news_close")
    runner._manage_tfb_trailing = lambda _now: calls.append("trailing")
    runner._market_data = lambda: (_ for _ in ()).throw(AssertionError("entry scan must be blocked"))

    runner.run_once()

    assert calls == ["reconcile", "trailing"]


def test_run_once_blocks_new_entries_when_tick_is_stale_but_runs_time_based_management(
    tmp_path: Path, monkeypatch
) -> None:
    runner = _runner(tmp_path)
    now = pd.Timestamp("2026-11-06T21:50:00Z")
    snapshot = BrokerClockSnapshot(
        now_utc=now,
        last_tick_utc=now - pd.Timedelta(seconds=45),
        tick_age_seconds=45.0,
        ready=True,
        fresh=False,
        reason="tick_stale",
    )
    monkeypatch.setattr(
        runner_module,
        "BrokerClock",
        lambda *args, **kwargs: FakeBrokerClock(snapshot),
    )
    runner._verify_demo_account = lambda: None

    calls: list[str] = []
    runner._reconcile_positions = lambda: calls.append("reconcile")
    runner._weekend_force_close = lambda _now: calls.append("weekend_close")
    runner._news_force_close = lambda _now, _events: calls.append("news_close")
    runner._manage_tfb_trailing = lambda _now: calls.append("trailing")
    runner._market_data = lambda: (_ for _ in ()).throw(AssertionError("entry scan must be blocked"))
    runner.news.refresh = lambda _now: None
    runner.news.events = lambda _now: pd.DataFrame()

    runner.run_once()

    assert calls == ["reconcile", "weekend_close", "news_close", "trailing"]
