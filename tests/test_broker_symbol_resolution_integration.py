from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

import trading_system.live_mt5.dual_strategy_runner as runner_module
from trading_system.live_mt5.runner import LiveConfig, LiveMT5Runner
from trading_system.live_mt5.state import StateStore
from trading_system.live_mt5.symbol_resolver import GoldSymbolResolution


class EmptyMarketData:
    def fetch_completed(self, timeframe: str, count: int | None = None):
        return pd.DataFrame()


def _runner(tmp_path: Path, *, auto: bool, symbol: str = "XAUUSD") -> LiveMT5Runner:
    connection = SimpleNamespace(
        mt5=SimpleNamespace(
            positions_get=lambda: [],
            orders_get=lambda: [],
            last_error=lambda: (0, "ok"),
        ),
        ensure=lambda: None,
    )
    runner = LiveMT5Runner(
        connection,
        LiveConfig(
            symbol=symbol,
            auto_resolve_gold_symbol=auto,
            state_path=tmp_path / "state.json",
            audit_path=tmp_path / "audit.jsonl",
        ),
    )
    runner._verify_demo_account = lambda: None
    runner._prime_broker_clock = lambda: None
    runner._reconcile_positions = lambda: None
    runner._market_data = lambda: EmptyMarketData()
    return runner


def test_auto_resolution_is_opt_in_and_pins_resolved_symbol(tmp_path, monkeypatch):
    resolution = GoldSymbolResolution(
        symbol="GOLD#",
        score=1000,
        reasons=("currency_base=XAU and currency_profit=USD",),
        metadata_confirmed=True,
    )
    monkeypatch.setattr(
        runner_module,
        "resolve_gold_usd_symbol",
        lambda _mt5: resolution,
    )
    runner = _runner(tmp_path, auto=True)

    runner.start()

    assert runner.config.symbol == "GOLD#"
    assert runner.state_store.state.resolved_symbol == "GOLD#"

    restored = StateStore(tmp_path / "state.json")
    restored.load()
    assert restored.state.resolved_symbol == "GOLD#"

    audit = [
        json.loads(line)
        for line in (tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    resolved = [row for row in audit if row["event"] == "gold_symbol_resolved"]
    startup = [row for row in audit if row["event"] == "startup"]
    assert len(resolved) == 1
    assert resolved[0]["symbol"] == "GOLD#"
    assert resolved[0]["metadata_confirmed"] is True
    assert startup[-1]["symbol"] == "GOLD#"


@pytest.mark.parametrize("accessor_name", ["positions_get", "orders_get"])
def test_auto_resolution_stops_before_switching_away_from_current_symbol_with_live_exposure(
    tmp_path, monkeypatch, accessor_name
):
    monkeypatch.setattr(
        runner_module,
        "resolve_gold_usd_symbol",
        lambda _mt5: GoldSymbolResolution(
            symbol="GOLD#",
            score=1000,
            reasons=("metadata",),
            metadata_confirmed=True,
        ),
    )
    runner = _runner(tmp_path, auto=True)
    setattr(
        runner.connection.mt5,
        accessor_name,
        lambda: [SimpleNamespace(symbol="XAUUSD")],
    )

    with pytest.raises(RuntimeError, match="existing positions/orders use other symbols"):
        runner.start()


def test_auto_resolution_stops_if_broker_candidate_differs_from_pinned_symbol(
    tmp_path, monkeypatch
):
    store = StateStore(tmp_path / "state.json")
    store.state.resolved_symbol = "XAUUSD.a"
    store.save()

    monkeypatch.setattr(
        runner_module,
        "resolve_gold_usd_symbol",
        lambda _mt5: GoldSymbolResolution(
            symbol="XAUUSD.b",
            score=1150,
            reasons=("metadata",),
            metadata_confirmed=True,
        ),
    )
    runner = _runner(tmp_path, auto=True)

    with pytest.raises(RuntimeError, match="GOLD SYMBOL SAFETY STOP"):
        runner.start()


def test_explicit_symbol_cannot_silently_override_pinned_symbol(tmp_path):
    store = StateStore(tmp_path / "state.json")
    store.state.resolved_symbol = "XAUUSD.a"
    store.save()

    runner = _runner(tmp_path, auto=False, symbol="XAUUSD.b")

    with pytest.raises(RuntimeError, match="GOLD SYMBOL SAFETY STOP"):
        runner.start()


def test_existing_explicit_symbol_mode_is_unchanged_by_default(tmp_path, monkeypatch):
    def should_not_resolve(_mt5):
        raise AssertionError("automatic resolver must remain opt-in")

    monkeypatch.setattr(runner_module, "resolve_gold_usd_symbol", should_not_resolve)
    runner = _runner(tmp_path, auto=False, symbol="XAUUSD")

    runner.start()

    assert runner.config.symbol == "XAUUSD"
    assert runner.state_store.state.resolved_symbol is None
