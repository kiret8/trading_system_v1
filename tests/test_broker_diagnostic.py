from __future__ import annotations

from types import SimpleNamespace

import pytest

from scripts.diagnose_mt5_broker_profile import (
    _describe_gold_candidates,
    _mode_name,
)


def test_gold_symbol_diagnostic_ranks_metadata_confirmed_xau_usd_first() -> None:
    mt5 = SimpleNamespace(
        symbols_get=lambda: [
            SimpleNamespace(
                name="GOLD",
                currency_base="XAU",
                currency_profit="USD",
                description="Gold Spot",
                path="Metals\\Gold",
                visible=False,
                trade_mode=4,
            ),
            SimpleNamespace(
                name="XAUUSD.a",
                currency_base="",
                currency_profit="USD",
                description="Gold vs US Dollar",
                path="Metals",
                visible=True,
                trade_mode=4,
            ),
            SimpleNamespace(
                name="EURUSD",
                currency_base="EUR",
                currency_profit="USD",
                description="Euro vs US Dollar",
                path="Forex\\Majors",
                visible=True,
                trade_mode=4,
            ),
        ],
        last_error=lambda: (0, "ok"),
    )

    candidates = _describe_gold_candidates(mt5)

    assert [row["name"] for row in candidates] == ["GOLD", "XAUUSD.a"]
    assert candidates[0]["currency_base"] == "XAU"
    assert candidates[0]["currency_profit"] == "USD"
    assert candidates[0]["score"] > candidates[1]["score"]


def test_gold_symbol_diagnostic_returns_empty_when_no_gold_candidate_exists() -> None:
    mt5 = SimpleNamespace(
        symbols_get=lambda: [
            SimpleNamespace(
                name="EURUSD",
                currency_base="EUR",
                currency_profit="USD",
                description="Euro vs US Dollar",
                path="Forex\\Majors",
            )
        ],
        last_error=lambda: (0, "ok"),
    )

    assert _describe_gold_candidates(mt5) == []


def test_gold_symbol_diagnostic_reports_symbols_get_failure() -> None:
    mt5 = SimpleNamespace(
        symbols_get=lambda: None,
        last_error=lambda: (1001, "not connected"),
    )

    with pytest.raises(RuntimeError, match="symbols_get failed"):
        _describe_gold_candidates(mt5)


def test_account_trade_mode_diagnostic_labels_mt5_modes() -> None:
    mt5 = SimpleNamespace(
        ACCOUNT_TRADE_MODE_DEMO=0,
        ACCOUNT_TRADE_MODE_CONTEST=1,
        ACCOUNT_TRADE_MODE_REAL=2,
    )

    assert _mode_name(mt5, 0) == "DEMO"
    assert _mode_name(mt5, 1) == "CONTEST"
    assert _mode_name(mt5, 2) == "REAL"
    assert _mode_name(mt5, 99) == "UNKNOWN(99)"
