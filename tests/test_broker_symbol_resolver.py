from __future__ import annotations

from types import SimpleNamespace

import pytest

from trading_system.live_mt5.symbol_resolver import (
    GoldSymbolResolutionError,
    resolve_gold_usd_symbol,
)


class FakeMT5:
    SYMBOL_TRADE_MODE_FULL = 4
    SYMBOL_TRADE_EXECUTION_REQUEST = 0
    SYMBOL_TRADE_EXECUTION_INSTANT = 1
    SYMBOL_TRADE_EXECUTION_MARKET = 2
    SYMBOL_TRADE_EXECUTION_EXCHANGE = 3
    SYMBOL_FILLING_FOK = 1
    SYMBOL_FILLING_IOC = 2

    def __init__(self, symbols, infos):
        self._symbols = list(symbols)
        self._infos = dict(infos)
        self.selected: list[tuple[str, bool]] = []

    def symbols_get(self):
        return self._symbols

    def symbol_info(self, name):
        return self._infos.get(name)

    def symbol_select(self, name, visible):
        self.selected.append((name, visible))
        if name not in self._infos:
            return False
        self._infos[name].visible = visible
        return True

    def last_error(self):
        return (0, "ok")


def _symbol(name: str, *, base="XAU", profit="USD", description="Gold vs US Dollar"):
    return SimpleNamespace(
        name=name,
        currency_base=base,
        currency_profit=profit,
        description=description,
        path="Commodities\\Metals",
    )


def _info(*, visible=True, **overrides):
    values = {
        "visible": visible,
        "currency_base": "XAU",
        "currency_profit": "USD",
        "trade_mode": 4,
        "digits": 2,
        "point": 0.01,
        "trade_tick_size": 0.01,
        "trade_tick_value": 1.0,
        "trade_contract_size": 100.0,
        "volume_min": 0.01,
        "volume_max": 100.0,
        "volume_step": 0.01,
        "trade_exemode": 2,
        "filling_mode": 2,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_resolver_prefers_metadata_confirmed_xauusd_and_rejects_misleading_name():
    exact = _symbol("XAUUSD")
    misleading = _symbol(
        "XAUUSD-24_7",
        base="USD",
        profit="USD",
        description="Gold thematic product",
    )
    mt5 = FakeMT5(
        [misleading, exact],
        {"XAUUSD": _info(), "XAUUSD-24_7": _info()},
    )

    result = resolve_gold_usd_symbol(mt5)

    assert result.symbol == "XAUUSD"
    assert result.metadata_confirmed is True
    assert "currency_base=XAU and currency_profit=USD" in result.reasons
    assert mt5.selected == []


def test_resolver_accepts_one_metadata_confirmed_broker_alias_and_selects_it():
    alias = _symbol("GOLD#")
    mt5 = FakeMT5([alias], {"GOLD#": _info(visible=False)})

    result = resolve_gold_usd_symbol(mt5)

    assert result.symbol == "GOLD#"
    assert result.metadata_confirmed is True
    assert mt5.selected == [("GOLD#", True)]
    assert mt5.symbol_info("GOLD#").visible is True


def test_resolver_fails_closed_for_equally_ranked_gold_symbols():
    symbols = [_symbol("XAUUSD.a"), _symbol("XAUUSD.b")]
    mt5 = FakeMT5(
        symbols,
        {"XAUUSD.a": _info(), "XAUUSD.b": _info()},
    )

    with pytest.raises(GoldSymbolResolutionError, match="Ambiguous XAU/USD"):
        resolve_gold_usd_symbol(mt5)


def test_resolver_rejects_symbols_with_contradictory_currency_metadata():
    misleading = _symbol("XAUUSD-24_7", base="USD", profit="USD")
    mt5 = FakeMT5([misleading], {"XAUUSD-24_7": _info()})

    with pytest.raises(GoldSymbolResolutionError, match="No unambiguous"):
        resolve_gold_usd_symbol(mt5)


def test_resolver_requires_currency_metadata_even_for_xauusd_name():
    incomplete = _symbol("XAUUSD.a", base="", profit="USD")
    mt5 = FakeMT5([incomplete], {"XAUUSD.a": _info()})

    with pytest.raises(GoldSymbolResolutionError, match="No unambiguous"):
        resolve_gold_usd_symbol(mt5)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"trade_mode": 1}, "both Buy and Sell"),
        ({"point": 0.0}, "point must be"),
        ({"trade_tick_size": 0.0}, "trade_tick_size must be"),
        ({"trade_contract_size": 0.0}, "trade_contract_size must be"),
        ({"volume_step": 0.0}, "volume_step must be"),
        ({"volume_max": 0.001}, "volume_max is below volume_min"),
        ({"trade_exemode": 99}, "unsupported trade execution mode"),
        ({"filling_mode": 0}, "requires supported FOK or IOC"),
    ],
)
def test_resolver_rejects_invalid_or_unsupported_symbol_contract(override, message):
    symbol = _symbol("XAUUSD")
    mt5 = FakeMT5([symbol], {"XAUUSD": _info(**override)})

    with pytest.raises(GoldSymbolResolutionError, match=message):
        resolve_gold_usd_symbol(mt5)


def test_resolver_rechecks_selected_contract_currency_metadata():
    symbol = _symbol("XAUUSD")
    mt5 = FakeMT5(
        [symbol],
        {"XAUUSD": _info(currency_base="USD", currency_profit="USD")},
    )

    with pytest.raises(GoldSymbolResolutionError, match="selected symbol contract"):
        resolve_gold_usd_symbol(mt5)


def test_resolver_rejects_missing_tick_value():
    symbol = _symbol("XAUUSD")
    info = _info()
    del info.trade_tick_value
    mt5 = FakeMT5([symbol], {"XAUUSD": info})

    # Tick value is part of the diagnostic contract. Even though final sizing
    # uses order_calc_profit, missing metadata is treated as a broker profile
    # defect that must be investigated before automatic rollout.
    with pytest.raises(GoldSymbolResolutionError, match="trade_tick_value"):
        resolve_gold_usd_symbol(mt5)


def test_resolver_reports_symbols_get_failure():
    mt5 = FakeMT5([], {})
    mt5.symbols_get = lambda: None

    with pytest.raises(GoldSymbolResolutionError, match="symbols_get failed"):
        resolve_gold_usd_symbol(mt5)
