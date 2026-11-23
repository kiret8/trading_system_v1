from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any


class GoldSymbolResolutionError(RuntimeError):
    """Raised when a Gold/USD symbol cannot be selected safely."""


@dataclass(frozen=True)
class GoldSymbolResolution:
    symbol: str
    score: int
    reasons: tuple[str, ...]
    metadata_confirmed: bool


def _attr(value: Any, name: str, default: Any = None) -> Any:
    return getattr(value, name, default)


def _candidate(item: Any) -> tuple[str, int, tuple[str, ...], bool] | None:
    name = str(_attr(item, "name", "") or "").strip()
    if not name:
        return None

    base = str(_attr(item, "currency_base", "") or "").strip().upper()
    profit = str(_attr(item, "currency_profit", "") or "").strip().upper()

    # Automatic selection requires explicit XAU/USD currency metadata.
    # Names and descriptions are supporting evidence, never a substitute for
    # contract metadata. This deliberately falls back to --symbol when a
    # broker does not populate the currency fields.
    if base != "XAU" or profit != "USD":
        return None

    description = " ".join(
        str(_attr(item, "description", "") or "").casefold().split()
    )
    path = " ".join(str(_attr(item, "path", "") or "").casefold().split())
    upper_name = name.upper()

    canonical_name = bool(
        re.fullmatch(r"XAUUSD(?:[._-][A-Z0-9][A-Z0-9._-]*)?", upper_name)
    )
    gold_usd_description = (
        "gold" in description
        and ("usd" in description or "us dollar" in description or "xau" in description)
    )
    xauusd_path = "xauusd" in path.replace("/", "").replace("\\", "")

    metadata_confirmed = True
    reasons: list[str] = [
        "currency_base=XAU and currency_profit=USD"
    ]
    score = 1000
    if canonical_name:
        score += 150
        reasons.append("symbol name matches XAUUSD with optional broker suffix")
    if gold_usd_description:
        score += 40
        reasons.append("description identifies Gold against USD")
    if xauusd_path:
        score += 30
        reasons.append("symbol path contains XAUUSD")
    return name, score, tuple(reasons), metadata_confirmed


def _positive_number(info: Any, field: str, symbol: str) -> float:
    value = _attr(info, field, None)
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise GoldSymbolResolutionError(
            f"{symbol}: missing or invalid {field} in symbol contract metadata."
        ) from None
    if not math.isfinite(number) or number <= 0:
        raise GoldSymbolResolutionError(
            f"{symbol}: {field} must be a finite positive value; got {value!r}."
        )
    return number


def _validate_contract(mt5: Any, symbol: str, info: Any) -> None:
    base = str(_attr(info, "currency_base", "") or "").strip().upper()
    profit = str(_attr(info, "currency_profit", "") or "").strip().upper()
    if base != "XAU" or profit != "USD":
        raise GoldSymbolResolutionError(
            f"{symbol}: selected symbol contract does not confirm "
            f"currency_base=XAU and currency_profit=USD (got {base!r}/{profit!r})."
        )

    full_mode = int(_attr(mt5, "SYMBOL_TRADE_MODE_FULL", 4))
    trade_mode = _attr(info, "trade_mode", None)
    if trade_mode is None or int(trade_mode) != full_mode:
        raise GoldSymbolResolutionError(
            f"{symbol}: both Buy and Sell trading must be enabled "
            f"(expected SYMBOL_TRADE_MODE_FULL={full_mode}, got {trade_mode!r})."
        )

    digits = _attr(info, "digits", None)
    if digits is None or int(digits) < 0:
        raise GoldSymbolResolutionError(f"{symbol}: invalid digits metadata.")

    for field in (
        "point",
        "trade_tick_size",
        "trade_tick_value",
        "trade_contract_size",
        "volume_min",
        "volume_max",
        "volume_step",
    ):
        _positive_number(info, field, symbol)

    volume_min = float(_attr(info, "volume_min"))
    volume_max = float(_attr(info, "volume_max"))
    if volume_max < volume_min:
        raise GoldSymbolResolutionError(
            f"{symbol}: volume_max is below volume_min."
        )

    execution_mode = _attr(info, "trade_exemode", None)
    if execution_mode is None:
        raise GoldSymbolResolutionError(
            f"{symbol}: missing trade execution mode metadata."
        )
    execution_mode = int(execution_mode)

    known_execution_modes = {
        int(_attr(mt5, "SYMBOL_TRADE_EXECUTION_REQUEST", 0)),
        int(_attr(mt5, "SYMBOL_TRADE_EXECUTION_INSTANT", 1)),
        int(_attr(mt5, "SYMBOL_TRADE_EXECUTION_MARKET", 2)),
        int(_attr(mt5, "SYMBOL_TRADE_EXECUTION_EXCHANGE", 3)),
    }
    if execution_mode not in known_execution_modes:
        raise GoldSymbolResolutionError(
            f"{symbol}: unsupported trade execution mode {execution_mode}."
        )

    filling_mode = _attr(info, "filling_mode", None)
    if filling_mode is None or int(filling_mode) < 0:
        raise GoldSymbolResolutionError(
            f"{symbol}: missing or invalid filling mode metadata."
        )

    market_execution = int(_attr(mt5, "SYMBOL_TRADE_EXECUTION_MARKET", 2))
    if execution_mode == market_execution:
        supported_flags = (
            int(_attr(mt5, "SYMBOL_FILLING_FOK", 1))
            | int(_attr(mt5, "SYMBOL_FILLING_IOC", 2))
        )
        if int(filling_mode) & supported_flags == 0:
            raise GoldSymbolResolutionError(
                f"{symbol}: Market Execution requires supported FOK or IOC filling."
            )


def resolve_gold_usd_symbol(mt5: Any) -> GoldSymbolResolution:
    """Resolve and validate one unambiguous, tradable XAU/USD MT5 symbol.

    Symbols with contradictory base/profit currency metadata are rejected,
    even when their display name contains XAUUSD or Gold. Ambiguity fails
    closed and requires the operator to provide an explicit --symbol value.
    """
    symbols = mt5.symbols_get()
    if symbols is None:
        raise GoldSymbolResolutionError(
            f"MT5 symbols_get failed: {mt5.last_error()}"
        )

    candidates = [
        candidate
        for item in symbols
        if (candidate := _candidate(item)) is not None
    ]
    if not candidates:
        raise GoldSymbolResolutionError(
            "No unambiguous XAU/USD candidate was identified from MT5 symbol metadata; "
            "specify the symbol explicitly."
        )

    candidates.sort(key=lambda row: (-row[1], row[0]))
    best_score = candidates[0][1]
    best = [row for row in candidates if row[1] == best_score]
    if len(best) != 1:
        names = ", ".join(row[0] for row in best)
        raise GoldSymbolResolutionError(
            f"Ambiguous XAU/USD symbols at the highest confidence score: {names}. "
            "Specify --symbol explicitly."
        )

    name, score, reasons, metadata_confirmed = best[0]
    info = mt5.symbol_info(name)
    if info is None:
        raise GoldSymbolResolutionError(
            f"MT5 symbol_info returned no data for selected symbol {name}: {mt5.last_error()}"
        )

    if not bool(_attr(info, "visible", True)):
        if not mt5.symbol_select(name, True):
            raise GoldSymbolResolutionError(
                f"Unable to select resolved symbol {name} in Market Watch: {mt5.last_error()}"
            )
        info = mt5.symbol_info(name)
        if info is None:
            raise GoldSymbolResolutionError(
                f"Symbol info unavailable after selecting {name}: {mt5.last_error()}"
            )

    _validate_contract(mt5, name, info)
    return GoldSymbolResolution(
        symbol=name,
        score=score,
        reasons=reasons,
        metadata_confirmed=metadata_confirmed,
    )
