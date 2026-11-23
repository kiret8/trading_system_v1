from __future__ import annotations

import argparse
from datetime import datetime, timezone
from typing import Any


def _mode_name(mt5: Any, value: Any) -> str:
    modes = {
        getattr(mt5, "ACCOUNT_TRADE_MODE_DEMO", object()): "DEMO",
        getattr(mt5, "ACCOUNT_TRADE_MODE_CONTEST", object()): "CONTEST",
        getattr(mt5, "ACCOUNT_TRADE_MODE_REAL", object()): "REAL",
    }
    return modes.get(value, f"UNKNOWN({value!r})")


def _safe_attr(value: Any, name: str, default: Any = None) -> Any:
    return getattr(value, name, default)


def _describe_gold_candidates(mt5: Any) -> list[dict[str, Any]]:
    symbols = mt5.symbols_get()
    if symbols is None:
        raise RuntimeError(f"symbols_get failed: {mt5.last_error()}")

    candidates: list[dict[str, Any]] = []
    for item in symbols:
        name = str(_safe_attr(item, "name", "") or "")
        base = str(_safe_attr(item, "currency_base", "") or "").upper()
        profit = str(_safe_attr(item, "currency_profit", "") or "").upper()
        description = str(_safe_attr(item, "description", "") or "")
        path = str(_safe_attr(item, "path", "") or "")
        text = f"{name} {description} {path}".casefold()

        score = 0
        reasons: list[str] = []
        if base == "XAU" and profit == "USD":
            score += 100
            reasons.append("currency_base=XAU and currency_profit=USD")
        if "xauusd" in name.casefold():
            score += 80
            reasons.append("name contains XAUUSD")
        if "gold" in text:
            score += 30
            reasons.append("name/description/path contains Gold")
        if profit == "USD":
            score += 5
            reasons.append("profit currency USD")

        if score >= 30:
            candidates.append(
                {
                    "name": name,
                    "score": score,
                    "reasons": reasons,
                    "currency_base": base or None,
                    "currency_profit": profit or None,
                    "description": description or None,
                    "path": path or None,
                    "visible": bool(_safe_attr(item, "visible", False)),
                    "trade_mode": _safe_attr(item, "trade_mode"),
                }
            )

    candidates.sort(key=lambda row: (-row["score"], row["name"]))
    return candidates


def _show_timestamp_comparison(
    mt5: Any,
    symbol: str,
    server_timezone: str,
) -> None:
    from trading_system.live_mt5.market_data import MT5MarketData

    now = datetime.now(timezone.utc)
    print("\n[TIMESTAMP DIAGNOSTIC]")
    print(f"Host UTC at capture (verify clock sync separately): {now.isoformat()}")
    print(f"Host local timezone: {datetime.now().astimezone().tzinfo}")
    print(f"Wall-clock conversion profile under inspection: {server_timezone}")

    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        print(f"Tick unavailable for {symbol}: {mt5.last_error()}")
    else:
        time_msc = int(_safe_attr(tick, "time_msc", 0) or 0)
        time_seconds = int(_safe_attr(tick, "time", 0) or 0)
        raw_utc = (
            datetime.fromtimestamp(time_msc / 1000.0, tz=timezone.utc)
            if time_msc > 0
            else datetime.fromtimestamp(time_seconds, tz=timezone.utc)
        )
        age = (now - raw_utc).total_seconds()
        print(f"Raw tick epoch interpreted as UTC: {raw_utc.isoformat()}")
        print(f"Tick age if API timestamp is UTC: {age:.1f} seconds")
        try:
            wall_clock_utc = MT5MarketData.mt5_time_to_utc(
                time_seconds,
                server_timezone,
                timestamp_mode="broker_wall_clock",
            )
            wall_clock_age = (now - wall_clock_utc.to_pydatetime()).total_seconds()
            print(
                f"Broker wall-clock conversion ({server_timezone}): "
                f"{wall_clock_utc.isoformat()}"
            )
            print(
                "Tick age after broker wall-clock conversion: "
                f"{wall_clock_age:.1f} seconds"
            )
        except Exception as exc:
            print(f"Broker wall-clock conversion raised: {type(exc).__name__}: {exc}")

    timeframe = getattr(mt5, "TIMEFRAME_M5", None)
    if timeframe is None:
        print("M5 timeframe constant is unavailable.")
        return
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, 3)
    if rates is None:
        print(f"M5 bars unavailable for {symbol}: {mt5.last_error()}")
        return
    if len(rates) == 0:
        print("No M5 bars returned.")
        return

    print("\nLast M5 bar opens:")
    for row in rates[-3:]:
        epoch = int(row["time"])
        raw_utc = datetime.fromtimestamp(epoch, tz=timezone.utc)
        age = (now - raw_utc).total_seconds()
        try:
            wall_clock_utc = MT5MarketData.mt5_time_to_utc(
                epoch,
                server_timezone,
                timestamp_mode="broker_wall_clock",
            )
            wall_clock_text = wall_clock_utc.isoformat()
        except Exception as exc:
            wall_clock_text = f"conversion error: {type(exc).__name__}: {exc}"
        print(
            f"epoch={epoch} | utc_epoch={raw_utc.isoformat()} "
            f"| age_if_UTC={age:.1f}s | wall_clock[{server_timezone}]={wall_clock_text}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only MT5 broker/symbol/timestamp diagnostic. "
            "Does not submit orders or change account settings."
        )
    )
    parser.add_argument(
        "--mt5-path",
        default=None,
        help="Optional path to the already-installed terminal64.exe.",
    )
    parser.add_argument(
        "--symbol",
        default="XAUUSD",
        help="Exact currently used Gold symbol in the logged-in terminal.",
    )
    parser.add_argument(
        "--server-timezone",
        default="ICMarkets",
        help=(
            "IANA broker timezone to inspect for wall-clock conversion, "
            "or the special ICMarkets profile."
        ),
    )
    args = parser.parse_args()

    try:
        import MetaTrader5 as mt5
    except ImportError:
        parser.error("MetaTrader5 package is not installed in this Python environment.")

    initialize_args: dict[str, Any] = {}
    if args.mt5_path:
        initialize_args["path"] = args.mt5_path

    if not mt5.initialize(**initialize_args):
        print(f"ERROR: MT5 initialize failed: {mt5.last_error()}")
        return 2

    try:
        terminal = mt5.terminal_info()
        account = mt5.account_info()
        if terminal is None or account is None:
            print(f"ERROR: Terminal/account information unavailable: {mt5.last_error()}")
            return 2

        login = str(_safe_attr(account, "login", "") or "")
        masked_login = f"...{login[-4:]}" if login else "unavailable"
        print("[CONNECTED ACCOUNT]")
        print(f"Login suffix: {masked_login}")
        print(f"Company: {_safe_attr(account, 'company', 'unknown')}")
        print(f"Server: {_safe_attr(account, 'server', 'unknown')}")
        print(
            "MT5 trade mode: "
            f"{_mode_name(mt5, _safe_attr(account, 'trade_mode'))}"
        )
        print(f"Account currency: {_safe_attr(account, 'currency', 'unknown')}")
        print(f"Balance: {_safe_attr(account, 'balance', 'unknown')}")
        print(f"Equity: {_safe_attr(account, 'equity', 'unknown')}")
        print(f"Terminal path: {_safe_attr(terminal, 'path', 'unknown')}")

        print("\n[GOLD/USD SYMBOL CANDIDATES]")
        candidates = _describe_gold_candidates(mt5)
        if not candidates:
            print("No Gold/USD candidates were identified from symbol metadata.")
        else:
            for candidate in candidates[:20]:
                print(
                    f"{candidate['name']} | score={candidate['score']} "
                    f"| base={candidate['currency_base']} "
                    f"| profit={candidate['currency_profit']} "
                    f"| visible={candidate['visible']} "
                    f"| reasons={'; '.join(candidate['reasons'])}"
                )

        print(f"\n[REQUESTED SYMBOL: {args.symbol}]")
        info = mt5.symbol_info(args.symbol)
        if info is None:
            print(f"Symbol not found: {args.symbol}")
        else:
            for key in (
                "name",
                "description",
                "path",
                "currency_base",
                "currency_profit",
                "visible",
                "trade_mode",
                "digits",
                "point",
                "trade_tick_size",
                "trade_tick_value",
                "trade_contract_size",
                "volume_min",
                "volume_max",
                "volume_step",
                "filling_mode",
                "trade_exemode",
                "trade_stops_level",
            ):
                print(f"{key}: {_safe_attr(info, key, 'unavailable')}")
            _show_timestamp_comparison(mt5, args.symbol, args.server_timezone)

        print("\nDiagnostic completed. No order functions were called.")
        return 0
    finally:
        mt5.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
