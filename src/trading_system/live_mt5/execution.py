from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ExecutionResult:
    success: bool
    retcode: int
    order_ticket: int | None
    deal_ticket: int | None
    comment: str
    raw: Any


def _retcode(result: Any) -> int:
    return int(getattr(result, "retcode", -1))


class MT5Executor:
    """Broker-facing adapter. No trading logic lives here."""

    def __init__(
        self,
        mt5: Any,
        *,
        symbol: str,
        magic: int = 332000,
        deviation_points: int = 50,
        dry_run: bool = True,
    ) -> None:
        self.mt5 = mt5
        self.symbol = symbol
        self.magic = int(magic)
        self.deviation_points = int(deviation_points)
        self.dry_run = bool(dry_run)

    def _filling_mode(self) -> int:
        info = self.mt5.symbol_info(self.symbol)
        if info is None:
            raise RuntimeError(
                f"Symbol info unavailable: {self.mt5.last_error()}"
            )

        flags = int(getattr(info, "filling_mode", 0))
        if flags & 2:
            return int(self.mt5.ORDER_FILLING_IOC)
        if flags & 1:
            return int(self.mt5.ORDER_FILLING_FOK)
        return int(self.mt5.ORDER_FILLING_RETURN)

    def _check_and_send(self, request: dict[str, Any]) -> ExecutionResult:
        if self.dry_run:
            return ExecutionResult(
                success=True,
                retcode=0,
                order_ticket=None,
                deal_ticket=None,
                comment="DRY_RUN",
                raw={"request": request},
            )

        check = self.mt5.order_check(request)
        if check is None:
            raise RuntimeError(
                f"order_check returned None: {self.mt5.last_error()}"
            )

        check_code = _retcode(check)
        accepted_check_codes = {
            0,
            int(getattr(self.mt5, "TRADE_RETCODE_DONE", 10009)),
        }
        if check_code not in accepted_check_codes:
            return ExecutionResult(
                False,
                check_code,
                None,
                None,
                str(getattr(check, "comment", "")),
                check,
            )

        result = self.mt5.order_send(request)
        if result is None:
            raise RuntimeError(
                f"order_send returned None: {self.mt5.last_error()}"
            )

        code = _retcode(result)
        success_codes = {
            int(getattr(self.mt5, "TRADE_RETCODE_DONE", 10009)),
            int(getattr(self.mt5, "TRADE_RETCODE_PLACED", 10008)),
            int(getattr(self.mt5, "TRADE_RETCODE_DONE_PARTIAL", 10010)),
        }
        return ExecutionResult(
            success=code in success_codes,
            retcode=code,
            order_ticket=int(getattr(result, "order", 0)) or None,
            deal_ticket=int(getattr(result, "deal", 0)) or None,
            comment=str(getattr(result, "comment", "")),
            raw=result,
        )

    def market_entry(
        self,
        *,
        setup_id: str,
        strategy: str,
        direction: str,
        volume: float,
        stop_price: float,
        target_price: float | None,
        executable_entry_price: float | None = None,
    ) -> ExecutionResult:
        info = self.mt5.symbol_info(self.symbol)
        tick = (
            None
            if executable_entry_price is not None
            else self.mt5.symbol_info_tick(self.symbol)
        )
        if info is None or (
            executable_entry_price is None and tick is None
        ):
            raise RuntimeError(
                f"Unable to read symbol/tick: {self.mt5.last_error()}"
            )

        side = str(direction).lower()
        if side == "bullish":
            order_type = int(self.mt5.ORDER_TYPE_BUY)
            price = (
                float(executable_entry_price)
                if executable_entry_price is not None
                else float(tick.ask)
            )
        elif side == "bearish":
            order_type = int(self.mt5.ORDER_TYPE_SELL)
            price = (
                float(executable_entry_price)
                if executable_entry_price is not None
                else float(tick.bid)
            )
        else:
            raise ValueError(f"Unsupported direction: {direction}")

        digits = int(getattr(info, "digits", 2))
        sl = round(float(stop_price), digits)
        tp = 0.0 if target_price is None else round(float(target_price), digits)
        comment = f"TS33|{str(strategy)[:8]}|{str(setup_id)[-18:]}"

        request = {
            "action": int(self.mt5.TRADE_ACTION_DEAL),
            "symbol": self.symbol,
            "volume": float(volume),
            "type": order_type,
            "price": price,
            "sl": sl,
            "tp": tp,
            "deviation": self.deviation_points,
            "magic": self.magic,
            "comment": comment,
            "type_time": int(self.mt5.ORDER_TIME_GTC),
            "type_filling": self._filling_mode(),
        }
        return self._check_and_send(request)

    def modify_position(
        self,
        *,
        ticket: int,
        sl: float | None,
        tp: float | None,
    ) -> ExecutionResult:
        positions = self.mt5.positions_get(ticket=int(ticket))
        if not positions:
            return ExecutionResult(
                False,
                -1,
                None,
                None,
                "position_not_found",
                None,
            )

        position = positions[0]
        request = {
            "action": int(self.mt5.TRADE_ACTION_SLTP),
            "symbol": str(position.symbol),
            "position": int(position.ticket),
            "sl": 0.0 if sl is None else float(sl),
            "tp": (
                float(getattr(position, "tp", 0.0) or 0.0)
                if tp is None
                else float(tp)
            ),
            "magic": self.magic,
        }
        return self._check_and_send(request)

    def close_position(self, *, ticket: int) -> ExecutionResult:
        positions = self.mt5.positions_get(ticket=int(ticket))
        if not positions:
            return ExecutionResult(
                False,
                -1,
                None,
                None,
                "position_not_found",
                None,
            )

        position = positions[0]
        tick = self.mt5.symbol_info_tick(str(position.symbol))
        if tick is None:
            raise RuntimeError(
                f"Tick unavailable while closing position {ticket}: "
                f"{self.mt5.last_error()}"
            )

        if int(position.type) == int(self.mt5.POSITION_TYPE_BUY):
            order_type = int(self.mt5.ORDER_TYPE_SELL)
            price = float(tick.bid)
        else:
            order_type = int(self.mt5.ORDER_TYPE_BUY)
            price = float(tick.ask)

        request = {
            "action": int(self.mt5.TRADE_ACTION_DEAL),
            "symbol": str(position.symbol),
            "volume": float(position.volume),
            "type": order_type,
            "position": int(position.ticket),
            "price": price,
            "deviation": self.deviation_points,
            "magic": self.magic,
            "comment": f"TS33|CLOSE|{int(position.ticket)}",
            "type_time": int(self.mt5.ORDER_TIME_GTC),
            "type_filling": self._filling_mode(),
        }
        return self._check_and_send(request)
