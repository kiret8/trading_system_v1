from __future__ import annotations

from dataclasses import dataclass
from math import floor
from typing import Any


@dataclass(frozen=True)
class RiskDecision:
    allowed: bool
    volume: float
    risk_amount: float
    estimated_total_open_risk: float
    reason: str
    execution_entry_price: float | None = None
    execution_stop_price: float | None = None
    execution_target_price: float | None = None
    spread_points: float | None = None
    risk_before_execution: float = 0.0


@dataclass
class LiveRiskManager:
    mt5: Any
    symbol: str
    risk_fraction: float = 0.01
    max_risk_fraction: float = 0.01
    max_total_open_risk: float | None = None

    def __post_init__(self) -> None:
        if not 0 < float(self.risk_fraction) <= float(self.max_risk_fraction):
            raise ValueError("risk_fraction must be > 0 and <= max_risk_fraction")
        if float(self.max_risk_fraction) > 0.01:
            raise ValueError("max_risk_fraction must not exceed the repository 1% hard cap")
        if (
            self.max_total_open_risk is not None
            and self.max_total_open_risk <= 0
        ):
            raise ValueError("max_total_open_risk must be positive")

    def _account_equity(self) -> float:
        account = self.mt5.account_info()
        if account is None or float(account.equity) <= 0:
            raise RuntimeError(
                f"Unable to read positive account equity: {self.mt5.last_error()}"
            )
        return float(account.equity)

    def _symbol(self) -> Any:
        info = self.mt5.symbol_info(self.symbol)
        if info is None:
            raise RuntimeError(
                f"Symbol info unavailable for {self.symbol}: {self.mt5.last_error()}"
            )
        return info

    def _profit_at_stop(
        self,
        position_type: int,
        volume: float,
        entry: float,
        stop: float,
    ) -> float:
        value = self.mt5.order_calc_profit(
            position_type,
            self.symbol,
            float(volume),
            float(entry),
            float(stop),
        )
        if value is None:
            raise RuntimeError(
                f"order_calc_profit failed: {self.mt5.last_error()}"
            )
        return abs(float(value))

    def existing_open_risk_fraction(
        self,
        positions: list[Any] | None = None,
    ) -> tuple[float, str | None]:
        positions = (
            positions
            if positions is not None
            else list(self.mt5.positions_get(symbol=self.symbol) or [])
        )
        equity = self._account_equity()
        total = 0.0

        for position in positions:
            sl = float(getattr(position, "sl", 0.0) or 0.0)
            if sl <= 0:
                return 1.0, "open_position_without_stop"

            position_type = int(getattr(position, "type"))
            entry = float(getattr(position, "price_open"))
            volume = float(getattr(position, "volume"))
            total += self._profit_at_stop(
                position_type,
                volume,
                entry,
                sl,
            )

        return total / equity, None

    def decide(
        self,
        *,
        entry_price: float,
        stop_price: float,
        target_price: float | None = None,
        direction: str,
        positions: list[Any] | None = None,
    ) -> RiskDecision:
        equity = self._account_equity()
        info = self._symbol()
        tick = self.mt5.symbol_info_tick(self.symbol)
        if tick is None:
            raise RuntimeError(
                f"Tick unavailable for {self.symbol}: {self.mt5.last_error()}"
            )

        side = str(direction).lower()
        if side not in {"bullish", "bearish"}:
            return RiskDecision(False, 0.0, 0.0, 0.0, "invalid_direction")
        if (
            side == "bullish" and float(stop_price) >= float(entry_price)
        ) or (
            side == "bearish" and float(stop_price) <= float(entry_price)
        ):
            return RiskDecision(
                False, 0.0, 0.0, 0.0, "invalid_logical_stop"
            )

        order_type = (
            self.mt5.ORDER_TYPE_BUY
            if side == "bullish"
            else self.mt5.ORDER_TYPE_SELL
        )
        executable_entry = float(
            tick.ask if side == "bullish" else tick.bid
        )
        bid = float(tick.bid)
        ask = float(tick.ask)
        point = float(getattr(info, "point", 0.0))
        if point <= 0 or ask < bid:
            return RiskDecision(
                False, 0.0, 0.0, 0.0, "invalid_live_quote_or_point"
            )
        spread_price = ask - bid
        spread_points = spread_price / point
        execution_stop = (
            float(stop_price) - spread_price
            if side == "bullish"
            else float(stop_price) + spread_price
        )
        digits = int(getattr(info, "digits", 2))
        execution_stop = round(execution_stop, digits)
        execution_target = (
            None if target_price is None else float(target_price)
        )
        if execution_target is not None:
            execution_target = round(execution_target, digits)

        if side == "bullish" and execution_stop >= executable_entry:
            return RiskDecision(
                False,
                0.0,
                0.0,
                0.0,
                "execution_stop_not_below_live_entry",
                execution_entry_price=executable_entry,
                execution_stop_price=execution_stop,
                execution_target_price=execution_target,
                spread_points=spread_points,
            )
        if side == "bearish" and execution_stop <= executable_entry:
            return RiskDecision(
                False,
                0.0,
                0.0,
                0.0,
                "execution_stop_not_above_live_entry",
                execution_entry_price=executable_entry,
                execution_stop_price=execution_stop,
                execution_target_price=execution_target,
                spread_points=spread_points,
            )

        open_fraction, risk_error = self.existing_open_risk_fraction(positions)
        if risk_error is not None:
            return RiskDecision(
                False,
                0.0,
                0.0,
                open_fraction,
                risk_error,
            )

        requested = float(self.risk_fraction)
        if (
            self.max_total_open_risk is not None
            and open_fraction + requested
            > float(self.max_total_open_risk) + 1e-12
        ):
            return RiskDecision(
                False,
                0.0,
                equity * requested,
                open_fraction,
                "max_total_open_risk_exceeded",
            )

        risk_amount = equity * requested
        loss_per_lot = self._profit_at_stop(
            order_type,
            1.0,
            executable_entry,
            execution_stop,
        )
        if loss_per_lot <= 0:
            return RiskDecision(
                False,
                0.0,
                risk_amount,
                open_fraction,
                "non_positive_stop_loss_cost",
            )

        raw_volume = risk_amount / loss_per_lot
        step = float(getattr(info, "volume_step", 0.0))
        vmin = float(getattr(info, "volume_min", 0.0))
        vmax = float(getattr(info, "volume_max", 0.0))
        if step <= 0 or vmin <= 0 or vmax <= 0:
            return RiskDecision(
                False,
                0.0,
                risk_amount,
                open_fraction,
                "invalid_symbol_volume_rules",
            )

        volume = floor(min(raw_volume, vmax) / step + 1e-12) * step
        volume = round(volume, 8)
        if volume < vmin:
            return RiskDecision(
                False,
                0.0,
                risk_amount,
                open_fraction,
                "calculated_volume_below_minimum",
            )

        return RiskDecision(
            True,
            volume,
            risk_amount,
            open_fraction + requested,
            "ok",
            execution_entry_price=executable_entry,
            execution_stop_price=execution_stop,
            execution_target_price=execution_target,
            spread_points=spread_points,
            risk_before_execution=equity * requested,
        )
