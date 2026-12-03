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
    executable_entry: float | None = None
    market_bid: float | None = None
    market_ask: float | None = None
    quote_time_msc: int | None = None


@dataclass
class LiveRiskManager:
    mt5: Any
    symbol: str
    risk_fraction: float = 0.005
    max_risk_fraction: float = 0.01
    max_total_open_risk: float = 0.04

    def __post_init__(self) -> None:
        if not 0 < float(self.risk_fraction) <= float(self.max_risk_fraction):
            raise ValueError("risk_fraction must be > 0 and <= max_risk_fraction")
        if float(self.max_risk_fraction) > 0.01:
            raise ValueError("max_risk_fraction must not exceed the repository 1% hard cap")
        if self.max_total_open_risk <= 0:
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

        market_bid = float(tick.bid)
        market_ask = float(tick.ask)
        raw_quote_time_msc = getattr(tick, "time_msc", None)
        quote_time_msc = (
            None if raw_quote_time_msc is None else int(raw_quote_time_msc)
        )
        executable_entry: float | None = None

        def decision(
            allowed: bool,
            volume: float,
            risk_amount: float,
            estimated_total_open_risk: float,
            reason: str,
        ) -> RiskDecision:
            return RiskDecision(
                allowed,
                volume,
                risk_amount,
                estimated_total_open_risk,
                reason,
                executable_entry=executable_entry,
                market_bid=market_bid,
                market_ask=market_ask,
                quote_time_msc=quote_time_msc,
            )

        side = str(direction).lower()
        if side not in {"bullish", "bearish"}:
            return decision(False, 0.0, 0.0, 0.0, "invalid_direction")

        order_type = (
            self.mt5.ORDER_TYPE_BUY
            if side == "bullish"
            else self.mt5.ORDER_TYPE_SELL
        )
        executable_entry = market_ask if side == "bullish" else market_bid

        if side == "bullish" and float(stop_price) >= executable_entry:
            return decision(False, 0.0, 0.0, 0.0, "stop_not_below_live_entry")
        if side == "bearish" and float(stop_price) <= executable_entry:
            return decision(False, 0.0, 0.0, 0.0, "stop_not_above_live_entry")

        open_fraction, risk_error = self.existing_open_risk_fraction(positions)
        if risk_error is not None:
            return decision(False, 0.0, 0.0, open_fraction, risk_error)

        requested = float(self.risk_fraction)
        if open_fraction + requested > float(self.max_total_open_risk) + 1e-12:
            return decision(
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
            float(stop_price),
        )
        if loss_per_lot <= 0:
            return decision(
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
            return decision(
                False,
                0.0,
                risk_amount,
                open_fraction,
                "invalid_symbol_volume_rules",
            )

        volume = floor(min(raw_volume, vmax) / step + 1e-12) * step
        volume = round(volume, 8)
        if volume < vmin:
            return decision(
                False,
                0.0,
                risk_amount,
                open_fraction,
                "calculated_volume_below_minimum",
            )

        return decision(
            True,
            volume,
            risk_amount,
            open_fraction + requested,
            "ok",
        )
