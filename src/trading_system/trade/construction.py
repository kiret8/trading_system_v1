from __future__ import annotations

from dataclasses import dataclass
from math import floor
from typing import Literal

import pandas as pd

Direction = Literal["long", "short"]

STRATEGY_STOP_BASIS = {
    "trendline_break": "signal_bar_extreme",
    "smc_continuation": "signal_bar_extreme",
    "supply_demand_retest": "signal_bar_extreme_pending_zone_distal",
    "price_action": "signal_bar_extreme",
    "regular_divergence_reversal": "signal_bar_extreme",
    "david_paul_reverse_divergence": "signal_bar_extreme",
}


@dataclass(frozen=True)
class TradePlan:
    strategy_id: str
    direction: Direction
    entry_price: float
    stop_price: float
    stop_distance: float
    target_r: float
    target_price: float
    risk_fraction: float
    risk_amount: float | None
    loss_per_lot_at_stop: float | None
    volume_lots: float | None
    stop_basis: str


def _validate_direction(direction: str) -> Direction:
    value = str(direction).lower()
    if value not in {"long", "short"}:
        raise ValueError("direction must be long or short")
    return value  # type: ignore[return-value]


def build_trade_plan(
    *,
    strategy_id: str,
    direction: str,
    entry_price: float,
    signal_low: float,
    signal_high: float,
    atr: float | None = None,
    stop_buffer_atr: float = 0.10,
    target_r: float = 2.0,
    risk_fraction: float = 0.01,
    zone_distal: float | None = None,
    equity: float | None = None,
    tick_size: float | None = None,
    tick_value_per_lot: float | None = None,
    volume_step: float | None = None,
    volume_min: float | None = None,
) -> TradePlan:
    """Create a research-only trade geometry plan.

    Supply/demand uses the signal-bar extreme until an explicit zone distal is supplied.
    No order is submitted here. For live/backtest fidelity, strategy-specific stop rules
    should replace these baseline anchors before optimization.
    """
    d = _validate_direction(direction)
    entry = float(entry_price)
    if entry <= 0 or signal_low <= 0 or signal_high <= 0 or signal_low > signal_high:
        raise ValueError("invalid prices")
    if not 0 < risk_fraction <= 0.01:
        raise ValueError("risk_fraction must be > 0 and <= 1%")
    if target_r <= 0:
        raise ValueError("target_r must be positive")
    if stop_buffer_atr < 0:
        raise ValueError("stop_buffer_atr must be non-negative")

    buffer = (float(atr) * stop_buffer_atr) if atr is not None else 0.0
    basis = STRATEGY_STOP_BASIS.get(strategy_id, "signal_bar_extreme")

    if strategy_id == "supply_demand_retest" and zone_distal is not None:
        if d == "long":
            stop = float(zone_distal) - buffer
        else:
            stop = float(zone_distal) + buffer
        basis = "zone_distal"
    elif d == "long":
        stop = float(signal_low) - buffer
    else:
        stop = float(signal_high) + buffer

    if d == "long" and stop >= entry:
        raise ValueError("long stop must be below entry")
    if d == "short" and stop <= entry:
        raise ValueError("short stop must be above entry")

    distance = abs(entry - stop)
    target = entry + target_r * distance if d == "long" else entry - target_r * distance

    risk_amount = None
    loss_per_lot = None
    lots = None
    if equity is not None:
        if equity <= 0:
            raise ValueError("equity must be positive")
        risk_amount = float(equity) * risk_fraction
    if any(v is not None for v in (tick_size, tick_value_per_lot, volume_step, volume_min)):
        if not all(v is not None for v in (tick_size, tick_value_per_lot, volume_step, volume_min)):
            raise ValueError("tick_size, tick_value_per_lot, volume_step and volume_min must be provided together")
        if risk_amount is None:
            raise ValueError("equity is required for position sizing")
        if tick_size <= 0 or tick_value_per_lot <= 0 or volume_step <= 0 or volume_min <= 0:
            raise ValueError("invalid symbol sizing specification")
        loss_per_lot = distance / float(tick_size) * float(tick_value_per_lot)
        raw_lots = risk_amount / loss_per_lot
        stepped = floor(raw_lots / float(volume_step)) * float(volume_step)
        lots = stepped if stepped >= float(volume_min) else 0.0

    return TradePlan(
        strategy_id=strategy_id,
        direction=d,
        entry_price=entry,
        stop_price=stop,
        stop_distance=distance,
        target_r=float(target_r),
        target_price=target,
        risk_fraction=float(risk_fraction),
        risk_amount=risk_amount,
        loss_per_lot_at_stop=loss_per_lot,
        volume_lots=lots,
        stop_basis=basis,
    )


def size_position(*, equity: float, risk_fraction: float, entry_price: float, stop_price: float, tick_size: float, tick_value_per_lot: float, volume_step: float, volume_min: float) -> float:
    if equity <= 0:
        raise ValueError("equity must be positive")
    if not 0 < risk_fraction <= 0.01:
        raise ValueError("risk_fraction must be > 0 and <= 1%")
    distance = abs(float(entry_price) - float(stop_price))
    if distance <= 0:
        raise ValueError("entry and stop must differ")
    if tick_size <= 0 or tick_value_per_lot <= 0 or volume_step <= 0 or volume_min <= 0:
        raise ValueError("invalid sizing specification")
    risk_amount = equity * risk_fraction
    loss_per_lot = distance / tick_size * tick_value_per_lot
    raw = risk_amount / loss_per_lot
    stepped = floor(raw / volume_step) * volume_step
    return stepped if stepped >= volume_min else 0.0


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def build_trade_frame(bars: pd.DataFrame, events: pd.DataFrame, target_r: float = 2.0, risk_fraction: float = 0.01) -> pd.DataFrame:
    if bars.empty or events.empty:
        return pd.DataFrame()
    b = bars.copy()
    b["timestamp"] = pd.to_datetime(b["timestamp"], utc=True, errors="raise")
    b = b.sort_values("timestamp").reset_index(drop=True)
    b["atr14"] = _atr(b)
    e = events.copy()
    e["event_timestamp"] = pd.to_datetime(e["event_timestamp"], utc=True, errors="raise")
    e = e.sort_values("event_timestamp")
    joined = pd.merge_asof(e, b[["timestamp","open","high","low","close","atr14"]], left_on="event_timestamp", right_on="timestamp", direction="backward", allow_exact_matches=True)
    rows = []
    for r in joined.itertuples(index=False):
        try:
            plan = build_trade_plan(strategy_id=str(r.strategy_id), direction=str(r.direction), entry_price=float(r.close), signal_low=float(r.low), signal_high=float(r.high), atr=None if pd.isna(r.atr14) else float(r.atr14), target_r=target_r, risk_fraction=risk_fraction)
        except ValueError:
            continue
        rows.append({
            "trade_event_id": r.trade_event_id,
            "setup_instance_id": r.setup_instance_id,
            "strategy_id": plan.strategy_id,
            "direction": plan.direction,
            "timeframe": r.timeframe,
            "event_timestamp": r.event_timestamp,
            "entry_price": plan.entry_price,
            "stop_price": plan.stop_price,
            "stop_distance": plan.stop_distance,
            "target_r": plan.target_r,
            "target_price": plan.target_price,
            "risk_fraction": plan.risk_fraction,
            "stop_basis": plan.stop_basis,
        })
    return pd.DataFrame(rows)
