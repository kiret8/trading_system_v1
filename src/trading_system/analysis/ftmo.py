from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import pandas as pd
from zoneinfo import ZoneInfo


@dataclass(frozen=True)
class FTMOConfig:
    initial_capital: float = 100_000.0
    risk_fraction: float = 0.005
    max_total_open_risk: float = 0.04
    profit_target: float = 0.10
    max_daily_loss: float = 0.05
    max_loss: float = 0.10
    min_trading_days: int = 4
    timezone: str = "Europe/Skopje"
    xauusd_contract_size: float = 100.0
    metals_commission_rate_pre_2025_09_29: float = 0.000005
    metals_commission_rate_from_2025_09_29: float = 0.000007
    commission_change_at_utc: str = "2025-09-29T00:00:00+00:00"
    swap_long_per_lot_per_night: float = 0.0
    swap_short_per_lot_per_night: float = 0.0
    swap_charges_enabled: bool = False


@dataclass
class _Position:
    setup_id: str
    strategy: str
    direction: str
    entry_time: pd.Timestamp
    entry_price: float
    stop_price: float
    risk_distance: float
    risk_amount: float
    risk_fraction: float
    net_r: float
    exit_time: pd.Timestamp
    target_events: list[tuple[pd.Timestamp, int, float, float]]
    realized_partial_r: float = 0.0
    remaining_fraction: float = 1.0
    next_target_idx: int = 0

    def _apply_target_events(self, now: pd.Timestamp) -> None:
        while (
            self.next_target_idx < len(self.target_events)
            and self.target_events[self.next_target_idx][0] <= now
        ):
            _, _, fraction, target_r = self.target_events[self.next_target_idx]
            close_fraction = min(float(fraction), self.remaining_fraction)
            if close_fraction > 0:
                self.realized_partial_r += close_fraction * target_r
                self.remaining_fraction -= close_fraction
            self.next_target_idx += 1

    def floating_r(self, price: float, now: pd.Timestamp) -> float:
        self._apply_target_events(now)
        if self.remaining_fraction <= 1e-12:
            return float(self.realized_partial_r)
        move_r = (
            (float(price) - self.entry_price) / self.risk_distance
            if self.direction == "long"
            else (self.entry_price - float(price)) / self.risk_distance
        )
        return float(self.realized_partial_r + self.remaining_fraction * move_r)

    def current_open_risk_fraction(self, now: pd.Timestamp) -> float:
        self._apply_target_events(now)
        if self.remaining_fraction <= 1e-12:
            return 0.0
        # Once TP1 has executed the live bridge moves the remaining stop to
        # break-even. The remaining stop-defined downside is therefore zero.
        if self.next_target_idx > 0:
            return 0.0
        return float(self.risk_fraction)


def _commission_rate_at(ts: pd.Timestamp, cfg: FTMOConfig) -> float:
    change_at = pd.Timestamp(cfg.commission_change_at_utc).tz_convert("UTC")
    return (
        float(cfg.metals_commission_rate_pre_2025_09_29)
        if pd.Timestamp(ts).tz_convert("UTC") < change_at
        else float(cfg.metals_commission_rate_from_2025_09_29)
    )


def _trade_lots(position: _Position, cfg: FTMOConfig) -> float:
    if cfg.xauusd_contract_size <= 0 or position.risk_distance <= 0:
        return 0.0
    return float(
        position.risk_amount
        / (position.risk_distance * cfg.xauusd_contract_size)
    )


def _commission_cost_for_position(
    position: _Position,
    *,
    exit_price: float,
    exit_time: pd.Timestamp,
    cfg: FTMOConfig,
) -> float:
    lots = _trade_lots(position, cfg)
    if lots <= 0:
        return 0.0

    contract = float(cfg.xauusd_contract_size)
    total = (
        float(position.entry_price)
        * contract
        * lots
        * _commission_rate_at(position.entry_time, cfg)
    )

    remaining = 1.0
    for hit_time, _, fraction, target_r in position.target_events:
        close_fraction = min(float(fraction), remaining)
        if close_fraction <= 0:
            continue
        target_price = (
            position.entry_price + target_r * position.risk_distance
            if position.direction == "long"
            else position.entry_price - target_r * position.risk_distance
        )
        total += (
            float(target_price)
            * contract
            * lots
            * close_fraction
            * _commission_rate_at(pd.Timestamp(hit_time), cfg)
        )
        remaining -= close_fraction

    if remaining > 1e-12:
        total += (
            float(exit_price)
            * contract
            * lots
            * remaining
            * _commission_rate_at(pd.Timestamp(exit_time), cfg)
        )
    return float(total)


def _prepare_frame(frame: pd.DataFrame, timestamp_col: str) -> pd.DataFrame:
    x = frame.copy()
    x[timestamp_col] = pd.to_datetime(x[timestamp_col], utc=True, errors="raise")
    return x.sort_values(timestamp_col).reset_index(drop=True)


def _derive_target_events(
    trade: pd.Series,
    precision_bars: pd.DataFrame,
) -> list[tuple[pd.Timestamp, int, float, float]]:
    """Reconstruct causal partial-target timestamps from M1 bars.

    The backtest determines whether each target was hit from the M5 candle path.
    M1 history lets the FTMO account simulation place the target realization at
    the first minute whose OHLC reaches the target, avoiding an M5-open timing
    shortcut when checking floating/daily-loss limits.
    """
    if precision_bars.empty:
        return []

    entry = float(trade["entry_price"])
    direction = str(trade["direction"]).lower()
    risk_distance = abs(entry - float(trade["stop_price"]))
    if risk_distance <= 0:
        return []

    exit_ts = pd.Timestamp(trade["exit_timestamp"])
    entry_ts = pd.Timestamp(trade["entry_timestamp"])
    resolution = str(trade.get("resolution", ""))
    rows: list[tuple[pd.Timestamp, int, float, float]] = []

    targets: list[tuple[int, float, float, float]] = []
    for idx in (1, 2, 3):
        price_key = f"target{idx}_price"
        frac_key = f"target{idx}_fraction"
        r_key = f"target{idx}_r"
        if price_key not in trade.index:
            continue
        price = trade.get(price_key)
        frac = trade.get(frac_key)
        rr = trade.get(r_key)
        if price is None or pd.isna(price) or frac is None or pd.isna(frac) or float(frac) <= 0:
            continue
        if rr is None or pd.isna(rr):
            rr = (
                (float(price) - entry) / risk_distance
                if direction == "long"
                else (entry - float(price)) / risk_distance
            )
        targets.append((idx, float(price), float(frac), float(rr)))

    if not targets and resolution == "targets":
        target_price = trade.get("target_price")
        if target_price is not None and not pd.isna(target_price):
            target_r = float(trade.get("target_r", 2.0))
            targets = [(1, float(target_price), 1.0, target_r)]

    if not targets:
        return []

    bars = precision_bars[
        (precision_bars["timestamp"] > entry_ts)
        & (precision_bars["timestamp"] <= exit_ts)
    ]
    if bars.empty:
        return []

    hit_flags = {1: bool(trade.get("tp1_hit", False)),
                 2: bool(trade.get("tp2_hit", False)),
                 3: bool(trade.get("tp3_hit", False))}

    for target_idx, price, fraction, rr in targets:
        if not hit_flags.get(target_idx, resolution == "targets" and target_idx == 1):
            continue

        if direction == "long":
            hit = bars["high"] >= price
        else:
            hit = bars["low"] <= price

        hit_bars = bars.loc[hit, "timestamp"]
        if hit_bars.empty:
            continue

        hit_ts = pd.Timestamp(hit_bars.iloc[0])
        if hit_ts == exit_ts and resolution != "targets":
            continue
        rows.append((hit_ts, target_idx, fraction, rr))

    return sorted(rows, key=lambda x: (x[0], x[1]))


def _floating_equity(
    balance: float,
    active: dict[str, _Position],
    price: float,
    now: pd.Timestamp,
) -> float:
    total = float(balance)
    for position in active.values():
        total += position.risk_amount * position.floating_r(price, now)
    return total


def simulate_ftmo_challenge(
    trades: pd.DataFrame,
    *,
    m1: pd.DataFrame,
    plans: pd.DataFrame | None = None,
    m5: pd.DataFrame | None = None,
    config: FTMOConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run a historical FTMO 2-Step Challenge simulation."""
    cfg = config or FTMOConfig()
    if cfg.initial_capital <= 0:
        raise ValueError("initial_capital must be positive")
    if not 0 < cfg.risk_fraction <= 0.01:
        raise ValueError("risk_fraction must be > 0 and <= 1%")
    if cfg.max_total_open_risk <= 0:
        raise ValueError("max_total_open_risk must be positive")
    if cfg.profit_target <= 0 or cfg.max_daily_loss <= 0 or cfg.max_loss <= 0:
        raise ValueError("FTMO limits must be positive")
    if cfg.min_trading_days < 1:
        raise ValueError("min_trading_days must be >= 1")
    if cfg.xauusd_contract_size <= 0:
        raise ValueError("xauusd_contract_size must be positive")
    if cfg.metals_commission_rate_pre_2025_09_29 < 0 or cfg.metals_commission_rate_from_2025_09_29 < 0:
        raise ValueError("commission rates must be non-negative")
    if m1 is None or m1.empty:
        raise ValueError("m1 history is required")

    bt = _prepare_frame(trades, "event_timestamp")
    bt["exit_timestamp"] = pd.to_datetime(bt["exit_timestamp"], utc=True, errors="coerce")
    bt = bt.dropna(subset=["exit_timestamp"]).copy()
    bt["setup_id"] = bt["trade_event_id"].astype(str)
    bt["entry_timestamp"] = bt["event_timestamp"]
    bt["direction"] = bt["direction"].astype(str).str.lower()
    bt["strategy_id"] = bt["strategy_id"].astype(str)
    bt["risk_distance"] = (
        pd.to_numeric(bt["entry_price"], errors="raise")
        - pd.to_numeric(bt["stop_price"], errors="raise")
    ).abs()
    bt["net_r"] = pd.to_numeric(bt["net_r"], errors="coerce")
    bt = bt[(bt["risk_distance"] > 0) & bt["net_r"].notna()].copy()

    if plans is not None and not plans.empty:
        pl = plans.copy()
        pl["setup_id"] = pl["setup_id"].astype(str)
        for col in (
            "target1_price", "target2_price", "target3_price",
            "target1_fraction", "target2_fraction", "target3_fraction",
            "target1_r", "target2_r", "target3_r",
        ):
            if col not in pl.columns:
                pl[col] = pd.NA
        merge_cols = ["setup_id"] + [
            c for c in (
                "target1_price", "target2_price", "target3_price",
                "target1_fraction", "target2_fraction", "target3_fraction",
                "target1_r", "target2_r", "target3_r",
            )
        ]
        bt = bt.merge(
            pl[merge_cols].drop_duplicates("setup_id"),
            on="setup_id",
            how="left",
            validate="one_to_one",
        )

    m1x = _prepare_frame(m1, "timestamp")
    if m1x.empty:
        raise ValueError("m1 history is empty after normalization")

    entry_groups = {
        ts: g.to_dict("records")
        for ts, g in bt.groupby("entry_timestamp", sort=True)
    }

    prepared_trades = [row._asdict() for row in bt.itertuples(index=False)]
    by_setup = {str(r["setup_id"]): r for r in prepared_trades}

    balance = float(cfg.initial_capital)
    daily_start_balance = float(cfg.initial_capital)
    max_loss_floor = float(cfg.initial_capital) * (1.0 - cfg.max_loss)
    profit_target_balance = float(cfg.initial_capital) * (1.0 + cfg.profit_target)
    active: dict[str, _Position] = {}
    accepted: set[str] = set()
    skipped: set[str] = set()
    trading_days: set[str] = set()
    equity_rows: list[dict[str, Any]] = []
    trade_rows: list[dict[str, Any]] = []

    status = "not_reached_profit_target"
    fail_reason: str | None = None
    pass_time: pd.Timestamp | None = None
    first_breach_time: pd.Timestamp | None = None
    current_local_day: str | None = None
    peak_equity = float(balance)
    min_equity = float(balance)
    max_daily_drawdown = 0.0

    sk = ZoneInfo(cfg.timezone)

    m1x = m1x[
        (m1x["timestamp"] >= bt["entry_timestamp"].min())
        & (m1x["timestamp"] <= bt["exit_timestamp"].max())
    ].copy()

    for bar in m1x.itertuples(index=False):
        now = pd.Timestamp(bar.timestamp)
        local = now.tz_convert(sk)
        local_day = local.date().isoformat()

        # Realize any historical exit at this timestamp.
        to_close = [
            setup_id
            for setup_id, pos in active.items()
            if pos.exit_time <= now
        ]
        for setup_id in sorted(to_close):
            pos = active.pop(setup_id)
            gross_pnl = pos.risk_amount * pos.net_r
            exit_record = by_setup[setup_id]
            exit_price = float(
                exit_record["exit_price"]
                if "exit_price" in exit_record and pd.notna(exit_record["exit_price"])
                else exit_record["entry_price"]
            )
            commission = _commission_cost_for_position(
                pos,
                exit_price=exit_price,
                exit_time=pos.exit_time,
                cfg=cfg,
            )
            realized_pnl = gross_pnl - commission
            balance += realized_pnl
            trade_rows.append(
                {
                    "setup_id": setup_id,
                    "strategy": pos.strategy,
                    "direction": pos.direction,
                    "entry_time": pos.entry_time,
                    "exit_time": pos.exit_time,
                    "risk_amount": pos.risk_amount,
                    "net_r": pos.net_r,
                    "gross_pnl": gross_pnl,
                    "commission": commission,
                    "swap": 0.0,
                    "pnl": realized_pnl,
                    "status": "closed",
                }
            )

        if current_local_day != local_day:
            # FTMO resets the daily-loss reference at 00:00 CE(S)T from the
            # balance recorded at that instant; floating P/L does not alter it.
            daily_start_balance = float(balance)
            current_local_day = local_day

        entry_rows = entry_groups.get(now, [])
        if entry_rows:
            for raw in sorted(
                entry_rows,
                key=lambda r: (str(r["strategy_id"]), str(r["setup_id"])),
            ):
                setup_id = str(raw["setup_id"])
                if setup_id in accepted or setup_id in skipped:
                    continue

                current_open_risk = sum(
                    pos.current_open_risk_fraction(now)
                    for pos in active.values()
                )
                requested_risk = float(cfg.risk_fraction)
                if current_open_risk + requested_risk > float(cfg.max_total_open_risk) + 1e-12:
                    skipped.add(setup_id)
                    trade_rows.append(
                        {
                            "setup_id": setup_id,
                            "strategy": str(raw["strategy_id"]),
                            "direction": str(raw["direction"]),
                            "entry_time": pd.Timestamp(raw["entry_timestamp"]),
                            "exit_time": pd.Timestamp(raw["exit_timestamp"]),
                            "risk_amount": 0.0,
                            "net_r": float(raw["net_r"]),
                            "pnl": 0.0,
                            "status": "skipped_max_total_open_risk",
                        }
                    )
                    continue

                entry_equity = _floating_equity(
                    balance,
                    active,
                    float(bar.open),
                    now,
                )
                if entry_equity <= 0:
                    status = "failed"
                    fail_reason = "non_positive_equity"
                    first_breach_time = now
                    break

                risk_amount = entry_equity * requested_risk
                risk_distance = float(raw["risk_distance"])
                target_events = _derive_target_events(
                    pd.Series(raw),
                    m1x,
                )
                active[setup_id] = _Position(
                    setup_id=setup_id,
                    strategy=str(raw["strategy_id"]),
                    direction=str(raw["direction"]),
                    entry_time=pd.Timestamp(raw["entry_timestamp"]),
                    entry_price=float(raw["entry_price"]),
                    stop_price=float(raw["stop_price"]),
                    risk_distance=risk_distance,
                    risk_amount=float(risk_amount),
                    risk_fraction=requested_risk,
                    net_r=float(raw["net_r"]),
                    exit_time=pd.Timestamp(raw["exit_timestamp"]),
                    target_events=target_events,
                )
                accepted.add(setup_id)
                trading_days.add(local_day)

        if status == "failed":
            break

        # Check FTMO loss limits on intrabar extremes for positions that were
        # already open before this M1 candle.
        old_active = {
            setup_id: pos
            for setup_id, pos in active.items()
            if pos.entry_time < now
        }

        # M1 OHLC does not tell us the exact high/low ordering. Evaluate the
        # adverse extreme for each open position at its direction-specific price,
        # rather than applying one common extreme to all positions. This is the
        # conservative intrabar equity check relevant to the FTMO loss limits.
        current_equity = float(balance)
        for pos in old_active.values():
            adverse_price = float(bar.low) if pos.direction == "long" else float(bar.high)
            current_equity += pos.risk_amount * pos.floating_r(adverse_price, now)

        peak_equity = max(peak_equity, current_equity)
        min_equity = min(min_equity, current_equity)
        drawdown = current_equity - peak_equity
        max_daily_drawdown = min(max_daily_drawdown, current_equity - daily_start_balance)

        daily_floor = daily_start_balance - float(cfg.initial_capital) * float(cfg.max_daily_loss)

        breach = None
        if current_equity < float(daily_floor) - 1e-9:
            breach = "maximum_daily_loss"
        elif current_equity < float(max_loss_floor) - 1e-9:
            breach = "maximum_loss"

        equity_rows.append(
            {
                "timestamp": now,
                "balance": float(balance),
                "equity": float(current_equity),
                "daily_start_balance": float(daily_start_balance),
                "daily_loss_floor": float(daily_floor),
                "max_loss_floor": float(max_loss_floor),
                "open_positions": int(len(active)),
                "open_risk_fraction": float(
                    sum(pos.current_open_risk_fraction(now) for pos in active.values())
                ),
                "peak_equity": float(peak_equity),
                "drawdown": float(drawdown),
                "local_day": local_day,
            }
        )

        if breach is not None:
            status = "failed"
            fail_reason = breach
            first_breach_time = now
            break

        if balance >= profit_target_balance - 1e-9 and not active:
            if len(trading_days) >= int(cfg.min_trading_days):
                status = "passed"
                pass_time = now
                break

    final_equity = float(equity_rows[-1]["equity"]) if equity_rows else float(balance)
    opened = len(accepted)
    skipped_count = len(skipped)
    closed_rows = [r for r in trade_rows if r["status"] == "closed"]
    total_pnl = float(sum(float(r["pnl"]) for r in closed_rows))

    result = {
        **asdict(cfg),
        "status": status,
        "fail_reason": fail_reason,
        "pass_time": pass_time.isoformat() if pass_time is not None else None,
        "first_breach_time": first_breach_time.isoformat() if first_breach_time is not None else None,
        "initial_capital": float(cfg.initial_capital),
        "profit_target_balance": float(profit_target_balance),
        "max_loss_floor": float(max_loss_floor),
        "trades_considered": int(len(bt)),
        "trades_opened": int(opened),
        "trades_skipped_max_total_open_risk": int(skipped_count),
        "trading_days": int(len(trading_days)),
        "final_balance": float(balance),
        "final_equity": float(final_equity),
        "total_closed_pnl": total_pnl,
        "peak_equity": float(peak_equity),
        "min_equity": float(min_equity),
        "max_drawdown_amount": float(min_equity - peak_equity),
        "max_drawdown_fraction": float((min_equity - peak_equity) / peak_equity) if peak_equity > 0 else None,
        "max_daily_drawdown_amount": float(max_daily_drawdown),
        "max_daily_drawdown_fraction_of_initial": float(max_daily_drawdown / cfg.initial_capital),
        "commission_model": "FTMO_metals_historical_schedule",
        "commission_rates_per_side": {
            "before_2025-09-29": float(cfg.metals_commission_rate_pre_2025_09_29),
            "from_2025-09-29": float(cfg.metals_commission_rate_from_2025_09_29),
        },
        "swap_charges_enabled": bool(cfg.swap_charges_enabled),
        "swap_model_note": "Historical XAUUSD swap rates are not reconstructed without an explicit schedule; default simulation uses zero swap.",
    }

    equity = pd.DataFrame(equity_rows)
    trade_log = pd.DataFrame(trade_rows)
    return equity, trade_log, result


__all__ = ["FTMOConfig", "simulate_ftmo_challenge"]
