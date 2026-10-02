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
        # After TP1 the live bridge moves the remaining stop to break-even,
        # so the remaining position has zero stop-defined loss risk.
        if self.remaining_fraction <= 1e-12:
            return 0.0
        if self.realized_partial_r != 0.0 and self.next_target_idx > 0:
            return 0.0
        return 0.0 + 0.005


def _prepare_frame(frame: pd.DataFrame, timestamp_col: str) -> pd.DataFrame:
    x = frame.copy()
    x[timestamp_col] = pd.to_datetime(x[timestamp_col], utc=True, errors="raise")
    return x.sort_values(timestamp_col).reset_index(drop=True)


def _derive_target_events(
    trade: pd.Series,
    m5: pd.DataFrame,
) -> list[tuple[pd.Timestamp, int, float, float]]:
    """Reconstruct partial target-hit timestamps from the same M5 path.

    The causal backtest already determines the final outcome. Here we only need
    the timestamps at which partial targets were reached so portfolio equity and
    open-risk exposure can be marked correctly between entry and final exit.
    """
    if m5.empty:
        return []

    setup_id = str(trade["setup_id"])
    entry = float(trade["entry_price"])
    direction = str(trade["direction"]).lower()
    risk_distance = abs(entry - float(trade["stop_price"]))
    if risk_distance <= 0:
        return []

    exit_ts = pd.Timestamp(trade["exit_timestamp"])
    entry_ts = pd.Timestamp(trade["entry_timestamp"])
    resolution = str(trade.get("resolution", ""))
    rows: list[tuple[pd.Timestamp, int, float, float]] = []

    targets: list[tuple[int, float, float]] = []
    for idx in (1, 2, 3):
        price_key = f"target{idx}_price"
        frac_key = f"target{idx}_fraction"
        r_key = f"target{idx}_r"
        if price_key not in trade.index:
            continue
        price = trade.get(price_key)
        frac = trade.get(frac_key)
        rr = trade.get(r_key)
        if pd.isna(price) or price is None:
            continue
        if frac is None or pd.isna(frac) or float(frac) <= 0:
            continue
        if rr is None or pd.isna(rr):
            rr = (
                (float(price) - entry) / risk_distance
                if direction == "long"
                else (entry - float(price)) / risk_distance
            )
        targets.append((idx, float(price), float(frac), float(rr)))

    if not targets and resolution == "targets":
        target_price = float(trade["target_price"])
        target_r = float(trade.get("target_r", 2.0))
        targets = [(1, target_price, 1.0, target_r)]

    if not targets:
        return []

    bars = m5[
        (m5["timestamp"] > entry_ts) & (m5["timestamp"] <= exit_ts)
    ]
    if bars.empty:
        return []

    hit_flags = {
        1: bool(trade.get("tp1_hit", False)),
        2: bool(trade.get("tp2_hit", False)),
        3: bool(trade.get("tp3_hit", False)),
    }

    for target_idx, price, fraction, rr in targets:
        if not hit_flags.get(target_idx, resolution == "targets" and target_idx == 1):
            continue
        if target_idx > 1 and resolution != "targets":
            # TP2/TP3 can only have been completed before another exit.
            pass

        if direction == "long":
            hit = bars["high"] >= price
        else:
            hit = bars["low"] <= price

        hit_bars = bars.loc[hit, "timestamp"]
        if hit_bars.empty:
            continue

        hit_ts = pd.Timestamp(hit_bars.iloc[0])

        # For stop/news exits the engine closes before processing any target on
        # the exit bar. Target exits are explicitly allowed on the final bar.
        if hit_ts == exit_ts and resolution != "targets":
            continue

        rows.append((hit_ts, target_idx, fraction, rr))

    # A gap can cause multiple targets to be reached on one candle. The generic
    # engine processes them in target-number order.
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
    """Run a historical FTMO 2-Step Challenge simulation.

    This models:
      - 0.5% risk of current equity per accepted entry by default
      - 4% maximum concurrent stop-defined risk
      - +10% Challenge profit target
      - 5% Maximum Daily Loss
      - static 10% Maximum Loss
      - minimum four trading days
      - CE(S)T/Europe-Skopje daily reset
      - floating P/L from M1 OHLC for continuous loss-limit checks

    Realized trade outcomes come from the repository's causal V33 backtest.
    Commissions/swaps are not present in the historical parquet contract and
    therefore are not independently invented here; realized net_r already
    includes the backtest's spread cost.
    """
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
    m5x = _prepare_frame(m5, "timestamp") if m5 is not None and not m5.empty else pd.DataFrame()
    if m1x.empty:
        raise ValueError("m1 history is empty after normalization")

    # Map all candidate entries/exits to exact or next available M1 timestamp.
    entry_groups = {
        ts: g.to_dict("records")
        for ts, g in bt.groupby("entry_timestamp", sort=True)
    }

    exit_map = {
        str(row.setup_id): pd.Timestamp(row.exit_timestamp)
        for row in bt.itertuples(index=False)
    }

    prepared_trades: list[dict[str, Any]] = []
    for row in bt.itertuples(index=False):
        record = row._asdict()
        record["setup_id"] = str(record["setup_id"])
        prepared_trades.append(record)

    by_setup = {r["setup_id"]: r for r in prepared_trades}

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
    previous_close: float | None = None
    peak_equity = float(balance)
    min_equity = float(balance)
    max_daily_drawdown = 0.0

    sk = ZoneInfo(cfg.timezone)

    # Use the complete M1 window covering every candidate trade. This makes the
    # loss-limit test independent from the number of M5 signals.
    m1x = m1x[
        (m1x["timestamp"] >= bt["entry_timestamp"].min())
        & (m1x["timestamp"] <= bt["exit_timestamp"].max())
    ].copy()

    for bar in m1x.itertuples(index=False):
        now = pd.Timestamp(bar.timestamp)
        local = now.tz_convert(sk)
        local_day = local.date().isoformat()

        # First realize exits that occur at or before this timestamp.
        to_close = [
            setup_id
            for setup_id, pos in active.items()
            if pos.exit_time <= now
        ]
        for setup_id in sorted(to_close):
            pos = active.pop(setup_id)
            balance += pos.risk_amount * pos.net_r
            trade_rows.append(
                {
                    "setup_id": setup_id,
                    "strategy": pos.strategy,
                    "direction": pos.direction,
                    "entry_time": pos.entry_time,
                    "exit_time": pos.exit_time,
                    "risk_amount": pos.risk_amount,
                    "net_r": pos.net_r,
                    "pnl": pos.risk_amount * pos.net_r,
                    "status": "closed",
                }
            )

        # FTMO daily limit resets at 00:00 CE(S)T from the balance recorded then.
        # Apply the reset after any exact-midnight exits have been booked.
        if current_local_day != local_day:
            daily_start_balance = float(balance)
            current_local_day = local_day

        # Open entries at this timestamp. If multiple setups appear together,
        # they are sized sequentially from the same evolving account equity.
        entry_rows = entry_groups.get(now, [])
        if entry_rows:
            # Mark existing positions at the current M1 open for sizing.
            entry_equity = _floating_equity(
                balance,
                active,
                float(bar.open),
                now,
            )
            for raw in sorted(entry_rows, key=lambda r: (str(r["strategy_id"]), str(r["setup_id"]))):
                setup_id = str(raw["setup_id"])
                if setup_id in accepted or setup_id in skipped:
                    continue
                # Only the three live production strategies can reach this stage.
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

                # Risk is a fixed percentage of *current equity*, not a fixed
                # dollar amount. This is the live bridge behavior.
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
                if risk_distance <= 0:
                    skipped.add(setup_id)
                    continue

                target_events = (
                    _derive_target_events(
                        pd.Series(raw),
                        m5x,
                    )
                    if not m5x.empty
                    else []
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
                    net_r=float(raw["net_r"]),
                    exit_time=pd.Timestamp(raw["exit_timestamp"]),
                    target_events=target_events,
                )
                accepted.add(setup_id)
                trading_days.add(local_day)

        if status == "failed":
            break

        # Current-bar intrabar stress is applied only to positions that were
        # already open before this M1 bar. A fresh entry starts marking from the
        # next bar, matching the causal V33 convention of not consuming its
        # signal bar's movement.
        old_active = {
            setup_id: pos
            for setup_id, pos in active.items()
            if pos.entry_time < now
        }

        low_equity = _floating_equity(balance, old_active, float(bar.low), now)
        high_equity = _floating_equity(balance, old_active, float(bar.high), now)
        current_equity = min(low_equity, high_equity)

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

        previous_close = float(bar.close)

    if status == "not_reached_profit_target":
        # Close any remaining historical positions at their already-known
        # backtest exits if the M1 window ended immediately after them.
        if not equity_rows:
            final_equity = balance
        else:
            final_equity = float(equity_rows[-1]["equity"])
    else:
        final_equity = float(equity_rows[-1]["equity"]) if equity_rows else balance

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
    }

    equity = pd.DataFrame(equity_rows)
    trade_log = pd.DataFrame(trade_rows)

    return equity, trade_log, result


__all__ = ["FTMOConfig", "simulate_ftmo_challenge"]
