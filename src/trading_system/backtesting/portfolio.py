from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any

import pandas as pd
from zoneinfo import ZoneInfo

from trading_system.fundamental.replay import (
    high_impact_exit_cutoffs,
    prepare_news_events,
    setup_reading_allowed,
    weekend_close_due,
)


def standard_account_spread_points(timestamps: pd.Series) -> pd.Series:
    """Map each UTC M1 timestamp deterministically to 12, 13, or 14 points.

    The UTC minute number modulo three selects the point spread. This avoids
    random state and Python's process-randomized hash while leaving source bars
    and their recorded historical spread values untouched.
    """
    utc_timestamps = pd.to_datetime(timestamps, utc=True, errors="raise")
    if utc_timestamps.isna().any():
        raise ValueError("M1 timestamps must not contain NaT")
    utc_ns = utc_timestamps.astype("datetime64[ns, UTC]").array.asi8
    minute_numbers = utc_ns // 60_000_000_000
    spread_points = 12 + minute_numbers % 3
    return pd.Series(spread_points, index=timestamps.index, dtype="int8")


@dataclass(frozen=True)
class PortfolioBacktestConfig:
    initial_capital: float = 100_000.0
    risk_fraction: float = 0.005
    max_total_open_risk: float = 0.04
    point: float = 0.01
    contract_size: float = 100.0
    volume_step: float = 0.01
    volume_min: float = 0.01
    pre_news_minutes: int = 15
    post_news_minutes: int = 15
    news_exit_pre_minutes: int = 3
    rollover_start_minute_sk: int = 22 * 60 + 45
    rollover_restore_minute_sk: int = 15
    session_start_minute_sk: int = 45
    session_end_minute_sk: int = 22 * 60 + 45
    timezone: str = "Europe/Skopje"
    commission_rate: float = 0.000005
    commission_rate_override: float | None = None
    # Adverse entry slippage in XAUUSD price units; affects only the fill.
    entry_slippage_price: float = 0.0


@dataclass
class _Position:
    setup_id: str
    strategy: str
    direction: str
    entry_time: pd.Timestamp
    entry_price: float
    strategy_entry_price: float
    logical_stop: float
    original_stop: float
    logical_target: float
    execution_target: float
    current_stop: float | None
    risk_distance: float
    risk_amount: float
    risk_before_execution: float
    risk_fraction: float
    volume_lots: float
    contract_size: float
    entry_spread_points: float
    slippage_price: float
    remaining_fraction: float
    stop_moved_to_be: bool
    target_events: list[tuple[int, float, float]]
    target_hit: set[int]
    realized_gross_pnl: float = 0.0
    realized_costs: float = 0.0

    def open_risk_fraction(self) -> float:
        if self.remaining_fraction <= 1e-12:
            return 0.0
        if self.current_stop is None:
            return float(self.risk_fraction)
        if self.stop_moved_to_be:
            return 0.0
        return float(self.risk_fraction)


def _norm_ts(value: Any) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _prepare_bars(frame: pd.DataFrame) -> pd.DataFrame:
    x = frame.copy()
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
    return x.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)


def _prepare_plans(plans: pd.DataFrame) -> pd.DataFrame:
    if plans is None or plans.empty:
        return pd.DataFrame()
    x = plans.copy()
    x["entry_time"] = pd.to_datetime(x["entry_time"], utc=True, errors="raise")
    x["direction"] = x["direction"].astype(str).str.lower().map(
        {"bullish": "long", "bearish": "short", "long": "long", "short": "short"}
    )
    if x["direction"].isna().any():
        raise ValueError("plans contain unsupported direction values")
    numeric = ["entry_price", "stop_price", "target_price", "reward_r"]
    for col in numeric:
        if col in x.columns:
            x[col] = pd.to_numeric(x[col], errors="coerce")
    return x.sort_values(["entry_time", "strategy", "setup_id"]).drop_duplicates("setup_id", keep="last").reset_index(drop=True)


def _targets_for_plan(row: pd.Series) -> list[tuple[int, float, float]]:
    targets: list[tuple[int, float, float]] = []
    entry = float(row["entry_price"])
    stop = float(row["stop_price"])
    risk_distance = abs(entry - stop)
    for idx in (1, 2, 3):
        price = row.get(f"target{idx}_price")
        frac = row.get(f"target{idx}_fraction")
        rr = row.get(f"target{idx}_r")
        if price is None or pd.isna(price) or frac is None or pd.isna(frac) or float(frac) <= 0:
            continue
        rr_value = (
            float(rr)
            if rr is not None and not pd.isna(rr)
            else (
                (float(price) - entry) / risk_distance
                if str(row["direction"]) == "long"
                else (entry - float(price)) / risk_distance
            )
        )
        targets.append((idx, float(price), rr_value, float(frac)))
    if not targets:
        price = row.get("target_price")
        if price is not None and not pd.isna(price):
            rr = float(row.get("reward_r", 2.0))
            targets = [(1, float(price), rr, 1.0)]
    return targets


def _price_r(direction: str, entry: float, price: float, risk_distance: float) -> float:
    if direction == "long":
        return (price - entry) / risk_distance
    return (entry - price) / risk_distance


def _volume_for_risk(
    risk_amount: float,
    risk_distance: float,
    *,
    contract_size: float,
    volume_step: float,
    volume_min: float,
) -> float:
    if risk_distance <= 0 or contract_size <= 0 or volume_step <= 0 or volume_min <= 0:
        return 0.0
    raw = risk_amount / (risk_distance * contract_size)
    stepped = (int(raw / volume_step + 1e-12)) * volume_step
    if stepped < volume_min:
        return 0.0
    return round(stepped, 8)


def _risk_fraction_candidates(cfg: PortfolioBacktestConfig) -> tuple[float, ...]:
    base = float(cfg.risk_fraction)
    # The small-account fallback is intentionally only for the final account
    # model's 1% base risk. It never raises risk when 1% already supports the
    # broker minimum 0.01-lot volume.
    if math.isclose(base, 0.01, rel_tol=0.0, abs_tol=1e-12):
        return (0.01, 0.015, 0.02)
    return (base,)


def _commission(notional: float, rate: float) -> float:
    return max(0.0, float(notional) * float(rate))


def _spread_cost(
    spread_points: float,
    *,
    point: float,
    contract_size: float,
    volume_lots: float,
    fraction: float = 1.0,
) -> float:
    return max(
        0.0,
        0.5 * max(0.0, float(spread_points)) * point
        * contract_size * volume_lots * fraction,
    )


def simulate_portfolio_backtest(
    plans: pd.DataFrame,
    *,
    m1: pd.DataFrame,
    news_events: pd.DataFrame | None = None,
    config: PortfolioBacktestConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """True event-driven portfolio replay from raw M1 bars.

    Unlike the independent trade backtest, this engine keeps all accepted
    positions open concurrently and makes every later entry decision from the
    evolving account balance/equity and current open-risk exposure.

    Entry signals come from a production strategy plan stream generated from
    causal historical candles. Exits, partial targets, break-even, rollover SL
    removal/restoration, spread, commissions, and news T-3 forced closes are
    replayed in chronological M1 order without using pre-resolved trade outcomes.
    """
    cfg = config or PortfolioBacktestConfig()
    if cfg.initial_capital <= 0:
        raise ValueError("initial_capital must be positive")
    if not 0 < cfg.risk_fraction <= 0.01:
        raise ValueError("risk_fraction must be > 0 and <= 1%")
    if cfg.max_total_open_risk <= 0:
        raise ValueError("max_total_open_risk must be positive")
    if cfg.entry_slippage_price < 0:
        raise ValueError("entry_slippage_price must be non-negative")
    if cfg.commission_rate_override is not None and (
        not math.isfinite(cfg.commission_rate_override)
        or cfg.commission_rate_override < 0
    ):
        raise ValueError("commission_rate_override must be finite and non-negative")
    if cfg.max_total_open_risk < cfg.risk_fraction:
        raise ValueError("max_total_open_risk must be >= risk_fraction")
    if m1 is None or m1.empty:
        raise ValueError("m1 history is required")

    p = _prepare_plans(plans)
    bars = _prepare_bars(m1)
    if p.empty:
        return pd.DataFrame(), pd.DataFrame(), {
            **asdict(cfg),
            "status": "no_plans",
            "plans_considered": 0,
            "trades_opened": 0,
        }

    news = prepare_news_events(news_events)
    cutoffs = high_impact_exit_cutoffs(news, pre_exit_minutes=cfg.news_exit_pre_minutes)
    cutoff_map = {_norm_ts(ts): reason for ts, reason in cutoffs}

    plan_by_time: dict[pd.Timestamp, list[dict[str, Any]]] = {}
    for row in p.to_dict("records"):
        ts = _norm_ts(row["entry_time"])
        plan_by_time.setdefault(ts, []).append(row)

    sk = ZoneInfo(cfg.timezone)
    balance = float(cfg.initial_capital)
    daily_start_balance = float(cfg.initial_capital)

    active: dict[str, _Position] = {}
    accepted: set[str] = set()
    skipped: set[str] = set()
    trading_days: set[str] = set()
    equity_rows: list[dict[str, Any]] = []
    trade_rows: list[dict[str, Any]] = []

    status = "completed"
    current_local_day: str | None = None
    peak_equity = balance
    min_equity = balance
    max_daily_dd = 0.0

    for bar in bars.itertuples(index=False):
        now = _norm_ts(bar.timestamp)
        local = now.tz_convert(sk)
        local_day = local.date().isoformat()
        local_minute = local.hour * 60 + local.minute
        rollover = (
            local_minute >= cfg.rollover_start_minute_sk
            or local_minute < cfg.rollover_restore_minute_sk
        )

        # Friday is the terminal holding boundary: close every active
        # position at the first M1 bar at/after 22:45 Europe/Skopje.
        # Ordinary weekday overnight positions remain eligible for rollover.
        if weekend_close_due(now, close_minute=cfg.session_end_minute_sk):
            for setup_id in list(active):
                pos = active.get(setup_id)
                if pos is None or pos.entry_time >= now:
                    continue
                spread_price = (
                    max(0.0, float(getattr(bar, "spread", 0.0) or 0.0))
                    * cfg.point
                )
                weekend_price = (
                    float(bar.open)
                    if pos.direction == "long"
                    else float(bar.open) + spread_price
                )
                remaining = pos.remaining_fraction
                balance_holder = {"balance": balance}
                _close_fraction(
                    pos,
                    remaining,
                    weekend_price,
                    now,
                    balance_holder,
                    cfg=cfg,
                )
                balance = float(balance_holder["balance"])
                trade_rows.append(
                    _trade_record(
                        pos,
                        now,
                        weekend_price,
                        "weekend_force_close",
                        "closed",
                    )
                )
                active.pop(setup_id, None)

        # Restore/remove SL on existing positions exactly at the configured
        # Skopje local rollover boundaries.
        for pos in active.values():
            if rollover:
                pos.current_stop = None
            elif pos.current_stop is None:
                pos.current_stop = pos.entry_price if pos.stop_moved_to_be else pos.original_stop

        # Realize forced exits at the exact T-3 M1 open before consuming that
        # minute's high/low information.
        forced_reason = cutoff_map.get(now)
        if forced_reason is not None:
            for setup_id in list(active):
                pos = active.get(setup_id)
                if pos is None or pos.entry_time >= now:
                    continue
                # Setup reading is already blocked during T-15..T+15. Therefore
                # any position still open at the T-3 cutoff is a position that was
                # already open when the news lock began and must be force-closed.
                spread_price = (
                    max(0.0, float(getattr(bar, "spread", 0.0) or 0.0))
                    * cfg.point
                )
                exit_price = (
                    float(bar.open)
                    if pos.direction == "long"
                    else float(bar.open) + spread_price
                )
                _close_fraction(
                    pos,
                    1.0,
                    exit_price,
                    now,
                    balance_holder := {"balance": balance},
                    cfg=cfg,
                )
                balance = float(balance_holder["balance"])
                trade_rows.append(_trade_record(pos, now, exit_price, forced_reason, "closed"))
                active.pop(setup_id, None)

        # Existing positions consume this M1 candle before new entries, matching
        # the causal convention that the signal/entry minute is not consumed by
        # the fresh entry itself.
        for setup_id in list(active):
            pos = active.get(setup_id)
            if pos is None or pos.entry_time >= now:
                continue

            high = float(bar.high)
            low = float(bar.low)
            spread_points = max(
                0.0, float(getattr(bar, "spread", 0.0) or 0.0)
            )
            spread_price = spread_points * cfg.point
            ask_high = high + spread_price
            ask_low = low + spread_price

            hit_targets = [
                t for t in pos.target_events
                if t[0] not in pos.target_hit
                and (
                    high >= t[1]
                    if pos.direction == "long"
                    else ask_low <= t[1]
                )
            ]

            if pos.current_stop is not None:
                stop_hit = (
                    low <= float(pos.current_stop)
                    if pos.direction == "long"
                    else ask_high >= float(pos.current_stop)
                )
            else:
                stop_hit = False

            # Deterministic policy matches the existing engine: stop first if
            # stop and target are touched in the same M1 candle.
            if stop_hit:
                if hit_targets:
                    hit_targets = []
                remaining = pos.remaining_fraction
                stop_price = (
                    min(float(bar.open), float(pos.current_stop))
                    if pos.direction == "long"
                    else max(
                        float(bar.open) + spread_price,
                        float(pos.current_stop),
                    )
                )
                _close_fraction(
                    pos,
                    remaining,
                    stop_price,
                    now,
                    balance_holder := {"balance": balance},
                    cfg=cfg,
                )
                balance = float(balance_holder["balance"])
                trade_rows.append(_trade_record(pos, now, stop_price, "stop", "closed"))
                active.pop(setup_id, None)
                continue

            for target_idx, target_price, target_r, target_fraction in sorted(hit_targets, key=lambda x: x[0]):
                if pos.remaining_fraction <= 1e-12:
                    break
                close_frac = min(float(target_fraction), pos.remaining_fraction)
                target_fill = (
                    max(float(bar.open), float(target_price))
                    if pos.direction == "long"
                    else min(
                        float(bar.open) + spread_price,
                        float(target_price),
                    )
                )
                _close_fraction(
                    pos,
                    close_frac,
                    target_fill,
                    now,
                    balance_holder := {"balance": balance},
                    cfg=cfg,
                )
                balance = float(balance_holder["balance"])
                pos.target_hit.add(int(target_idx))
                if int(target_idx) == 1 and pos.remaining_fraction > 1e-12:
                    pos.stop_moved_to_be = True
                    pos.current_stop = pos.entry_price
                if pos.remaining_fraction <= 1e-12:
                    trade_rows.append(_trade_record(pos, now, target_fill, "targets", "closed"))
                    active.pop(setup_id, None)
                    break

        if current_local_day != local_day:
            daily_start_balance = float(balance)
            current_local_day = local_day

        # New entries are only evaluated during the same setup-reading window
        # used by the live bridge. This is a second causal guard even when the
        # input plan file was generated with live gates already applied.
        entry_rows = plan_by_time.get(now, [])
        if entry_rows:
            allowed, _ = setup_reading_allowed(
                now,
                news,
                pre_news_minutes=cfg.pre_news_minutes,
                post_news_minutes=cfg.post_news_minutes,
            )
            if allowed and not rollover:
                for raw in sorted(
                    entry_rows,
                    key=lambda x: (str(x.get("strategy", "")), str(x.get("setup_id", ""))),
                ):
                    setup_id = str(raw["setup_id"])
                    if setup_id in accepted or setup_id in skipped:
                        continue

                    direction = str(raw["direction"])
                    logical_entry = float(raw["entry_price"])
                    logical_stop = float(raw["stop_price"])
                    logical_target = float(raw["target_price"])
                    spread_points = max(
                        0.0,
                        float(getattr(bar, "spread", 0.0) or 0.0),
                    )
                    spread_price = spread_points * cfg.point
                    malformed_logical_stop = (
                        not math.isfinite(logical_entry)
                        or not math.isfinite(logical_stop)
                        or (
                            direction == "long"
                            and logical_stop >= logical_entry
                        )
                        or (
                            direction == "short"
                            and logical_stop <= logical_entry
                        )
                    )
                    if malformed_logical_stop:
                        skipped.add(setup_id)
                        trade_rows.append(
                            {
                                "setup_id": setup_id,
                                "strategy": str(raw.get("strategy", "")),
                                "direction": direction,
                                "entry_time": now,
                                "exit_time": pd.NaT,
                                "logical_entry": logical_entry,
                                "execution_entry": None,
                                "logical_sl": logical_stop,
                                "execution_sl": None,
                                "logical_tp": logical_target,
                                "execution_tp": logical_target,
                                "spread_points": spread_points,
                                "slippage_price": 0.0,
                                "risk_before_execution": 0.0,
                                "volume_lots": 0.0,
                                "reason": "invalid_logical_stop",
                                "status": "skipped_invalid_stop",
                            }
                        )
                        continue

                    bid_open = float(bar.open)
                    ask_open = bid_open + spread_price
                    equity_before = _mark_equity(
                        balance, active, bid_open, ask_open, now
                    )
                    open_risk = sum(
                        pos.open_risk_fraction() for pos in active.values()
                    )
                    if open_risk + cfg.risk_fraction > cfg.max_total_open_risk + 1e-12:
                        skipped.add(setup_id)
                        trade_rows.append(
                            {
                                "setup_id": setup_id,
                                "strategy": str(raw.get("strategy", "")),
                                "direction": direction,
                                "entry_time": now,
                                "exit_time": pd.NaT,
                                "logical_entry": logical_entry,
                                "execution_entry": None,
                                "logical_sl": logical_stop,
                                "execution_sl": None,
                                "logical_tp": logical_target,
                                "execution_tp": logical_target,
                                "spread_points": spread_points,
                                "risk_before_execution": 0.0,
                                "volume_lots": 0.0,
                                "reason": "max_total_open_risk_exceeded",
                                "status": "skipped_max_total_open_risk",
                            }
                        )
                        continue

                    slippage = float(cfg.entry_slippage_price)
                    entry = (
                        ask_open + slippage
                        if direction == "long"
                        else bid_open - slippage
                    )
                    stop = (
                        logical_stop - spread_price
                        if direction == "long"
                        else logical_stop + spread_price
                    )
                    invalid_execution_stop = (
                        stop >= entry
                        if direction == "long"
                        else stop <= entry
                    )
                    if invalid_execution_stop:
                        skipped.add(setup_id)
                        trade_rows.append(
                            {
                                "setup_id": setup_id,
                                "strategy": str(raw.get("strategy", "")),
                                "direction": direction,
                                "entry_time": now,
                                "exit_time": pd.NaT,
                                "logical_entry": logical_entry,
                                "execution_entry": entry,
                                "logical_sl": logical_stop,
                                "execution_sl": stop,
                                "logical_tp": logical_target,
                                "execution_tp": logical_target,
                                "spread_points": spread_points,
                                "slippage_price": slippage,
                                "risk_before_execution": 0.0,
                                "volume_lots": 0.0,
                                "reason": "invalid_execution_stop",
                                "status": "skipped_invalid_stop",
                            }
                        )
                        continue
                    risk_distance = (
                        entry - stop if direction == "long" else stop - entry
                    )

                    selected_risk_fraction: float | None = None
                    risk_amount = 0.0
                    volume = 0.0
                    fallback_blocked_by_open_risk = False

                    for candidate_risk_fraction in _risk_fraction_candidates(cfg):
                        if (
                            open_risk + candidate_risk_fraction
                            > cfg.max_total_open_risk + 1e-12
                        ):
                            fallback_blocked_by_open_risk = True
                            break

                        candidate_risk_amount = (
                            equity_before * candidate_risk_fraction
                        )
                        risk_amount = candidate_risk_amount
                        candidate_volume = _volume_for_risk(
                            candidate_risk_amount,
                            risk_distance,
                            contract_size=cfg.contract_size,
                            volume_step=cfg.volume_step,
                            volume_min=cfg.volume_min,
                        )

                        if candidate_volume >= cfg.volume_min - 1e-12:
                            selected_risk_fraction = candidate_risk_fraction
                            risk_amount = candidate_risk_amount
                            volume = candidate_volume
                            break

                    if selected_risk_fraction is None:
                        if fallback_blocked_by_open_risk:
                            skipped.add(setup_id)
                            trade_rows.append(
                                {
                                    "setup_id": setup_id,
                                    "strategy": str(raw.get("strategy", "")),
                                    "direction": str(raw["direction"]),
                                    "entry_time": now,
                                    "exit_time": pd.NaT,
                                    "risk_amount": 0.0,
                                    "risk_fraction": 0.0,
                                    "volume_lots": 0.0,
                                    "gross_pnl": 0.0,
                                    "costs": 0.0,
                                    "pnl": 0.0,
                                    "status": "skipped_max_total_open_risk",
                                }
                            )
                        else:
                            skipped.add(setup_id)
                            trade_rows.append(
                                {
                                    "setup_id": setup_id,
                                    "strategy": str(raw.get("strategy", "")),
                                    "direction": str(raw["direction"]),
                                    "entry_time": now,
                                    "exit_time": pd.NaT,
                                    "risk_amount": risk_amount,
                                    "risk_fraction": 0.0,
                                    "volume_lots": 0.0,
                                    "gross_pnl": 0.0,
                                    "costs": 0.0,
                                    "pnl": 0.0,
                                    "status": "skipped_volume_below_min",
                                }
                            )
                        continue

                    spread = float(getattr(bar, "spread", 0.0) or 0.0)
                    entry_costs = (
                        _commission(
                            entry * cfg.contract_size * volume,
                            _commission_rate_for_timestamp(now, cfg),
                        )
                    )
                    balance -= entry_costs
                    pos = _Position(
                        setup_id=setup_id,
                        strategy=str(raw.get("strategy", "")),
                        direction=str(raw["direction"]),
                        entry_time=now,
                        entry_price=entry,
                        strategy_entry_price=logical_entry,
                        logical_stop=logical_stop,
                        original_stop=stop,
                        logical_target=logical_target,
                        execution_target=logical_target,
                        current_stop=None if rollover else stop,
                        risk_distance=risk_distance,
                        risk_amount=risk_amount,
                        risk_before_execution=risk_amount,
                        risk_fraction=float(selected_risk_fraction),
                        volume_lots=volume,
                        contract_size=cfg.contract_size,
                        entry_spread_points=spread,
                        slippage_price=slippage,
                        remaining_fraction=1.0,
                        stop_moved_to_be=False,
                        target_events=_targets_for_plan(pd.Series(raw)),
                        target_hit=set(),
                        realized_costs=entry_costs,
                    )
                    # Current-stop is only removed later by rollover maintenance;
                    # entries cannot occur in the rollover lock.
                    active[setup_id] = pos
                    accepted.add(setup_id)
                    trading_days.add(local_day)

        # Direction-specific adverse mark for every open position. This is the
        # conservative intrabar equity mark used for drawdown analytics.
        current_equity = float(balance)
        spread_price = (
            max(0.0, float(getattr(bar, "spread", 0.0) or 0.0))
            * cfg.point
        )
        for pos in active.values():
            adverse_price = (
                float(bar.low)
                if pos.direction == "long"
                else float(bar.high) + spread_price
            )
            current_equity += _floating_pnl(pos, adverse_price, now)

        peak_equity = max(peak_equity, current_equity)
        min_equity = min(min_equity, current_equity)
        daily_dd = current_equity - daily_start_balance
        max_daily_dd = min(max_daily_dd, daily_dd)


        equity_rows.append(
            {
                "timestamp": now,
                "balance": float(balance),
                "equity": float(current_equity),
                "daily_start_balance": float(daily_start_balance),
                "open_positions": int(len(active)),
                "open_risk_fraction": float(
                    sum(pos.open_risk_fraction() for pos in active.values())
                ),
                "peak_equity": float(peak_equity),
                "drawdown": float(current_equity - peak_equity),
                "daily_drawdown": float(daily_dd),
                "local_day": local_day,
            }
        )


    final_equity = float(equity_rows[-1]["equity"]) if equity_rows else balance
    open_count = len(active)
    for setup_id, pos in active.items():
        trade_rows.append(_trade_record(pos, pd.NaT, None, "end_of_data", "open_at_end"))

    closed = [r for r in trade_rows if r.get("status") == "closed"]
    total_pnl = float(sum(float(r.get("pnl", 0.0)) for r in closed))

    result = {
        **asdict(cfg),
        "status": status,
        "plans_considered": int(len(p)),
        "trades_opened": int(len(accepted)),
        "trades_skipped": int(len(skipped)),
        "trades_skipped_max_total_open_risk": int(sum(1 for r in trade_rows if r.get("status") == "skipped_max_total_open_risk")),
        "trading_days": int(len(trading_days)),
        "final_balance": float(balance),
        "final_equity": float(final_equity),
        "open_positions_at_end": int(open_count),
        "peak_equity": float(peak_equity),
        "min_equity": float(min_equity),
        "max_drawdown_amount": float(min_equity - peak_equity),
        "max_drawdown_fraction": float((min_equity - peak_equity) / peak_equity) if peak_equity > 0 else None,
        "max_daily_drawdown_amount": float(max_daily_dd),
        "max_daily_drawdown_fraction_of_initial": float(max_daily_dd / cfg.initial_capital),
        "total_closed_pnl": total_pnl,
    }
    return pd.DataFrame(equity_rows), pd.DataFrame(trade_rows), result


def _commission_rate_for_timestamp(ts: pd.Timestamp, cfg: PortfolioBacktestConfig) -> float:
    if cfg.commission_rate_override is not None:
        return float(cfg.commission_rate_override)
    # Historical reference-period runs through 2026-09-09. Keep the rate
    # configurable so later periods can use the published metals schedule.
    if _norm_ts(ts) < pd.Timestamp("2025-09-29T00:00:00Z"):
        return 0.000005
    return 0.000007


def _floating_pnl(pos: _Position, price: float, now: pd.Timestamp) -> float:
    if pos.remaining_fraction <= 1e-12:
        return 0.0
    direction_sign = 1.0 if pos.direction == "long" else -1.0
    return float(
        (float(price) - pos.entry_price)
        * direction_sign
        * pos.contract_size
        * pos.volume_lots
        * pos.remaining_fraction
    )


def _mark_equity(
    balance: float,
    active: dict[str, _Position],
    bid_price: float,
    ask_price: float,
    now: pd.Timestamp,
) -> float:
    total = float(balance)
    for pos in active.values():
        price = bid_price if pos.direction == "long" else ask_price
        total += _floating_pnl(pos, price, now)
    return total


def _close_fraction(
    pos: _Position,
    fraction: float,
    exit_price: float,
    exit_time: pd.Timestamp,
    balance_holder: dict[str, float],
    *,
    cfg: PortfolioBacktestConfig,
) -> None:
    close_frac = min(max(float(fraction), 0.0), pos.remaining_fraction)
    if close_frac <= 0:
        return

    direction_sign = 1.0 if pos.direction == "long" else -1.0
    gross = (
        (float(exit_price) - pos.entry_price)
        * direction_sign
        * pos.contract_size
        * pos.volume_lots
        * close_frac
    )

    rate = _commission_rate_for_timestamp(exit_time, cfg)
    commission = _commission(
        float(exit_price) * cfg.contract_size * pos.volume_lots * close_frac,
        rate,
    )
    costs = commission
    balance_holder["balance"] += gross - costs
    pos.realized_gross_pnl += gross
    pos.realized_costs += costs
    pos.remaining_fraction -= close_frac


def _trade_record(
    pos: _Position,
    exit_time: pd.Timestamp | pd.NaT,
    exit_price: float | None,
    resolution: str,
    status: str,
) -> dict[str, Any]:
    return {
        "setup_id": pos.setup_id,
        "strategy": pos.strategy,
        "direction": pos.direction,
        "entry_time": pos.entry_time,
        "exit_time": exit_time,
        "strategy_entry_price": pos.strategy_entry_price,
        "execution_entry_price": pos.entry_price,
        "logical_entry": pos.strategy_entry_price,
        "execution_entry": pos.entry_price,
        "logical_sl": pos.logical_stop,
        "execution_sl": pos.original_stop,
        "logical_tp": pos.logical_target,
        "execution_tp": pos.execution_target,
        "spread_points": pos.entry_spread_points,
        "risk_before_execution": pos.risk_before_execution,
        "slippage_price": pos.slippage_price,
        "entry_price": pos.entry_price,
        "exit_price": exit_price,
        "risk_amount": pos.risk_amount,
        "execution_risk_amount": (
            pos.risk_distance * pos.contract_size * pos.volume_lots
        ),
        "risk_fraction": pos.risk_fraction,
        "volume_lots": pos.volume_lots,
        "gross_pnl": pos.realized_gross_pnl,
        "costs": pos.realized_costs,
        "pnl": pos.realized_gross_pnl - pos.realized_costs,
        "status": status,
        "resolution": resolution,
        "tp1_hit": 1 in pos.target_hit,
        "tp2_hit": 2 in pos.target_hit,
        "tp3_hit": 3 in pos.target_hit,
        "stop_moved_to_be": pos.stop_moved_to_be,
        "remaining_fraction": pos.remaining_fraction,
    }


__all__ = ["PortfolioBacktestConfig", "simulate_portfolio_backtest"]
