from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import sleep
from typing import Any

import pandas as pd

from trading_system.fundamental.replay import (
    high_impact_exit_cutoffs,
    setup_reading_allowed,
    weekend_close_due,
)
from trading_system.strategy_v33.orchestrator import StrategyOrchestratorV33
from trading_system.strategy_v33.schema import TradePlanV33
from trading_system.strategy_v33.trend_following_breakout import (
    STRATEGY_NAME as TREND_FOLLOWING_BREAKOUT,
)
from trading_system.strategy_v33.trend_following_breakout import (
    TrendFollowingBreakoutConfig,
    d1_regime_table,
    generate_signals,
    h4_breakout_table,
    trail_stop,
)

from .audit import AuditLog
from .connection import MT5Connection
from .execution import MT5Executor
from .features import build_live_feature_layers
from .market_data import MarketDataConfig, MT5MarketData
from .news import LiveNewsFeed
from .risk import LiveRiskManager
from .state import ManagedPositionState, StateStore

STRATEGY_NAMES = {
    "price_action",
    "david_paul_reverse_divergence",
    TREND_FOLLOWING_BREAKOUT,
}
TFB_D1_HISTORY_BARS = 260


@dataclass(frozen=True)
class LiveConfig:
    symbol: str = "XAUUSD"
    risk_fraction: float = 0.01
    max_risk_fraction: float = 0.01
    max_total_open_risk: float | None = None
    magic: int = 332000
    deviation_points: int = 50
    poll_seconds: float = 2.0
    news_refresh_seconds: float = 30.0
    news_events_path: Path = Path(
        "data/processed/fundamental/news_events.parquet"
    )
    news_max_age_minutes: int = 30
    daily_context_path: Path = Path(
        "data/processed/fundamental/gdelt_daily_context.parquet"
    )
    mt5_server_timezone: str = "Europe/Athens"
    state_path: Path = Path("data/live_mt5/state.json")
    audit_path: Path = Path("data/live_mt5/audit.jsonl")
    dry_run: bool = True
    max_plan_age_minutes: int = 7
    market_data_counts: dict[str, int] | None = None
    market_timestamp_tolerance_seconds: int = 60


class LiveMT5Runner:
    """Execution loop around the existing Python V33 strategy methods.

    The research orchestrator run() is intentionally not called here because
    it also generates SMC, supply/demand, and regular-divergence outputs.
    Live trading calls only the three requested production strategy methods.
    """

    def __init__(
        self,
        connection: MT5Connection,
        config: LiveConfig | None = None,
    ) -> None:
        self.connection = connection
        self.config = config or LiveConfig()
        self.state_store = StateStore(self.config.state_path)
        self.audit = AuditLog(self.config.audit_path)
        self.news = LiveNewsFeed(
            self.config.news_events_path,
            self.config.news_max_age_minutes,
            self.config.daily_context_path,
        )
        self._last_news_refresh: pd.Timestamp | None = None
        self._started = False
        self._seen_external_tickets: set[int] = set()

    def _market_data(self) -> MT5MarketData:
        return MT5MarketData(
            self.connection.mt5,
            symbol=self.config.symbol,
            config=MarketDataConfig(
                self.config.market_data_counts,
                server_timezone=self.config.mt5_server_timezone,
            ),
        )

    def _executor(self) -> MT5Executor:
        return MT5Executor(
            self.connection.mt5,
            symbol=self.config.symbol,
            magic=self.config.magic,
            deviation_points=self.config.deviation_points,
            dry_run=self.config.dry_run,
        )

    def start(self) -> None:
        self.connection.ensure()
        self.state_store.load()
        self.audit.write(
            "startup",
            dry_run=self.config.dry_run,
            symbol=self.config.symbol,
            risk_fraction=self.config.risk_fraction,
        )
        self._reconcile_positions()

        # Safe startup: never interpret the latest already-completed historical
        # M5 bar as a fresh live signal after an empty/lost state file.
        if self.state_store.state.last_processed_m5 is None:
            m5 = self._market_data().fetch_completed("M5", count=2)
            if not m5.empty:
                latest = MT5MarketData.latest_timestamp(m5)
                self.state_store.state.last_processed_m5 = latest.isoformat()
                self.state_store.save()
                self.audit.write(
                    "startup_baseline_seeded",
                    last_processed_m5=latest,
                )
            else:
                self.audit.write("startup_baseline_unavailable")

        market_data = self._market_data()
        if self.state_store.state.last_processed_m1 is None:
            m1 = market_data.fetch_completed("M1", count=2)
            if not m1.empty:
                latest = MT5MarketData.latest_timestamp(m1)
                self.state_store.state.last_processed_m1 = latest.isoformat()
                self.state_store.save()
                self.audit.write(
                    "startup_m1_baseline_seeded",
                    last_processed_m1=latest,
                )

        if self.state_store.state.last_processed_tfb_h4_close is None:
            h4 = market_data.fetch_completed("H4")
            if not h4.empty:
                h4_table = h4_breakout_table(h4)
                latest = pd.Timestamp(h4_table["close_time"].iloc[-1])
                self.state_store.state.last_processed_tfb_h4_close = (
                    latest.isoformat()
                )
                self.state_store.save()
                self.audit.write(
                    "startup_tfb_baseline_seeded",
                    last_processed_tfb_h4_close=latest,
                )

        self._started = True

    def _now_utc(self) -> pd.Timestamp:
        return pd.Timestamp.now(tz="UTC")

    @staticmethod
    def _local_minute(now: pd.Timestamp) -> int:
        local = now.tz_convert("Europe/Skopje")
        return int(local.hour * 60 + local.minute)

    def _in_rollover(self, now: pd.Timestamp) -> bool:
        minute = self._local_minute(now)
        return minute >= 22 * 60 + 45 or minute < 15

    def _is_our_position(self, position: Any) -> bool:
        return (
            int(getattr(position, "magic", -1)) == int(self.config.magic)
            and str(getattr(position, "symbol", "")) == self.config.symbol
        )

    def _positions(self) -> list[Any]:
        return list(
            self.connection.mt5.positions_get(
                symbol=self.config.symbol
            )
            or []
        )

    def _reconcile_positions(self) -> None:
        positions = self._positions()
        live_by_ticket = {
            str(int(position.ticket)): position
            for position in positions
        }

        for ticket, tracked in list(
            self.state_store.state.positions.items()
        ):
            position = live_by_ticket.get(ticket)
            if position is None:
                self.audit.write(
                    "managed_position_closed_or_missing",
                    ticket=int(ticket),
                    setup_id=tracked.setup_id,
                )
                self.state_store.remove_position(int(ticket))
                continue

            changed: dict[str, float] = {}
            if (
                abs(
                    float(position.sl)
                    - float(tracked.last_seen_sl)
                )
                > 1e-9
            ):
                changed["sl"] = float(position.sl)
            if (
                abs(
                    float(position.tp)
                    - float(tracked.last_seen_tp)
                )
                > 1e-9
            ):
                changed["tp"] = float(position.tp)
            if (
                abs(
                    float(position.volume)
                    - float(tracked.volume)
                )
                > 1e-9
            ):
                changed["volume"] = float(position.volume)

            if changed:
                self.audit.write(
                    "managed_position_changed_externally",
                    ticket=int(ticket),
                    setup_id=tracked.setup_id,
                    changes=changed,
                )

            tracked.last_seen_sl = float(position.sl)
            tracked.last_seen_tp = float(position.tp)

        current_tickets = set(live_by_ticket)
        self._seen_external_tickets.intersection_update(
            int(ticket) for ticket in current_tickets
        )

        for position in positions:
            ticket = int(position.ticket)
            if str(ticket) in self.state_store.state.positions:
                continue

            if self._is_our_position(position):
                self.audit.write(
                    "managed_position_discovered",
                    ticket=ticket,
                    magic=int(getattr(position, "magic", -1)),
                    comment=str(getattr(position, "comment", "")),
                    volume=float(position.volume),
                    sl=float(position.sl),
                    tp=float(position.tp),
                )
            elif ticket not in self._seen_external_tickets:
                self.audit.write(
                    "external_position_detected",
                    ticket=ticket,
                    magic=int(getattr(position, "magic", -1)),
                    comment=str(getattr(position, "comment", "")),
                    volume=float(position.volume),
                    sl=float(position.sl),
                    tp=float(position.tp),
                )
                self._seen_external_tickets.add(ticket)

        self.state_store.save()

    def _rollover_maintenance(self, now: pd.Timestamp) -> None:
        rollover = self._in_rollover(now)
        positions = self._positions()
        executor = self._executor()

        for position in positions:
            ticket = int(position.ticket)
            tracked = self.state_store.state.positions.get(str(ticket))
            if tracked is None:
                continue

            if rollover:
                if (
                    tracked.rollover_saved_sl is None
                    and float(position.sl) > 0
                ):
                    tracked.rollover_saved_sl = float(position.sl)
                    self.state_store.save()

                if float(position.sl) > 0:
                    result = executor.modify_position(
                        ticket=ticket,
                        sl=None,
                        tp=float(position.tp),
                    )
                    self.audit.write(
                        "rollover_sl_remove",
                        ticket=ticket,
                        success=result.success,
                        retcode=result.retcode,
                        comment=result.comment,
                    )
                    if result.success:
                        tracked.last_seen_sl = 0.0
                        self.state_store.save()

            elif (
                tracked.rollover_saved_sl is not None
                and float(position.sl) <= 0
            ):
                result = executor.modify_position(
                    ticket=ticket,
                    sl=float(tracked.rollover_saved_sl),
                    tp=float(position.tp),
                )
                self.audit.write(
                    "rollover_sl_restore",
                    ticket=ticket,
                    restore_sl=float(tracked.rollover_saved_sl),
                    success=result.success,
                    retcode=result.retcode,
                    comment=result.comment,
                )
                if result.success:
                    tracked.last_seen_sl = float(tracked.rollover_saved_sl)
                    tracked.rollover_saved_sl = None
                    self.state_store.save()

    def _weekend_force_close(self, now: pd.Timestamp) -> None:
        """Flatten all bot-managed positions at the Friday weekend boundary."""
        if not weekend_close_due(now, close_minute=22 * 60 + 45):
            return

        executor = self._executor()
        for position in self._positions():
            if not self._is_our_position(position):
                continue
            ticket = int(position.ticket)
            tracked = self.state_store.state.positions.get(str(ticket))
            if tracked is None:
                self.audit.write(
                    "weekend_position_without_state",
                    ticket=ticket,
                    action="close",
                )
            result = executor.close_position(ticket=ticket)
            self.audit.write(
                "weekend_force_close",
                ticket=ticket,
                setup_id=(tracked.setup_id if tracked is not None else None),
                timestamp=now,
                success=result.success,
                retcode=result.retcode,
                comment=result.comment,
            )

    def _news_force_close(
        self,
        now: pd.Timestamp,
        news_events: pd.DataFrame,
    ) -> None:
        cutoffs = high_impact_exit_cutoffs(
            news_events,
            pre_exit_minutes=3,
        )
        if not cutoffs:
            return

        executor = self._executor()

        for position in self._positions():
            ticket = int(position.ticket)
            tracked = self.state_store.state.positions.get(str(ticket))
            if tracked is None:
                continue

            opened = pd.Timestamp(tracked.entry_time)

            for cutoff, reason in cutoffs:
                event_time = pd.Timestamp(cutoff) + pd.Timedelta(minutes=3)

                # Setup reading is blocked during T-15..T+15, so any managed
                # position still open at T-3 was already open when the lock began.
                if opened < event_time and now >= pd.Timestamp(cutoff):
                    result = executor.close_position(ticket=ticket)
                    self.audit.write(
                        "news_force_close",
                        ticket=ticket,
                        setup_id=tracked.setup_id,
                        entry_time=opened,
                        event_time=event_time,
                        cutoff=cutoff,
                        reason=reason,
                        success=result.success,
                        retcode=result.retcode,
                        comment=result.comment,
                    )
                    break

    def _new_plans(
        self,
        frames: dict[str, pd.DataFrame],
        features: dict[str, pd.DataFrame],
        latest_m5: pd.Timestamp,
        diagnostics: dict[str, Any] | None = None,
    ) -> list[TradePlanV33]:
        orchestrator = StrategyOrchestratorV33(
            risk_fraction=self.config.risk_fraction,
            default_reward_r=2.0,
        )
        plans: list[TradePlanV33] = []
        diag = diagnostics if diagnostics is not None else {}

        _, pa_plans = orchestrator.price_action(
            frames["H1"],
            frames["M15"],
            frames["M5"],
            d1=frames["D1"],
            h4=frames["H4"],
            pa_h1=features.get("price_action_H1"),
            pa_m15=features.get("price_action_M15"),
            pa_m5=features.get("price_action_M5"),
            trend_h1=features.get("trendlines_H1"),
            zones_h1=features.get("supply_demand_H1"),
        )
        plans.extend(pa_plans)
        diag["price_action_generated"] = len(pa_plans)

        _, dp_plans = orchestrator.david_paul(
            frames["M15"],
            frames["M5"],
            d1=frames["D1"],
            h4=frames["H4"],
            h1=frames["H1"],
        )
        plans.extend(dp_plans)
        diag["david_paul_reverse_divergence_generated"] = len(dp_plans)

        filtered = [
            plan
            for plan in plans
            if plan.strategy in STRATEGY_NAMES
            and pd.Timestamp(plan.entry_time) == latest_m5
        ]
        diag["price_action_latest"] = sum(
            p.strategy == "price_action" for p in filtered
        )
        diag["david_paul_reverse_divergence_latest"] = sum(
            p.strategy == "david_paul_reverse_divergence" for p in filtered
        )

        for strategy in STRATEGY_NAMES:
            strategy_plans = [
                p for p in plans if p.strategy == strategy
            ]
            diag[f"{strategy}_most_recent_entry"] = (
                max(
                    pd.Timestamp(p.entry_time)
                    for p in strategy_plans
                )
                if strategy_plans
                else None
            )

        diag["total_generated"] = len(plans)
        diag["total_latest"] = len(filtered)

        return sorted(
            filtered,
            key=lambda plan: (
                pd.Timestamp(plan.entry_time),
                plan.strategy,
                plan.setup_id,
            ),
        )

    def _new_tfb_plans(
        self,
        d1: pd.DataFrame,
        h4: pd.DataFrame,
        *,
        start_after: pd.Timestamp,
        end_at: pd.Timestamp,
    ) -> tuple[list[TradePlanV33], dict[str, int]]:
        config = TrendFollowingBreakoutConfig(
            risk_fraction=self.config.risk_fraction,
            max_total_open_risk=None,
            max_open_positions=None,
            entry_locks_enabled=False,
        )
        d1_table = d1_regime_table(d1, config)
        h4_table = h4_breakout_table(h4, config)
        signals, stats = generate_signals(
            d1_table,
            h4_table,
            start=start_after + pd.Timedelta(1, unit="ns"),
            end=end_at + pd.Timedelta(1, unit="ns"),
        )

        plans: list[TradePlanV33] = []
        for signal in signals.to_dict("records"):
            direction = (
                "bullish" if str(signal["direction"]) == "long" else "bearish"
            )
            entry = float(signal["signal_close"])
            atr = float(signal["atr"])
            stop_distance = config.initial_stop_atr * atr
            stop = entry - stop_distance if direction == "bullish" else entry + stop_distance
            signal_time = pd.Timestamp(signal["signal_time"])
            plans.append(
                TradePlanV33(
                    setup_id=str(signal["signal_id"]),
                    strategy=TREND_FOLLOWING_BREAKOUT,
                    direction=direction,
                    entry_time=signal_time,
                    entry_price=entry,
                    stop_price=stop,
                    target_price=None,
                    reward_r=0.0,
                    stop_basis="two_h4_atr",
                    target_basis="atr_trailing_stop",
                    metadata={
                        "atr": atr,
                        "signal_available_time": signal_time.isoformat(),
                        "trailing_extreme": entry,
                        "d1_regime": signal["d1_regime"],
                        "h4_open_time": pd.Timestamp(
                            signal["h4_open_time"]
                        ).isoformat(),
                    },
                )
            )
        return plans, stats

    def _manage_tfb_trailing_stops(
        self,
        bar: pd.Series,
        h4_atr: pd.DataFrame,
    ) -> None:
        timestamp = pd.Timestamp(bar["timestamp"])
        usable_atr = h4_atr[
            (h4_atr["close_time"] <= timestamp) & h4_atr["atr"].notna()
        ]
        if usable_atr.empty:
            return
        atr = float(usable_atr.iloc[-1]["atr"])
        if not (atr > 0):
            return

        positions = {
            str(int(position.ticket)): position
            for position in self._positions()
        }
        executor = self._executor()
        changed = False
        for ticket_key, tracked in self.state_store.state.positions.items():
            if tracked.strategy != TREND_FOLLOWING_BREAKOUT:
                continue
            position = positions.get(ticket_key)
            if position is None:
                continue
            current_sl = float(getattr(position, "sl", 0.0) or 0.0)
            if current_sl <= 0:
                continue

            direction = (
                "long" if tracked.direction == "bullish" else "short"
            )
            extreme = tracked.trailing_extreme
            if extreme is None:
                extreme = float(tracked.entry_price)
            extreme = (
                max(float(extreme), float(bar["high"]))
                if direction == "long"
                else min(float(extreme), float(bar["low"]))
            )
            candidate = trail_stop(
                direction,
                current_sl,
                extreme,
                atr,
                TrendFollowingBreakoutConfig().trail_atr,
            )
            improves = (
                candidate > current_sl
                if direction == "long"
                else candidate < current_sl
            )
            tracked.trailing_extreme = extreme
            if improves:
                result = executor.modify_position(
                    ticket=int(ticket_key),
                    sl=candidate,
                    tp=float(getattr(position, "tp", 0.0) or 0.0),
                )
                self.audit.write(
                    "tfb_trailing_stop_update",
                    ticket=int(ticket_key),
                    setup_id=tracked.setup_id,
                    previous_sl=current_sl,
                    candidate_sl=candidate,
                    atr=atr,
                    extreme=extreme,
                    success=result.success,
                    retcode=result.retcode,
                    comment=result.comment,
                )
                if result.success:
                    tracked.stop_price = candidate
                    tracked.last_seen_sl = candidate
            changed = True
        if changed:
            self.state_store.save()

    def _process_tfb_m1_cycle(
        self,
        market_data: MT5MarketData,
        now: pd.Timestamp,
        news_events: pd.DataFrame,
    ) -> None:
        recent_m1 = market_data.fetch_completed("M1", count=3)
        if recent_m1.empty:
            self.audit.write("tfb_m1_data_unavailable")
            return

        latest_m1 = MT5MarketData.latest_timestamp(recent_m1)
        if latest_m1 > now + pd.Timedelta(
            seconds=max(0, int(self.config.market_timestamp_tolerance_seconds))
        ):
            self.audit.write(
                "tfb_market_timestamp_in_future",
                m1_bar=latest_m1,
                now_utc=now,
            )
            return
        last_m1_raw = self.state_store.state.last_processed_m1
        if last_m1_raw is None:
            self.state_store.state.last_processed_m1 = latest_m1.isoformat()
            self.state_store.save()
            self.audit.write(
                "tfb_m1_baseline_seeded",
                last_processed_m1=latest_m1,
            )
            return

        last_m1 = pd.Timestamp(last_m1_raw)
        if latest_m1 <= last_m1:
            return

        bars = recent_m1[recent_m1["timestamp"] > last_m1].copy()
        if not bars.empty and (
            pd.Timestamp(bars["timestamp"].iloc[0])
            > last_m1 + pd.Timedelta(minutes=1)
        ):
            bars = market_data.fetch_range(
                "M1",
                (last_m1 + pd.Timedelta(minutes=1)).to_pydatetime(),
                now.to_pydatetime(),
            )
            if bars.empty:
                return
            bars = bars[bars["timestamp"] > last_m1]
        bars = bars[
            pd.to_datetime(bars["timestamp"], utc=True)
            + pd.Timedelta(minutes=1)
            <= now
        ].copy()
        if bars.empty:
            return

        d1_count = max(
            TFB_D1_HISTORY_BARS,
            int((self.config.market_data_counts or {}).get("D1", 120)),
        )
        d1 = market_data.fetch_completed("D1", count=d1_count)
        h4 = market_data.fetch_completed("H4")
        if d1.empty or h4.empty:
            self.audit.write(
                "tfb_context_data_unavailable",
                d1_rows=len(d1),
                h4_rows=len(h4),
            )
            return

        config = TrendFollowingBreakoutConfig(
            risk_fraction=self.config.risk_fraction,
            max_total_open_risk=None,
            max_open_positions=None,
            entry_locks_enabled=False,
        )
        h4_table = h4_breakout_table(h4, config)
        h4_atr = h4_table[["close_time", "atr"]]
        for _, bar in bars.iterrows():
            self._manage_tfb_trailing_stops(bar, h4_atr)
            self.state_store.state.last_processed_m1 = pd.Timestamp(
                bar["timestamp"]
            ).isoformat()
            self.state_store.save()

        latest_h4_close = pd.Timestamp(h4_table["close_time"].iloc[-1])
        last_h4_raw = self.state_store.state.last_processed_tfb_h4_close
        if last_h4_raw is None:
            self.state_store.state.last_processed_tfb_h4_close = (
                latest_h4_close.isoformat()
            )
            self.state_store.save()
            self.audit.write(
                "tfb_h4_baseline_seeded",
                last_processed_tfb_h4_close=latest_h4_close,
            )
            return

        last_h4_close = pd.Timestamp(last_h4_raw)
        if latest_h4_close <= last_h4_close:
            return
        if not self.news.is_ready(now):
            self.audit.write(
                "tfb_entries_skipped_news_data_not_ready",
                path=str(self.news.path),
                max_age_minutes=self.news.max_age_minutes,
            )
            return

        d1_table = d1_regime_table(d1, config)
        plans, stats = self._new_tfb_plans(
            d1,
            h4,
            start_after=last_h4_close,
            end_at=latest_h4_close,
        )
        self.audit.write(
            "tfb_signal_cycle",
            latest_h4_close=latest_h4_close,
            d1_bars=len(d1_table),
            h4_bars=len(h4_table),
            plans_found=len(plans),
            **stats,
        )
        for plan in plans:
            self._execute_plan(plan, now, news_events)

        self.state_store.state.last_processed_tfb_h4_close = (
            latest_h4_close.isoformat()
        )
        self.state_store.save()

    def _execute_plan(
        self,
        plan: TradePlanV33,
        now: pd.Timestamp,
        news_events: pd.DataFrame,
    ) -> None:
        if plan.setup_id in self.state_store.state.executed_setups:
            self.audit.write(
                "duplicate_setup_skipped",
                setup_id=plan.setup_id,
                strategy=plan.strategy,
            )
            return

        plan_metadata = getattr(plan, "metadata", {})
        signal_available_time = pd.Timestamp(
            plan_metadata.get(
                "signal_available_time",
                pd.Timestamp(plan.entry_time) + pd.Timedelta(minutes=5),
            )
        )
        signal_allowed, signal_reason = setup_reading_allowed(
            signal_available_time,
            news_events,
        )
        now_allowed, now_reason = setup_reading_allowed(
            now,
            news_events,
        )

        if not signal_allowed or not now_allowed:
            self.audit.write(
                "entry_gate_blocked",
                setup_id=plan.setup_id,
                strategy=plan.strategy,
                signal_available_time=signal_available_time,
                signal_reason=signal_reason,
                now_reason=now_reason,
            )
            return

        age_minutes = max(
            0.0,
            (
                now - pd.Timestamp(plan.entry_time)
            ).total_seconds()
            / 60.0,
        )
        if age_minutes > float(self.config.max_plan_age_minutes):
            self.audit.write(
                "stale_plan_skipped",
                setup_id=plan.setup_id,
                age_minutes=age_minutes,
            )
            return

        risk = LiveRiskManager(
            self.connection.mt5,
            self.config.symbol,
            risk_fraction=self.config.risk_fraction,
            max_risk_fraction=self.config.max_risk_fraction,
            max_total_open_risk=self.config.max_total_open_risk,
        )
        decision = risk.decide(
            entry_price=float(plan.entry_price),
            stop_price=float(plan.stop_price),
            target_price=(
                None
                if plan.target_price is None
                else float(plan.target_price)
            ),
            direction=plan.direction,
            positions=self._positions(),
        )
        self.audit.write(
            "risk_decision",
            setup_id=plan.setup_id,
            strategy=plan.strategy,
            allowed=decision.allowed,
            volume=decision.volume,
            risk_amount=decision.risk_amount,
            estimated_total_open_risk=decision.estimated_total_open_risk,
            logical_entry=float(plan.entry_price),
            execution_entry=decision.execution_entry_price,
            logical_sl=float(plan.stop_price),
            execution_sl=decision.execution_stop_price,
            logical_tp=plan.target_price,
            execution_tp=decision.execution_target_price,
            spread_points=decision.spread_points,
            risk_before_execution=decision.risk_before_execution,
            requested_volume=decision.volume,
            reason=decision.reason,
        )
        if not decision.allowed:
            return

        snapshot = self.news.fundamental_snapshot(now)
        self.audit.write(
            "fundamental_context",
            setup_id=plan.setup_id,
            strategy=plan.strategy,
            available=snapshot.available,
            gold_bias=snapshot.gold_bias,
            usd_bias=snapshot.usd_bias,
            macro_confidence=snapshot.macro_confidence,
            macro_conflict=snapshot.macro_conflict,
            news_lock_active=snapshot.news_lock_active,
        )

        result = self._executor().market_entry(
            setup_id=plan.setup_id,
            strategy=plan.strategy,
            direction=plan.direction,
            volume=decision.volume,
            stop_price=float(decision.execution_stop_price),
            target_price=decision.execution_target_price,
            executable_entry_price=float(decision.execution_entry_price),
        )
        self.audit.write(
            "order_result",
            setup_id=plan.setup_id,
            strategy=plan.strategy,
            success=result.success,
            retcode=result.retcode,
            order_ticket=result.order_ticket,
            deal_ticket=result.deal_ticket,
            comment=result.comment,
            logical_entry=float(plan.entry_price),
            requested_execution_entry=decision.execution_entry_price,
            logical_sl=float(plan.stop_price),
            execution_sl=decision.execution_stop_price,
            logical_tp=plan.target_price,
            execution_tp=decision.execution_target_price,
            spread_points=decision.spread_points,
            slippage_price=(
                abs(float(result.raw.price) - float(decision.execution_entry_price))
                if getattr(result.raw, "price", None) is not None
                else None
            ),
            actual_executed_volume=getattr(result.raw, "volume", None),
        )
        if not result.success:
            return

        self.state_store.mark_setup_executed(
            plan.setup_id,
            {
                "strategy": plan.strategy,
                "direction": plan.direction,
                "entry_time": str(plan.entry_time),
                "logical_entry": float(plan.entry_price),
                "execution_entry": decision.execution_entry_price,
                "logical_sl": float(plan.stop_price),
                "execution_sl": decision.execution_stop_price,
                "logical_tp": plan.target_price,
                "execution_tp": decision.execution_target_price,
                "spread_points": decision.spread_points,
                "risk_before_execution": decision.risk_before_execution,
                "slippage_price": (
                    abs(float(result.raw.price) - float(decision.execution_entry_price))
                    if getattr(result.raw, "price", None) is not None
                    else None
                ),
                "requested_volume": float(decision.volume),
                "actual_executed_volume": getattr(
                    result.raw, "volume", None
                ),
                "order_ticket": result.order_ticket,
                "deal_ticket": result.deal_ticket,
            },
        )

        if not self.config.dry_run:
            for _ in range(4):
                positions_now = self._positions()
                managed = [
                    position
                    for position in positions_now
                    if self._is_our_position(position)
                    and (
                        result.order_ticket is None
                        or int(getattr(position, "ticket", 0))
                        == int(result.order_ticket)
                        or str(
                            getattr(position, "comment", "")
                        ).endswith(str(plan.setup_id)[-18:])
                    )
                ]

                if managed:
                    position = managed[-1]
                    entry_time = MT5MarketData.mt5_time_to_utc(
                        int(position.time),
                        self.config.mt5_server_timezone,
                    )
                    self.state_store.register_position(
                        ManagedPositionState(
                            ticket=int(position.ticket),
                            setup_id=plan.setup_id,
                            strategy=plan.strategy,
                            direction=plan.direction,
                            entry_time=entry_time.isoformat(),
                            entry_price=float(position.price_open),
                            volume=float(position.volume),
                            stop_price=float(decision.execution_stop_price),
                            target_price=float(
                                decision.execution_target_price or 0.0
                            ),
                            trailing_extreme=(
                                float(position.price_open)
                                if plan.strategy == TREND_FOLLOWING_BREAKOUT
                                else None
                            ),
                            last_seen_sl=float(position.sl),
                            last_seen_tp=float(position.tp),
                        )
                    )
                    break

                sleep(0.25)

        self.state_store.save()

    def run_once(self) -> None:
        self.connection.ensure()
        now = self._now_utc()

        if (
            self._last_news_refresh is None
            or (
                now - self._last_news_refresh
            ).total_seconds()
            >= self.config.news_refresh_seconds
        ):
            self.news.refresh(now)
            self._last_news_refresh = now

        news_events = self.news.events(now)
        self._reconcile_positions()
        self._weekend_force_close(now)
        self._rollover_maintenance(now)
        self._news_force_close(now, news_events)

        # Poll only the completed M5 stream on every short cycle. The heavier
        # D1/H4/H1/M15/M5 fetch and feature rebuild happen only when a new
        # completed M5 bar is available.
        market_data = self._market_data()
        m5_probe = market_data.fetch_completed("M5", count=2)
        latest_m5 = MT5MarketData.latest_timestamp(m5_probe)

        # Fail closed if normalized MT5 market data is ahead of the local UTC
        # clock. A future completed bar is a timestamp normalization/feed
        # integrity failure, not a valid trading signal.
        future_tolerance = pd.Timedelta(
            seconds=max(0, int(self.config.market_timestamp_tolerance_seconds))
        )
        if latest_m5 > now + future_tolerance:
            self.audit.write(
                "market_timestamp_in_future",
                m5_bar=latest_m5,
                now_utc=now,
                delta_seconds=(latest_m5 - now).total_seconds(),
                tolerance_seconds=int(
                    self.config.market_timestamp_tolerance_seconds
                ),
            )
            return

        # Recover safely from a persisted state created while the old
        # timestamp conversion was wrong. Never evaluate a market bar that
        # is older than a known-ahead state; clamp the state to the current
        # validated completed bar and wait for the next fresh bar.
        state_raw = self.state_store.state.last_processed_m5
        if state_raw is not None:
            state_ts = pd.Timestamp(state_raw)
            if state_ts > latest_m5:
                self.audit.write(
                    "state_ahead_of_market_data",
                    state_last_processed_m5=state_ts,
                    latest_m5=latest_m5,
                    delta_seconds=(state_ts - latest_m5).total_seconds(),
                )
                self.state_store.state.last_processed_m5 = (
                    latest_m5.isoformat()
                )
                self.state_store.save()
                return

        self._process_tfb_m1_cycle(
            market_data,
            now,
            news_events,
        )

        if (
            self.state_store.state.last_processed_m5
            == latest_m5.isoformat()
        ):
            return

        # Fail closed for new entries when the normalized news source is not
        # fresh enough to support the configured high-impact gate.
        if not self.news.is_ready(now):
            self.audit.write(
                "news_data_not_ready",
                path=str(self.news.path),
                max_age_minutes=self.news.max_age_minutes,
            )
            return

        # Do not even evaluate strategy/setup generation while the repository
        # session/news gate says reading is blocked. This keeps the live
        # semantics aligned with "setup reading disabled", not merely
        # "order submission disabled".
        reading_allowed, reading_reason = setup_reading_allowed(
            now,
            news_events,
        )
        if not reading_allowed:
            self.audit.write(
                "strategy_reading_blocked",
                reason=reading_reason,
                timestamp=now,
            )
            return

        frames = market_data.fetch_all()
        latest_m5 = MT5MarketData.latest_timestamp(frames["M5"])
        if (
            self.state_store.state.last_processed_m5
            == latest_m5.isoformat()
        ):
            return

        features = build_live_feature_layers(frames)
        strategy_diagnostics: dict[str, Any] = {}
        plans = self._new_plans(
            frames,
            features,
            latest_m5,
            diagnostics=strategy_diagnostics,
        )

        self.audit.write(
            "strategy_cycle",
            m5_bar=latest_m5,
            plans_found=len(plans),
            strategies=sorted(
                {plan.strategy for plan in plans}
            ),
            **strategy_diagnostics,
        )

        for plan in plans:
            self._execute_plan(plan, now, news_events)

        self.state_store.state.last_processed_m5 = latest_m5.isoformat()
        self.state_store.save()

    def run_forever(self) -> None:
        if not self._started:
            self.start()

        while True:
            try:
                self.run_once()
            except KeyboardInterrupt:
                self.audit.write("shutdown_requested")
                raise
            except Exception as exc:
                self.audit.write(
                    "runtime_error",
                    error_type=type(exc).__name__,
                    error=str(exc),
                    mt5_last_error=str(self.connection.last_error()),
                )
            sleep(max(0.25, float(self.config.poll_seconds)))


__all__ = [
    "STRATEGY_NAMES",
    "LiveConfig",
    "LiveMT5Runner",
]
