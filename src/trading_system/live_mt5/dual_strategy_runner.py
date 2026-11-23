from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from time import sleep
from typing import Any

import pandas as pd

from trading_system.fundamental.replay import (
    high_impact_exit_cutoffs,
    setup_reading_allowed,
)
from trading_system.strategy_v33.orchestrator import StrategyOrchestratorV33
from trading_system.strategy_v33.schema import TradePlanV33
from trading_system.strategy_v33.trend_following_breakout import (
    TrendFollowingBreakoutConfig,
    attach_fundamental_context,
    d1_regime_table,
    generate_signals,
    h4_breakout_table,
    trail_stop,
)

from .account_profiles import (
    AccountProfileError,
    validate_account_profile,
    validate_order_permissions,
)
from .audit import AuditLog
from .broker_clock import BrokerClock, BrokerClockSnapshot
from .connection import MT5Connection
from .execution import MT5Executor
from .market_data import (
    DEFAULT_LIVE_COUNTS,
    MT5MarketData,
    MarketDataConfig,
    MT5_TIMESTAMP_MODE_BROKER_WALL_CLOCK,
    validate_server_timezone,
    validate_timestamp_mode,
)
from .news import LiveNewsFeed
from .risk import LiveRiskManager
from .state import LiveState, ManagedPositionState, StateStore
from .symbol_resolver import resolve_gold_usd_symbol


STRATEGY_NAMES = {
    "trend_following_breakout",
    "david_paul_reverse_divergence",
}


@dataclass(frozen=True)
class LiveConfig:
    symbol: str = "XAUUSD"
    account_profile: str = "demo"
    risk_fraction: float = 0.005
    max_risk_fraction: float = 0.01
    max_total_open_risk: float = 0.04
    magic: int = 332000
    deviation_points: int = 50
    poll_seconds: float = 2.0
    news_refresh_seconds: float = 30.0
    news_events_path: Path = Path("data/processed/fundamental/news_events.parquet")
    news_max_age_minutes: int = 30
    daily_context_path: Path = Path("data/processed/fundamental/gdelt_daily_context.parquet")
    mt5_server_timezone: str = "ICMarkets"
    state_path: Path = Path("data/live_mt5/state.json")
    audit_path: Path = Path("data/live_mt5/audit.jsonl")
    dry_run: bool = True
    max_plan_age_minutes: int = 7
    market_data_counts: dict[str, int] | None = None
    market_timestamp_tolerance_seconds: int = 60
    tfb_max_open_positions: int = 1
    auto_resolve_gold_symbol: bool = False
    mt5_timestamp_mode: str = MT5_TIMESTAMP_MODE_BROKER_WALL_CLOCK

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "mt5_timestamp_mode", validate_timestamp_mode(self.mt5_timestamp_mode)
        )
        object.__setattr__(
            self, "mt5_server_timezone", validate_server_timezone(self.mt5_server_timezone)
        )
        if str(self.account_profile).strip().casefold() not in {"demo", "live", "funded"}:
            raise ValueError("account_profile must be one of: demo, live, funded")
        if not 0 < self.risk_fraction <= self.max_risk_fraction <= 0.01:
            raise ValueError("risk_fraction must be positive and no greater than the 1% hard cap")
        if self.max_total_open_risk < self.risk_fraction or self.max_total_open_risk > 1.0:
            raise ValueError("max_total_open_risk must be >= per-trade risk and <= 100%")
        if self.tfb_max_open_positions < 1:
            raise ValueError("tfb_max_open_positions must be at least one")


class LiveMT5Runner:
    """MT5 live bridge for TrendFollowingBreakout + David Paul Reverse.

    Strategy rules are reused from the research implementation. The live wrapper
    adds broker-aware sizing/execution, durable state, news/session guards,
    persistent SL management and Friday flattening. It does not remove SL at
    daily rollover.
    """

    def __init__(self, connection: MT5Connection, config: LiveConfig | None = None) -> None:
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
        self._broker_clock: BrokerClock | None = None
        self._last_broker_clock_status: tuple[bool, bool, str | None] | None = None
        self._last_account_audit_identity: tuple[int, str, str] | None = None
        self._started = False
        self._seen_external_tickets: set[int] = set()

    def _market_data(self) -> MT5MarketData:
        counts = {
            **DEFAULT_LIVE_COUNTS,
            **(self.config.market_data_counts or {}),
        }
        return MT5MarketData(
            self.connection.mt5,
            symbol=self.config.symbol,
            config=MarketDataConfig(
                counts,
                server_timezone=self.config.mt5_server_timezone,
                timestamp_mode=self.config.mt5_timestamp_mode,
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

    def _verify_account_profile(self) -> None:
        mt5 = self.connection.mt5
        account = mt5.account_info()
        if account is None:
            raise RuntimeError(f"Cannot verify MT5 account: {mt5.last_error()}")

        selected_profile = str(self.config.account_profile).strip().casefold()
        try:
            assessment = validate_account_profile(
                selected_profile,
                getattr(account, "trade_mode", None),
                mt5,
                dry_run=self.config.dry_run,
            )
        except AccountProfileError as exc:
            prefix = (
                "DEMO SAFETY STOP"
                if selected_profile == "demo"
                else "ACCOUNT PROFILE SAFETY STOP"
            )
            raise RuntimeError(f"{prefix}: {exc}") from exc

        # The --live switch is the explicit order-submission opt-in. Before
        # accepting it, verify both account-level EA permissions and terminal
        # AutoTrading/Python API permissions. Dry-run profile validation stays
        # read-only and does not require these switches to be enabled.
        if not self.config.dry_run:
            try:
                terminal = mt5.terminal_info()
                validate_order_permissions(account, terminal)
            except AccountProfileError as exc:
                raise RuntimeError(
                    f"ORDER SUBMISSION SAFETY STOP: {exc}"
                ) from exc

        login_raw = getattr(account, "login", None)
        login = int(login_raw) if login_raw is not None else None
        server_raw = getattr(account, "server", None)
        server = str(server_raw) if server_raw else None
        stored = self.state_store.state

        if login is None or not server:
            raise RuntimeError("ACCOUNT PROFILE SAFETY STOP: MT5 account identity is unavailable.")

        if stored.account_login is not None and login != stored.account_login:
            raise RuntimeError(
                "ACCOUNT IDENTITY SAFETY STOP: the MT5 login differs from the saved account."
            )
        if stored.account_server is not None and server != stored.account_server:
            raise RuntimeError(
                "ACCOUNT IDENTITY SAFETY STOP: the MT5 server differs from the saved account."
            )
        if (
            stored.account_profile is not None
            and selected_profile != stored.account_profile
        ):
            raise RuntimeError(
                "ACCOUNT PROFILE SAFETY STOP: selected profile "
                f"{selected_profile!r} differs from the state-pinned profile "
                f"{stored.account_profile!r}."
            )

        identity_changed = False
        if stored.account_login is None:
            stored.account_login = login
            identity_changed = True
        if stored.account_server is None:
            stored.account_server = server
            identity_changed = True
        if stored.account_profile is None:
            stored.account_profile = selected_profile
            identity_changed = True
        if identity_changed:
            self.state_store.save()

        verified_identity = (login, server, selected_profile)
        if self._last_account_audit_identity != verified_identity:
            event_name = (
                "demo_account_verified"
                if selected_profile == "demo"
                else "account_profile_verified"
            )
            self.audit.write(
                event_name,
                account_profile=selected_profile,
                observed_mt5_mode=assessment.observed_mode_name,
                account_mode=assessment.observed_mode,
                login=login,
                server=server,
                current_equity=float(getattr(account, "equity", 0.0) or 0.0),
                dry_run=self.config.dry_run,
            )
            self._last_account_audit_identity = verified_identity

    def _verify_demo_account(self) -> None:
        """Backward-compatible private hook; verification follows configured profile."""
        self._verify_account_profile()

    def _ensure_broker_clock(self) -> BrokerClock:
        if self._broker_clock is None:
            self._broker_clock = BrokerClock(
                self.connection.mt5,
                symbol=self.config.symbol,
                server_timezone=self.config.mt5_server_timezone,
                timestamp_mode=self.config.mt5_timestamp_mode,
            )
        return self._broker_clock

    def _record_broker_clock_status(self, snapshot: BrokerClockSnapshot) -> None:
        status = (snapshot.ready, snapshot.fresh, snapshot.reason)
        if status == self._last_broker_clock_status:
            return
        self._last_broker_clock_status = status
        self.audit.write(
            "broker_clock_status",
            ready=snapshot.ready,
            fresh=snapshot.fresh,
            now_utc=snapshot.now_utc,
            last_tick_utc=snapshot.last_tick_utc,
            tick_age_seconds=snapshot.tick_age_seconds,
            reason=snapshot.reason,
        )

    def _prime_broker_clock(self) -> BrokerClockSnapshot:
        snapshot = self._ensure_broker_clock().prime()
        self._record_broker_clock_status(snapshot)
        return snapshot

    def _poll_broker_clock(self) -> BrokerClockSnapshot:
        snapshot = self._ensure_broker_clock().poll()
        self._record_broker_clock_status(snapshot)
        return snapshot

    def _verify_broker_time_profile(self) -> None:
        """Pin timestamp interpretation and broker timezone to the account state."""
        selected_mode = self.config.mt5_timestamp_mode
        selected_timezone = self.config.mt5_server_timezone
        stored = self.state_store.state

        if (
            stored.broker_timestamp_mode is not None
            and stored.broker_timestamp_mode != selected_mode
        ):
            raise RuntimeError(
                "BROKER TIME SAFETY STOP: selected timestamp mode "
                f"{selected_mode!r} differs from state-pinned mode "
                f"{stored.broker_timestamp_mode!r}. Review and migrate state explicitly."
            )
        if (
            stored.broker_server_timezone is not None
            and stored.broker_server_timezone != selected_timezone
        ):
            raise RuntimeError(
                "BROKER TIME SAFETY STOP: selected server timezone "
                f"{selected_timezone!r} differs from state-pinned timezone "
                f"{stored.broker_server_timezone!r}. Review and migrate state explicitly."
            )

        changed = False
        if stored.broker_timestamp_mode is None:
            stored.broker_timestamp_mode = selected_mode
            changed = True
        if stored.broker_server_timezone is None:
            stored.broker_server_timezone = selected_timezone
            changed = True
        if changed:
            self.state_store.save()

        self.audit.write(
            "broker_time_profile_verified",
            timestamp_mode=selected_mode,
            server_timezone=selected_timezone,
            canonical_timezone="UTC",
        )

    def start(self) -> None:
        self.connection.ensure()
        self.state_store.load()
        self._verify_demo_account()
        self._verify_broker_time_profile()

        # Automatic symbol selection is explicitly opt-in. Keep the resolved
        # symbol pinned to this account state so a later broker catalogue change
        # cannot silently redirect a running deployment to another instrument.
        pinned_symbol = self.state_store.state.resolved_symbol
        if self.config.auto_resolve_gold_symbol:
            mt5 = self.connection.mt5
            resolution = resolve_gold_usd_symbol(mt5)
            if pinned_symbol is not None and pinned_symbol != resolution.symbol:
                raise RuntimeError(
                    "GOLD SYMBOL SAFETY STOP: automatic resolution selected "
                    f"{resolution.symbol}, but state pins {pinned_symbol}. "
                    "Review the account/symbol change and use an explicit symbol override."
                )
            if self.state_store.state.positions and resolution.symbol != self.config.symbol:
                raise RuntimeError(
                    "GOLD SYMBOL SAFETY STOP: managed positions exist while automatic "
                    "resolution would change the configured symbol. Reconcile/close the "
                    "existing positions or keep the current explicit symbol."
                )
            for accessor_name in ("positions_get", "orders_get"):
                accessor = getattr(mt5, accessor_name, None)
                if not callable(accessor):
                    raise RuntimeError(
                        "GOLD SYMBOL SAFETY STOP: MT5 cannot verify existing "
                        f"positions/orders through {accessor_name}()."
                    )
                existing = accessor()
                if existing is None:
                    raise RuntimeError(
                        "GOLD SYMBOL SAFETY STOP: unable to inspect existing "
                        f"positions/orders through {accessor_name}(): {mt5.last_error()}"
                    )
                other_symbols = sorted(
                    {
                        str(getattr(item, "symbol", ""))
                        for item in existing
                        if str(getattr(item, "symbol", "")) == self.config.symbol
                        and str(getattr(item, "symbol", "")) != resolution.symbol
                    }
                )
                if other_symbols:
                    raise RuntimeError(
                        "GOLD SYMBOL SAFETY STOP: existing positions/orders use "
                        f"other symbols {other_symbols}; refusing to switch to "
                        f"{resolution.symbol}."
                    )
            self.config = replace(self.config, symbol=resolution.symbol)
            self.state_store.state.resolved_symbol = resolution.symbol
            self.state_store.save()
            self.audit.write(
                "gold_symbol_resolved",
                symbol=resolution.symbol,
                score=resolution.score,
                reasons=resolution.reasons,
                metadata_confirmed=resolution.metadata_confirmed,
            )
        elif pinned_symbol is not None and pinned_symbol != self.config.symbol:
            raise RuntimeError(
                "GOLD SYMBOL SAFETY STOP: configured symbol "
                f"{self.config.symbol} differs from state-pinned symbol {pinned_symbol}."
            )

        # Establish a broker tick baseline. The first tick is intentionally not
        # trusted as current time until MT5 reports a strictly newer tick.
        self._prime_broker_clock()
        self._reconcile_positions()

        market_data = self._market_data()
        if self.state_store.state.last_processed_m5 is None:
            m5 = market_data.fetch_completed("M5", count=2)
            if not m5.empty:
                latest = MT5MarketData.latest_timestamp(m5)
                self.state_store.state.last_processed_m5 = latest.isoformat()
                self.audit.write("startup_m5_baseline_seeded", last_processed_m5=latest)

        if self.state_store.state.last_processed_tfb_h4 is None:
            h4 = market_data.fetch_completed("H4", count=300)
            if not h4.empty:
                table = h4_breakout_table(h4, self._tfb_config())
                latest_close = pd.Timestamp(table["close_time"].iloc[-1])
                self.state_store.state.last_processed_tfb_h4 = latest_close.isoformat()
                self.audit.write(
                    "startup_tfb_h4_baseline_seeded",
                    last_processed_tfb_h4=latest_close,
                )
        self.state_store.save()
        self.audit.write(
            "startup",
            dry_run=self.config.dry_run,
            account_profile=self.config.account_profile,
            symbol=self.config.symbol,
            strategies=sorted(STRATEGY_NAMES),
            risk_fraction=self.config.risk_fraction,
            max_total_open_risk=self.config.max_total_open_risk,
            rollover_stop_policy="keep_existing_stop",
            weekend_policy="close_bot_managed_positions_before_weekend",
        )
        self._started = True

    def _now_utc(self) -> pd.Timestamp:
        """Return broker-derived UTC; never fall back to the Windows wall clock."""
        if self._broker_clock is None:
            raise RuntimeError("Broker clock has not been initialized")
        return self._broker_clock.now_utc()

    def _is_our_position(self, position: Any) -> bool:
        return (
            int(getattr(position, "magic", -1)) == int(self.config.magic)
            and str(getattr(position, "symbol", "")) == self.config.symbol
        )

    def _positions(self) -> list[Any]:
        return list(self.connection.mt5.positions_get(symbol=self.config.symbol) or [])

    def _position_entry_utc(self, position: Any) -> pd.Timestamp:
        return MT5MarketData.mt5_time_to_utc(
            int(position.time),
            self.config.mt5_server_timezone,
            self.config.mt5_timestamp_mode,
        )

    @staticmethod
    def _tag(position: Any) -> str:
        comment = str(getattr(position, "comment", "") or "")
        parts = comment.split("|")
        return parts[1] if len(parts) > 2 and parts[0] == "TS33" else ""

    def _reconcile_positions(self) -> None:
        positions = self._positions()
        live_by_ticket = {str(int(p.ticket)): p for p in positions}

        for ticket, tracked in list(self.state_store.state.positions.items()):
            position = live_by_ticket.get(ticket)
            if position is None:
                self.audit.write("managed_position_closed_or_missing", ticket=int(ticket), setup_id=tracked.setup_id)
                self.state_store.remove_position(int(ticket))
                continue
            changes: dict[str, float] = {}
            for key, value in (("sl", float(position.sl)), ("tp", float(position.tp)), ("volume", float(position.volume))):
                previous = float(getattr(tracked, f"last_seen_{key}", value) or 0.0)
                if abs(value - previous) > 1e-9:
                    changes[key] = value
            if changes:
                self.audit.write(
                    "managed_position_changed_externally",
                    ticket=int(ticket),
                    setup_id=tracked.setup_id,
                    changes=changes,
                )
            tracked.last_seen_sl = float(position.sl)
            tracked.last_seen_tp = float(position.tp)
            tracked.volume = float(position.volume)

        for position in positions:
            if not self._is_our_position(position):
                continue
            ticket = int(position.ticket)
            if str(ticket) in self.state_store.state.positions:
                continue

            tag = self._tag(position)
            if tag not in {"TFBREAK", "DAVIDPA"}:
                self.audit.write(
                    "legacy_or_unknown_managed_position",
                    ticket=ticket,
                    comment=str(getattr(position, "comment", "")),
                    sl=float(position.sl),
                    action="preserve_server_stop_and_apply_weekend/news_controls",
                )
                continue

            direction = (
                "long" if int(position.type) == int(self.connection.mt5.POSITION_TYPE_BUY)
                else "short"
            )
            entry_time = self._position_entry_utc(position)
            setup_id = str(getattr(position, "comment", "")).split("|")[-1] or f"recovered-{ticket}"
            strategy = "trend_following_breakout" if tag == "TFBREAK" else "david_paul_reverse_divergence"
            self.state_store.register_position(
                ManagedPositionState(
                    ticket=ticket,
                    setup_id=setup_id,
                    strategy=strategy,
                    direction=direction,
                    entry_time=entry_time.isoformat(),
                    entry_price=float(position.price_open),
                    volume=float(position.volume),
                    stop_price=float(position.sl),
                    target_price=float(position.tp),
                    last_seen_sl=float(position.sl),
                    last_seen_tp=float(position.tp),
                    trailing_extreme=float(position.price_open) if tag == "TFBREAK" else None,
                    last_trailing_m1=entry_time.isoformat() if tag == "TFBREAK" else None,
                )
            )
            self.audit.write("managed_position_recovered", ticket=ticket, strategy=strategy, setup_id=setup_id)

        self.state_store.save()

    def _weekend_force_close(self, now: pd.Timestamp) -> None:
        local = now.tz_convert("Europe/Skopje")
        minute = local.hour * 60 + local.minute
        if local.weekday() != 4 or minute < 22 * 60 + 45:
            return

        executor = self._executor()
        for position in self._positions():
            if not self._is_our_position(position):
                continue
            result = executor.close_position(ticket=int(position.ticket))
            self.audit.write(
                "weekend_force_close",
                ticket=int(position.ticket),
                timestamp=now,
                success=result.success,
                retcode=result.retcode,
                comment=result.comment,
            )

    def _news_force_close(self, now: pd.Timestamp, news_events: pd.DataFrame) -> None:
        cutoffs = high_impact_exit_cutoffs(news_events, pre_exit_minutes=3)
        if not cutoffs:
            return
        executor = self._executor()
        for position in self._positions():
            if not self._is_our_position(position):
                continue
            tracked = self.state_store.state.positions.get(str(int(position.ticket)))
            opened = (
                pd.Timestamp(tracked.entry_time)
                if tracked is not None
                else self._position_entry_utc(position)
            )
            for cutoff, reason in cutoffs:
                event_time = pd.Timestamp(cutoff) + pd.Timedelta(minutes=3)
                if opened < event_time and now >= pd.Timestamp(cutoff):
                    result = executor.close_position(ticket=int(position.ticket))
                    self.audit.write(
                        "news_force_close",
                        ticket=int(position.ticket),
                        setup_id=tracked.setup_id if tracked else None,
                        entry_time=opened,
                        event_time=event_time,
                        cutoff=cutoff,
                        reason=reason,
                        success=result.success,
                        retcode=result.retcode,
                        comment=result.comment,
                    )
                    break

    def _current_equity(self) -> float:
        account = self.connection.mt5.account_info()
        if account is None:
            raise RuntimeError(
                f"Cannot read MT5 account equity: {self.connection.last_error()}"
            )

        equity = float(getattr(account, "equity", 0.0) or 0.0)
        if equity <= 0:
            raise RuntimeError(
                "LIVE RISK SAFETY STOP: current account equity must be positive."
            )
        return equity

    def _tfb_config(self) -> TrendFollowingBreakoutConfig:
        # The TFB config requires initial_capital for its research/backtest API.
        # The live path supplies current equity; actual live sizing is performed
        # by LiveRiskManager using current MT5 equity on every trade decision.
        return TrendFollowingBreakoutConfig(
            initial_capital=self._current_equity(),
            risk_fraction=self.config.risk_fraction,
            max_total_open_risk=self.config.max_total_open_risk,
            max_open_positions=self.config.tfb_max_open_positions,
            entry_locks_enabled=True,
            pre_news_minutes=15,
            post_news_minutes=15,
            # Daily rollover is not a stop-removal window in the live bridge.
            rollover_start_minute_sk=22 * 60 + 45,
            rollover_restore_minute_sk=15,
            session_end_minute_sk=22 * 60 + 45,
            timezone="Europe/Skopje",
        )

    def _execute_tfb_signal(
        self,
        signal: dict[str, Any],
        now: pd.Timestamp,
        news_events: pd.DataFrame,
        latest_m1: pd.Timestamp,
    ) -> None:
        setup_id = str(signal["signal_id"])
        if setup_id in self.state_store.state.executed_setups:
            self.audit.write("duplicate_setup_skipped", setup_id=setup_id, strategy="trend_following_breakout")
            return

        signal_time = pd.Timestamp(signal["signal_time"])
        age_minutes = max(0.0, (now - signal_time).total_seconds() / 60.0)
        if age_minutes > self.config.max_plan_age_minutes:
            self.audit.write("stale_plan_skipped", setup_id=setup_id, strategy="trend_following_breakout", age_minutes=age_minutes)
            return

        if not self.news.is_ready(now):
            self.audit.write("news_data_not_ready", strategy="trend_following_breakout")
            return

        entry_allowed, entry_reason = setup_reading_allowed(
            signal_time, news_events, pre_news_minutes=15, post_news_minutes=15
        )
        now_allowed, now_reason = setup_reading_allowed(
            now, news_events, pre_news_minutes=15, post_news_minutes=15
        )
        if not entry_allowed or not now_allowed:
            self.audit.write(
                "entry_gate_blocked",
                strategy="trend_following_breakout",
                setup_id=setup_id,
                entry_reason=entry_reason,
                now_reason=now_reason,
            )
            return

        tfb_positions = [
            p for p in self._positions()
            if self._is_our_position(p)
            and self._tag(p) == "TFBREAK"
        ]
        if len(tfb_positions) >= self.config.tfb_max_open_positions:
            self.audit.write("tfb_max_open_positions_reached", setup_id=setup_id, open_count=len(tfb_positions))
            return

        side = "bullish" if str(signal["direction"]) == "long" else "bearish"
        tick = self.connection.mt5.symbol_info_tick(self.config.symbol)
        if tick is None:
            raise RuntimeError(f"Tick unavailable for TFB entry: {self.connection.last_error()}")
        entry = float(tick.ask if side == "bullish" else tick.bid)
        atr = float(signal["atr"])
        if not pd.notna(atr) or atr <= 0:
            self.audit.write("tfb_invalid_atr", setup_id=setup_id, atr=atr)
            return
        stop = entry - 2.0 * atr if side == "bullish" else entry + 2.0 * atr

        risk = LiveRiskManager(
            self.connection.mt5,
            self.config.symbol,
            risk_fraction=self.config.risk_fraction,
            max_risk_fraction=self.config.max_risk_fraction,
            max_total_open_risk=self.config.max_total_open_risk,
        )
        decision = risk.decide(
            entry_price=entry,
            stop_price=stop,
            direction=side,
            positions=self._positions(),
        )
        self.audit.write(
            "risk_decision",
            setup_id=setup_id,
            strategy="trend_following_breakout",
            allowed=decision.allowed,
            volume=decision.volume,
            risk_amount=decision.risk_amount,
            estimated_total_open_risk=decision.estimated_total_open_risk,
            reason=decision.reason,
        )
        if not decision.allowed:
            return

        snapshot = self.news.fundamental_snapshot(now)
        self.audit.write(
            "fundamental_context",
            setup_id=setup_id,
            strategy="trend_following_breakout",
            available=snapshot.available,
            gold_bias=snapshot.gold_bias,
            usd_bias=snapshot.usd_bias,
            macro_confidence=snapshot.macro_confidence,
            macro_conflict=snapshot.macro_conflict,
            news_lock_active=snapshot.news_lock_active,
            fundamental_policy="soft_context; scheduled entry locks remain hard guards",
        )
        result = self._executor().market_entry(
            setup_id=setup_id,
            strategy="TFBREAK",
            direction=side,
            volume=decision.volume,
            stop_price=stop,
            target_price=None,
        )
        self.audit.write(
            "order_result",
            setup_id=setup_id,
            strategy="trend_following_breakout",
            success=result.success,
            retcode=result.retcode,
            order_ticket=result.order_ticket,
            deal_ticket=result.deal_ticket,
            comment=result.comment,
        )
        if not result.success:
            return

        self.state_store.mark_setup_executed(setup_id, {
            "strategy": "trend_following_breakout",
            "direction": str(signal["direction"]),
            "entry_time": signal_time.isoformat(),
            "entry_price": entry,
            "stop_price": stop,
            "atr": atr,
            "volume": decision.volume,
            "risk_amount": decision.risk_amount,
            "order_ticket": result.order_ticket,
            "deal_ticket": result.deal_ticket,
        })
        self.state_store.save()
        self._register_filled_position(
            strategy="trend_following_breakout",
            setup_id=setup_id,
            direction=str(signal["direction"]),
            entry_time=now,
            entry_price=entry,
            volume=decision.volume,
            stop_price=stop,
            target_price=0.0,
            latest_m1=latest_m1,
            order_ticket=result.order_ticket,
        )

    def _register_filled_position(
        self,
        *,
        strategy: str,
        setup_id: str,
        direction: str,
        entry_time: pd.Timestamp,
        entry_price: float,
        volume: float,
        stop_price: float,
        target_price: float,
        latest_m1: pd.Timestamp,
        order_ticket: int | None,
    ) -> None:
        positions = [p for p in self._positions() if self._is_our_position(p)]
        suffix = str(setup_id)[-16:]
        expected_tag = "TFBREAK" if strategy == "trend_following_breakout" else "DAVIDPA"
        matched = next(
            (
                p for p in positions
                if self._tag(p) == expected_tag
                and str(getattr(p, "comment", "")).endswith(suffix)
            ),
            None,
        )
        if matched is None and order_ticket is not None:
            matched = next(
                (
                    p for p in positions
                    if self._tag(p) == expected_tag
                    and int(getattr(p, "ticket", 0)) == int(order_ticket)
                ),
                None,
            )
        if matched is None:
            self.audit.write("position_registration_pending", setup_id=setup_id, strategy=strategy)
            self.state_store.save()
            return

        is_tfb = strategy == "trend_following_breakout"
        entry_utc = self._position_entry_utc(matched)
        self.state_store.register_position(
            ManagedPositionState(
                ticket=int(matched.ticket),
                setup_id=setup_id,
                strategy=strategy,
                direction=direction,
                entry_time=entry_utc.isoformat(),
                entry_price=float(matched.price_open),
                volume=float(matched.volume),
                stop_price=float(matched.sl or stop_price),
                target_price=float(matched.tp or target_price),
                last_seen_sl=float(matched.sl),
                last_seen_tp=float(matched.tp),
                trailing_extreme=float(matched.price_open) if is_tfb else None,
                last_trailing_m1=latest_m1.isoformat() if is_tfb else None,
            )
        )
        self.state_store.save()
        self.audit.write("managed_position_registered", ticket=int(matched.ticket), setup_id=setup_id, strategy=strategy)

    def _process_tfb_bar(
        self,
        d1: pd.DataFrame,
        h4: pd.DataFrame,
        now: pd.Timestamp,
        news_events: pd.DataFrame,
        latest_m1: pd.Timestamp,
    ) -> None:
        if d1.empty or h4.empty:
            self.audit.write("tfb_market_data_unavailable", d1_rows=len(d1), h4_rows=len(h4))
            return
        cfg = self._tfb_config()
        d1_table = d1_regime_table(d1, cfg)
        h4_table = h4_breakout_table(h4, cfg)
        bar_close = pd.Timestamp(h4_table["close_time"].iloc[-1])
        last_raw = self.state_store.state.last_processed_tfb_h4
        if last_raw is not None and bar_close <= pd.Timestamp(last_raw):
            return

        if bar_close > now + pd.Timedelta(seconds=self.config.market_timestamp_tolerance_seconds):
            self.audit.write("tfb_market_timestamp_in_future", h4_close=bar_close, now_utc=now)
            return

        # Record that this H4 candle is being handled before any broker side-effect;
        # restart recovery then relies on executed_setup IDs and broker tickets.
        if not self.news.is_ready(now):
            self.audit.write("news_data_not_ready", strategy="trend_following_breakout")
            return

        self.state_store.state.last_processed_tfb_h4 = bar_close.isoformat()
        self.state_store.save()

        signals, stats = generate_signals(
            d1_table,
            h4_table,
            start=bar_close,
            end=bar_close + pd.Timedelta(nanoseconds=1),
        )
        self.audit.write("tfb_signal_scan", h4_close=bar_close, stats=stats, signals_found=len(signals))
        if signals.empty:
            return

        try:
            signals = attach_fundamental_context(
                signals,
                news_events,
                daily_context=self.news._daily_context,
            )
            self.audit.write(
                "tfb_fundamental_signal_context",
                h4_close=bar_close,
                rows=len(signals),
                fundamental_available=bool(signals["fundamental_available"].iloc[-1]),
                fundamental_score=float(signals["fundamental_score"].iloc[-1]),
                fundamental_alignment=str(signals["fundamental_alignment"].iloc[-1]),
                recent_news=str(signals["fundamental_recent_news"].iloc[-1]),
                news_window_active=bool(signals["fundamental_news_window_active"].iloc[-1]),
            )
        except Exception as exc:
            self.audit.write("tfb_fundamental_context_error", error_type=type(exc).__name__, error=str(exc))
            # The strategy's fundamental bias is soft context, but a failed
            # context build means the required live fundamentals were not read.
            # Fail closed for this entry rather than silently bypassing context.
            return

        row = signals.iloc[-1].to_dict()
        self._execute_tfb_signal(row, now, news_events, latest_m1)

    def _execute_dp_plan(
        self,
        plan: TradePlanV33,
        now: pd.Timestamp,
        news_events: pd.DataFrame,
    ) -> None:
        if plan.strategy != "david_paul_reverse_divergence":
            self.audit.write("non_selected_strategy_plan_rejected", strategy=plan.strategy, setup_id=plan.setup_id)
            return
        if plan.setup_id in self.state_store.state.executed_setups:
            self.audit.write("duplicate_setup_skipped", setup_id=plan.setup_id, strategy=plan.strategy)
            return

        entry_allowed, entry_reason = setup_reading_allowed(
            pd.Timestamp(plan.entry_time), news_events, pre_news_minutes=15, post_news_minutes=15
        )
        now_allowed, now_reason = setup_reading_allowed(
            now, news_events, pre_news_minutes=15, post_news_minutes=15
        )
        if not entry_allowed or not now_allowed:
            self.audit.write(
                "entry_gate_blocked",
                setup_id=plan.setup_id,
                strategy=plan.strategy,
                entry_reason=entry_reason,
                now_reason=now_reason,
            )
            return
        age_minutes = max(0.0, (now - pd.Timestamp(plan.entry_time)).total_seconds() / 60.0)
        if age_minutes > self.config.max_plan_age_minutes:
            self.audit.write("stale_plan_skipped", setup_id=plan.setup_id, age_minutes=age_minutes)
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
            strategy="david_paul_reverse_divergence",
            direction=plan.direction,
            volume=decision.volume,
            stop_price=float(plan.stop_price),
            target_price=float(plan.target_price),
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
        )
        if not result.success:
            return

        self.state_store.mark_setup_executed(plan.setup_id, {
            "strategy": plan.strategy,
            "direction": plan.direction,
            "entry_time": str(plan.entry_time),
            "entry_price": float(plan.entry_price),
            "stop_price": float(plan.stop_price),
            "target_price": float(plan.target_price),
            "volume": float(decision.volume),
            "risk_amount": decision.risk_amount,
            "order_ticket": result.order_ticket,
            "deal_ticket": result.deal_ticket,
        })
        self.state_store.save()
        latest_m1 = MT5MarketData.latest_timestamp(
            self._market_data().fetch_completed("M1", count=2)
        )
        self._register_filled_position(
            strategy="david_paul_reverse_divergence",
            setup_id=plan.setup_id,
            direction=plan.direction,
            entry_time=now,
            entry_price=float(plan.entry_price),
            volume=decision.volume,
            stop_price=float(plan.stop_price),
            target_price=float(plan.target_price),
            latest_m1=latest_m1,
            order_ticket=result.order_ticket,
        )

    def _manage_tfb_trailing(self, now: pd.Timestamp | None) -> None:
        positions = [
            p for p in self._positions()
            if self._is_our_position(p) and self._tag(p) == "TFBREAK"
        ]
        if not positions:
            return

        market_data = self._market_data()
        m1 = market_data.fetch_completed("M1", count=1500)
        h4 = market_data.fetch_completed("H4", count=300)
        if m1.empty or h4.empty:
            self.audit.write("tfb_trailing_data_unavailable", m1_rows=len(m1), h4_rows=len(h4))
            return
        cfg = self._tfb_config()
        h4_table = h4_breakout_table(h4, cfg)
        atr_table = h4_table[h4_table["atr"].notna()].sort_values("close_time").reset_index(drop=True)
        if atr_table.empty:
            self.audit.write("tfb_trailing_atr_unavailable")
            return
        atr_close_ns = pd.DatetimeIndex(pd.to_datetime(atr_table["close_time"], utc=True)).as_unit("ns").asi8
        atr_values = atr_table["atr"].to_numpy(float)
        mt5 = self.connection.mt5
        executor = self._executor()
        info = mt5.symbol_info(self.config.symbol)
        tick_size = float(getattr(info, "point", 0.01) or 0.01) if info is not None else 0.01

        for position in positions:
            ticket = int(position.ticket)
            tracked = self.state_store.state.positions.get(str(ticket))
            if tracked is None or tracked.strategy != "trend_following_breakout":
                continue
            if float(position.sl or 0.0) <= 0:
                self.audit.write("tfb_position_missing_stop", ticket=ticket, setup_id=tracked.setup_id)
                continue

            previous_time_raw = tracked.last_trailing_m1 or tracked.entry_time
            previous_time = pd.Timestamp(previous_time_raw)
            new_bars = m1[m1["timestamp"] > previous_time]
            if new_bars.empty:
                continue

            direction = "long" if str(tracked.direction).lower() in {"long", "bullish"} else "short"
            extreme = float(tracked.trailing_extreme if tracked.trailing_extreme is not None else tracked.entry_price)
            current_sl = float(position.sl)
            current_tp = float(position.tp or 0.0)

            for bar in new_bars.itertuples(index=False):
                bar_ts = pd.Timestamp(bar.timestamp)
                idx = int(pd.Index(atr_close_ns).searchsorted(bar_ts.value, side="right")) - 1
                if idx < 0:
                    continue
                atr = float(atr_values[idx])
                if not pd.notna(atr) or atr <= 0:
                    continue

                extreme = max(extreme, float(bar.high)) if direction == "long" else min(extreme, float(bar.low))
                candidate = float(trail_stop(direction, current_sl, extreme, atr, 3.0))
                is_tighter = (
                    candidate > current_sl + tick_size / 2
                    if direction == "long"
                    else candidate < current_sl - tick_size / 2
                )
                if is_tighter:
                    result = executor.modify_position(ticket=ticket, sl=candidate, tp=current_tp)
                    self.audit.write(
                        "tfb_trailing_stop_update",
                        ticket=ticket,
                        setup_id=tracked.setup_id,
                        bar_time=bar_ts,
                        old_sl=current_sl,
                        new_sl=candidate,
                        atr=atr,
                        extreme=extreme,
                        success=result.success,
                        retcode=result.retcode,
                        comment=result.comment,
                    )
                    if not result.success:
                        # Leave the cursor on the previous bar to retry this update next cycle.
                        self.state_store.save()
                        break
                    current_sl = candidate
                    tracked.last_seen_sl = candidate
                    tracked.stop_price = candidate

                tracked.trailing_extreme = extreme
                tracked.last_trailing_m1 = bar_ts.isoformat()
                self.state_store.save()

    def _new_dp_plans(
        self,
        frames: dict[str, pd.DataFrame],
        latest_m5: pd.Timestamp,
        diagnostics: list[dict] | None = None,
    ) -> list[TradePlanV33]:
        orchestrator = StrategyOrchestratorV33(
            risk_fraction=self.config.risk_fraction,
            default_reward_r=2.0,
        )
        _, plans = orchestrator.david_paul(
            frames["M15"],
            frames["M5"],
            d1=frames["D1"],
            h4=frames["H4"],
            h1=frames["H1"],
            diagnostics=diagnostics,
        )

        eligible = [
            plan for plan in plans
            if plan.strategy == "david_paul_reverse_divergence"
            and pd.Timestamp(plan.entry_time) == latest_m5
        ]

        if diagnostics is not None:
            diagnostics.append({
                "stage": "live_plan_filter_summary",
                "orchestrator_plans": len(plans),
                "latest_m5_eligible_plans": len(eligible),
                "plans_not_for_latest_m5": len(plans) - len(eligible),
            })

        return sorted(
            eligible,
            key=lambda plan: (pd.Timestamp(plan.entry_time), plan.setup_id),
        )

    def run_once(self) -> None:
        self.connection.ensure()
        # Re-check the selected profile and pinned identity on every cycle after reconnect.
        self._verify_demo_account()
        clock_snapshot = self._poll_broker_clock()
        now = self._now_utc() if clock_snapshot.ready else None

        if now is not None:
            if self._last_news_refresh is None or (now - self._last_news_refresh).total_seconds() >= self.config.news_refresh_seconds:
                self.news.refresh(now)
                self._last_news_refresh = now
            news_events = self.news.events(now)
        else:
            news_events = pd.DataFrame()

        # Position reconciliation and server-side trailing management continue
        # even while the clock is synchronizing or a quote is stale. Time-based
        # exits require a synchronized broker-time estimate.
        self._reconcile_positions()
        if now is not None:
            # Existing broker-side SL stays in place at daily rollover; there is
            # deliberately no SL removal/restore routine in this deployment.
            self._weekend_force_close(now)
            self._news_force_close(now, news_events)
        self._manage_tfb_trailing(now)

        if not clock_snapshot.ready:
            self.audit.write(
                "entry_evaluation_blocked_broker_clock_not_ready",
                reason=clock_snapshot.reason,
            )
            return
        if not clock_snapshot.fresh:
            self.audit.write(
                "entry_evaluation_blocked_broker_tick_not_fresh",
                reason=clock_snapshot.reason,
                tick_age_seconds=clock_snapshot.tick_age_seconds,
            )
            return

        market_data = self._market_data()
        m1_probe = market_data.fetch_completed("M1", count=2)
        if m1_probe.empty:
            self.audit.write("market_data_probe_empty", timeframe="M1")
            return
        latest_m1 = MT5MarketData.latest_timestamp(m1_probe)

        m5_probe = market_data.fetch_completed("M5", count=2)
        h4_probe = market_data.fetch_completed("H4", count=2)
        if h4_probe.empty:
            self.audit.write("market_data_probe_empty", timeframe="H4")
            return
        h4_probe_table = h4_breakout_table(
            h4_probe,
            self._tfb_config(),
        )
        latest_h4_close = pd.Timestamp(h4_probe_table["close_time"].iloc[-1])
        old_h4_raw = self.state_store.state.last_processed_tfb_h4
        new_h4 = old_h4_raw is not None and latest_h4_close > pd.Timestamp(old_h4_raw)

        old_m5_raw = self.state_store.state.last_processed_m5
        latest_m5 = MT5MarketData.latest_timestamp(m5_probe) if not m5_probe.empty else None
        new_m5 = latest_m5 is not None and old_m5_raw is not None and latest_m5 > pd.Timestamp(old_m5_raw)
        if not new_h4 and not new_m5:
            return

        frames = market_data.fetch_all()
        # Both strategies use the same timestamp-normalized, completed D1/H4 history.
        if new_h4:
            self._process_tfb_bar(frames["D1"], frames["H4"], now, news_events, latest_m1)

        if new_m5 and latest_m5 is not None:
            # Retain all existing fundamental/news gates; stale news blocks new entries.
            if not self.news.is_ready(now):
                self.audit.write("news_data_not_ready", path=str(self.config.news_events_path))
                return
            reading_allowed, reading_reason = setup_reading_allowed(
                now, news_events, pre_news_minutes=15, post_news_minutes=15
            )
            if not reading_allowed:
                self.audit.write("strategy_reading_blocked", reason=reading_reason, timestamp=now)
                self.state_store.state.last_processed_m5 = latest_m5.isoformat()
                self.state_store.save()
                return

            dp_diagnostics = []
            plans = self._new_dp_plans(
                frames,
                latest_m5,
                diagnostics=dp_diagnostics,
            )
            self.audit.write(
                "dp_pipeline_diagnostics",
                m5_bar=latest_m5,
                diagnostics=dp_diagnostics,
            )
            self.audit.write(
                "strategy_cycle",
                m5_bar=latest_m5,
                strategies=sorted(STRATEGY_NAMES),
                plans_found=len(plans),
                david_paul_reverse_divergence_latest=len(plans),
            )
            for plan in plans:
                self._execute_dp_plan(plan, now, news_events)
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


__all__ = ["LiveConfig", "LiveMT5Runner", "STRATEGY_NAMES"]
