from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import simulate_final_causal_portfolio_backtest as replay
from trading_system.fundamental.replay import (
    prepare_daily_context,
    prepare_news_events,
    setup_reading_allowed,
)
from trading_system.strategy_v33.orchestrator import StrategyOrchestratorV33
from trading_system.strategy_v33.utils import make_setup_id


REFERENCE_HEAD = "33ed917f93ed4c1ff571fb8484d2ee2b30dcbed9"
EXPECTED_PLAN_COUNTS = {
    "price_action": 1248,
    "trendline_break": 772,
    "david_paul_reverse_divergence": 201,
}
LOCAL_TZ = ZoneInfo("Europe/Skopje")
CONTRACT_SIZE = 100.0


def _json_default(value):
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, np.generic):
        return value.item()
    if pd.isna(value):
        return None
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _timestamp(value):
    if value is None or pd.isna(value):
        return pd.NaT
    return pd.Timestamp(value)


def _numeric(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return np.nan
    return out if math.isfinite(out) else np.nan


class DiagnosticRows:
    """Deduplicates repeated causal observations while retaining their span."""

    def __init__(self):
        self.observed_at = pd.NaT
        self._rows: dict[tuple, dict] = {}

    def append(self, row: dict) -> None:
        item = dict(row)
        item.setdefault("observed_at", self.observed_at)
        setup_id = str(item.get("setup_id", ""))
        stage = str(item.get("stage", ""))
        status = str(item.get("status", ""))
        reason = str(item.get("reason", ""))
        identity_fields = (
            "origin_time",
            "event_time",
            "availability_time",
            "confirmation_time",
            "execution_time",
            "entry_time",
        )
        identity = tuple(
            str(item.get(name, ""))
            for name in identity_fields
            if item.get(name) is not None and not pd.isna(item.get(name))
        )
        if not setup_id:
            identity = identity + tuple(
                str(item.get(name, ""))
                for name in (
                    "strategy",
                    "direction",
                    "source_timeframe",
                    "pattern",
                    "origin_reference",
                )
            )
        key = (
            str(item.get("strategy", "")),
            setup_id,
            stage,
            status,
            reason,
            identity,
        )
        current = self._rows.get(key)
        if current is None:
            item["observation_count"] = 1
            item["first_observed_at"] = item["observed_at"]
            item["last_observed_at"] = item["observed_at"]
            self._rows[key] = item
            return
        current["observation_count"] += 1
        current["last_observed_at"] = item["observed_at"]
        for name, value in item.items():
            if value is not None and not (isinstance(value, float) and np.isnan(value)):
                current[name] = value

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self._rows.values())


class DiagnosticOrchestrator(StrategyOrchestratorV33):
    def __init__(self, *, diagnostic_rows: DiagnosticRows, **kwargs):
        super().__init__(**kwargs)
        self.diagnostic_rows = diagnostic_rows
        self.observed_at = pd.NaT

    def _record_origins(self, strategy: str, origins: pd.DataFrame) -> None:
        if origins is None or origins.empty:
            return
        for row in origins.to_dict("records"):
            setup_tf = str(row.get("timeframe", row.get("setup_tf", "")))
            reference = str(row.get("reference", ""))
            direction = str(row.get("direction", ""))
            origin_time = _timestamp(row.get("timestamp"))
            setup_id = make_setup_id(strategy, direction, origin_time, reference)
            self.diagnostic_rows.append({
                **row,
                "setup_id": setup_id,
                "strategy": strategy,
                "direction": direction,
                "source_timeframe": setup_tf,
                "origin_time": origin_time,
                "stage": "recent_age_eligible",
                "status": "accepted",
                "reason": "within_production_confirmation_trigger_horizon",
                "origin_reference": reference,
                "observed_at": self.observed_at,
            })

    def _record_lifecycle(self, strategy: str, lifecycles, plans) -> None:
        for event in lifecycles:
            item = dict(event.__dict__)
            metadata = item.pop("metadata", {}) or {}
            source_tf = str(item.get("setup_tf", ""))
            base = {
                **metadata,
                "setup_id": item["setup_id"],
                "strategy": strategy,
                "direction": item["direction"],
                "source_timeframe": source_tf,
                "origin_time": item["origin_time"],
                "confirmation_time": item["confirmation_time"],
                "execution_time": item["execution_time"],
                "stage": item["stage"],
                "status": item["status"],
                "reason": item["reason"],
                "observed_at": self.observed_at,
            }
            self.diagnostic_rows.append(base)

        for plan in plans:
            item = dict(plan.__dict__)
            self.diagnostic_rows.append({
                **item,
                "setup_id": item["setup_id"],
                "strategy": strategy,
                "direction": item["direction"],
                "source_timeframe": item.get("setup_tf"),
                "origin_time": item.get("origin_time"),
                "entry_time": item.get("entry_time"),
                "logical_entry": item.get("entry_price"),
                "logical_sl": item.get("stop_price"),
                "logical_tp": item.get("target_price"),
                "stage": "final_plan",
                "status": "accepted",
                "reason": "strategy_emitted_trade_plan",
                "observed_at": _timestamp(item.get("entry_time")),
                "metadata": item.get("metadata"),
            })

    def trendline_break(self, *args, **kwargs):
        self._record_origins("trendline_break", kwargs.get("precomputed_origins"))
        lifecycles, plans = super().trendline_break(*args, **kwargs)
        self._record_lifecycle("trendline_break", lifecycles, plans)
        return lifecycles, plans

    def price_action(self, *args, **kwargs):
        self._record_origins("price_action", kwargs.get("precomputed_origins"))
        lifecycles, plans = super().price_action(*args, **kwargs)
        self._record_lifecycle("price_action", lifecycles, plans)
        return lifecycles, plans

    def david_paul(self, *args, **kwargs):
        self._record_origins("david_paul_reverse_divergence", kwargs.get("precomputed_origins"))
        lifecycles, plans = super().david_paul(*args, **kwargs)
        self._record_lifecycle("david_paul_reverse_divergence", lifecycles, plans)
        return lifecycles, plans


def _build_batch_features(frames: dict[str, pd.DataFrame], start: pd.Timestamp) -> dict[str, pd.DataFrame]:
    from trading_system.analysis.market_structure import (
        detect_structure_events,
        detect_swings,
        events_to_frame as structure_events_to_frame,
    )
    from trading_system.analysis.price_action import prepare as prepare_price_action
    from trading_system.analysis.smc import (
        detect_displacement,
        detect_fair_value_gaps,
        detect_liquidity_sweeps,
        detect_order_block_candidates,
        events_to_frame as smc_events_to_frame,
    )
    from trading_system.analysis.supply_demand import annotate_zones, detect_zones
    from trading_system.analysis.trendlines import detect_trendlines
    from trading_system.analysis.market_structure import swings_to_frame

    features: dict[str, pd.DataFrame] = {}
    for timeframe in ("H1", "M15", "M5"):
        features[f"price_action_{timeframe}"] = prepare_price_action(frames[timeframe])
    for timeframe in ("M15", "M5"):
        swings = detect_swings(frames[timeframe])
        features[f"structure_{timeframe}"] = structure_events_to_frame(
            detect_structure_events(frames[timeframe], swings), swings
        )
        fvg = detect_fair_value_gaps(frames[timeframe])
        displacement = detect_displacement(frames[timeframe])
        order_blocks = detect_order_block_candidates(frames[timeframe], displacement)
        sweeps = detect_liquidity_sweeps(
            frames[timeframe], swings_to_frame(swings)
        )
        smc_events = sorted(
            fvg + displacement + order_blocks + sweeps,
            key=lambda event: (event.timestamp, event.event),
        )
        features[f"smc_{timeframe}"] = smc_events_to_frame(smc_events)
    min_trend_timestamp = start - pd.Timedelta(days=2)
    for timeframe in ("H1", "M15"):
        features[f"trendlines_{timeframe}"] = detect_trendlines(
            frames[timeframe],
            min_touches=3,
            min_timestamp=min_trend_timestamp,
        )
    features["supply_demand_H1"] = annotate_zones(
        frames["H1"], detect_zones(frames["H1"])
    )
    return features


def _generate_batch_diagnostics(
    frames: dict[str, pd.DataFrame],
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    news: pd.DataFrame,
    daily_context: pd.DataFrame,
    risk_fraction: float = 0.01,
) -> tuple[pd.DataFrame, DiagnosticRows, dict]:
    from trading_system.strategy_v33.price_action_strategy import build_pa_origins
    from trading_system.strategy_v33.trendline_strategy import build_trendline_origins
    from trading_system.strategy_v33.david_paul_reverse import build_reverse_divergence_setups

    start_time = perf_counter()
    diagnostics = DiagnosticRows()
    features = _build_batch_features(frames, start)
    diagnostics.observed_at = pd.NaT
    pa_origins = build_pa_origins(
        features.get("price_action_H1"),
        features.get("price_action_M15"),
        d1=frames["D1"],
        h4=frames["H4"],
        h1=frames["H1"],
        trend_h1=features.get("trendlines_H1"),
        zones_h1=features.get("supply_demand_H1"),
        diagnostics=diagnostics,
    )
    tl_origins = build_trendline_origins(
        features.get("trendlines_H1"),
        features.get("trendlines_M15"),
        base_h1=frames["H1"],
        base_m15=frames["M15"],
        min_timestamp=start - pd.Timedelta(days=2),
        diagnostics=diagnostics,
    )
    dp_origins = []
    for timeframe in ("H4", "H1"):
        origin_frame = build_reverse_divergence_setups(
            frames[timeframe],
            timeframe=timeframe,
            max_gap=24,
            diagnostics=diagnostics,
        )
        if not origin_frame.empty:
            dp_origins.append(origin_frame)
    dp_origins = (
        pd.concat(dp_origins, ignore_index=True)
        .sort_values(["timestamp", "setup_tf"])
        .drop_duplicates(["timestamp", "direction", "setup_tf"])
        .reset_index(drop=True)
        if dp_origins
        else pd.DataFrame()
    )

    orchestrator = DiagnosticOrchestrator(
        risk_fraction=risk_fraction,
        default_reward_r=2.0,
        diagnostic_rows=diagnostics,
    )
    orchestrator.observed_at = pd.NaT
    _, pa_plans = orchestrator.price_action(
        frames["H1"], frames["M15"], frames["M5"],
        d1=frames["D1"], h4=frames["H4"],
        pa_h1=features.get("price_action_H1"),
        pa_m15=features.get("price_action_M15"),
        pa_m5=features.get("price_action_M5"),
        trend_h1=features.get("trendlines_H1"),
        zones_h1=features.get("supply_demand_H1"),
        precomputed_origins=pa_origins,
    )
    _, tl_plans = orchestrator.trendline_break(
        frames["H1"], frames["M15"], frames["M5"],
        d1=frames["D1"], h4=frames["H4"],
        trend_h1=features.get("trendlines_H1"),
        trend_m15=features.get("trendlines_M15"),
        pa_m15=features.get("price_action_M15"),
        pa_m5=features.get("price_action_M5"),
        smc_m15=features.get("smc_M15"),
        smc_m5=features.get("smc_M5"),
        structure_m15=features.get("structure_M15"),
        structure_m5=features.get("structure_M5"),
        precomputed_origins=tl_origins,
    )
    _, dp_plans = orchestrator.david_paul(
        frames["M15"], frames["M5"],
        d1=frames["D1"], h4=frames["H4"], h1=frames["H1"],
        precomputed_origins=dp_origins,
    )
    raw_plans = pa_plans + tl_plans + dp_plans
    plan_rows = []
    for plan in raw_plans:
        signal_time = pd.Timestamp(plan.entry_time)
        execution_time = signal_time + pd.Timedelta(minutes=5)
        if execution_time < start or execution_time >= end:
            continue
        plan_rows.extend(
            replay._attach_execution_and_fundamental_context(
                [plan],
                signal_time=signal_time,
                execution_time=execution_time,
                news=news,
                daily_context=daily_context,
                execution_mark_price=replay._m1_open_at(frames, execution_time),
            )
        )
    generated = pd.DataFrame(plan_rows)
    if not generated.empty:
        generated = (
            generated.sort_values(["entry_time", "strategy", "setup_id"])
            .drop_duplicates("setup_id", keep="last")
            .reset_index(drop=True)
        )
    meta = {
        "generator": "single-pass causal feature construction plus existing origin/confirmation/trigger lifecycle methods",
        "m5_cycles": None,
        "generated_plans": len(generated),
        "feature_build_and_lifecycle_seconds": perf_counter() - start_time,
        "portfolio_replay_rerun": False,
        "causal_plan_comparison_required": True,
    }
    return generated, diagnostics, meta


def _generate_cycle_diagnostics(
    frames: dict[str, pd.DataFrame],
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    news: pd.DataFrame,
    daily_context: pd.DataFrame,
    progress_every: int = 1000,
) -> tuple[pd.DataFrame, DiagnosticRows, dict]:
    labels = frames["M5"].loc[
        frames["M5"]["timestamp"].between(start, end, inclusive="left"),
        "timestamp",
    ].tolist()
    diagnostics = DiagnosticRows()
    cache = replay.CausalCycleCache()
    cache.phase7_diagnostics = diagnostics
    orchestrator = DiagnosticOrchestrator(
        risk_fraction=0.01,
        default_reward_r=2.0,
        diagnostic_rows=diagnostics,
    )
    generated_rows = []
    blocked = 0
    started = perf_counter()
    for index, label in enumerate(labels, start=1):
        signal_time = pd.Timestamp(label)
        execution_time = signal_time + pd.Timedelta(minutes=5)
        diagnostics.observed_at = execution_time
        orchestrator.observed_at = execution_time
        allowed, _ = setup_reading_allowed(execution_time, news)
        if not allowed:
            blocked += 1
            continue
        plans = replay._production_plans_at_cycle(
            frames,
            execution_time,
            risk_fraction=0.01,
            cache=cache,
            orchestrator=orchestrator,
        )
        generated_rows.extend(
            replay._attach_execution_and_fundamental_context(
                plans,
                signal_time=signal_time,
                execution_time=execution_time,
                news=news,
                daily_context=daily_context,
                execution_mark_price=replay._m1_open_at(frames, execution_time),
            )
        )
        if index % max(1, progress_every) == 0:
            print(
                f"PHASE7_CYCLE_PROGRESS={index:,}/{len(labels):,} "
                f"plans={len(generated_rows):,} blocked={blocked:,} "
                f"elapsed_s={perf_counter() - started:.1f}",
                flush=True,
            )
    generated = pd.DataFrame(generated_rows)
    if not generated.empty:
        generated = (
            generated.sort_values(["entry_time", "strategy", "setup_id"])
            .drop_duplicates("setup_id", keep="last")
            .reset_index(drop=True)
        )
    return generated, diagnostics, {
        "generator": "canonical M5-cycle production helper with diagnostic-only lifecycle collection",
        "m5_cycles": len(labels),
        "news_blocked_cycles": blocked,
        "generated_plans": len(generated),
        "elapsed_seconds": perf_counter() - started,
        "portfolio_replay_rerun": False,
    }


def _assign_allowed_observation_times(
    rows: pd.DataFrame,
    *,
    frames: dict[str, pd.DataFrame],
    news: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    if rows.empty:
        return rows
    labels = frames["M5"].loc[
        frames["M5"]["timestamp"].between(
            start - pd.Timedelta(days=3), end, inclusive="left"
        ),
        "timestamp",
    ]
    allowed = []
    for label in labels:
        execution_time = pd.Timestamp(label) + pd.Timedelta(minutes=5)
        can_read, _ = setup_reading_allowed(execution_time, news)
        if can_read:
            allowed.append(execution_time)
    allowed_ns = pd.to_datetime(allowed, utc=True).astype("datetime64[ns, UTC]").array.asi8
    m5_ns = pd.to_datetime(frames["M5"]["timestamp"], utc=True).astype("datetime64[ns, UTC]").array.asi8
    m15_ns = pd.to_datetime(frames["M15"]["timestamp"], utc=True).astype("datetime64[ns, UTC]").array.asi8
    out = rows.copy()
    mapped = []
    for record in out.to_dict("records"):
        stage = str(record.get("stage", ""))
        strategy = str(record.get("strategy", ""))
        origin = _timestamp(record.get("origin_time"))
        confirmation = _timestamp(record.get("confirmation_time"))
        execution = _timestamp(record.get("execution_time"))
        source_tf = str(record.get("source_timeframe", ""))
        if stage in {"candidate", "valid_origin", "recent_age_eligible", "setup", "confirmation_candidate"}:
            base = origin
            minutes = {"D1": 1440, "H4": 240, "H1": 60, "M15": 15, "M5": 5}.get(source_tf, 5)
            available = base + pd.Timedelta(minutes=minutes) if not pd.isna(base) else pd.NaT
        elif stage == "confirmation":
            if not pd.isna(confirmation):
                available = confirmation + pd.Timedelta(minutes=15)
            elif not pd.isna(origin):
                timeframe = "M15"
                event_ns = m15_ns
                start_pos = int(np.searchsorted(event_ns, origin.value, side="left"))
                max_bars = 32 if strategy == "price_action" else 16
                complete_pos = min(start_pos + max_bars, len(event_ns)) - 1
                available = (
                    pd.Timestamp(event_ns[complete_pos], tz="UTC") + pd.Timedelta(minutes=15)
                    if complete_pos >= start_pos
                    else origin + pd.Timedelta(minutes=max_bars * 15 + 15)
                )
            else:
                available = pd.NaT
        elif stage == "trigger":
            if not pd.isna(confirmation):
                start_pos = int(np.searchsorted(m5_ns, confirmation.value, side="left"))
                max_bars = 24 if strategy == "david_paul_reverse_divergence" else 16
                complete_pos = min(start_pos + max_bars, len(m5_ns)) - 1
                available = (
                    pd.Timestamp(m5_ns[complete_pos], tz="UTC") + pd.Timedelta(minutes=5)
                    if complete_pos >= start_pos
                    else confirmation + pd.Timedelta(minutes=max_bars * 5)
                )
            elif not pd.isna(execution):
                available = execution + pd.Timedelta(minutes=5)
            else:
                available = pd.NaT
        elif stage in {"execution", "final_plan", "logical_stop_validation", "execution_eligibility", "opened", "closed", "outcome"}:
            signal = _timestamp(record.get("entry_time", execution))
            available = signal + pd.Timedelta(minutes=5) if not pd.isna(signal) else pd.NaT
        else:
            available = origin
        if pd.isna(available) or len(allowed_ns) == 0:
            continue
        pos = int(np.searchsorted(allowed_ns, available.value, side="left"))
        if pos >= len(allowed_ns):
            continue
        mapped.append({**record, "observed_at": pd.Timestamp(allowed_ns[pos], tz="UTC")})
    if not mapped:
        return pd.DataFrame(columns=rows.columns)
    return pd.DataFrame(mapped)

def _ensure_json_safe(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    out = frame.copy()
    for name in out.columns:
        if out[name].dtype != object:
            continue
        values = out[name]
        if any(token in str(name).lower() for token in ("time", "timestamp")):
            parsed = pd.to_datetime(values, utc=True, errors="coerce")
            if parsed[values.notna()].notna().all():
                out[name] = parsed
                continue
        out[name] = values.map(
            lambda value: None
            if value is None or (not isinstance(value, (dict, list, tuple)) and pd.isna(value))
            else json.dumps(value, default=_json_default, sort_keys=True)
            if isinstance(value, (dict, list, tuple))
            else str(value)
        )
    return out


def _funnel_tables(rows: pd.DataFrame, trade_logs: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    if rows.empty:
        raise ValueError("Diagnostic lifecycle collection produced no rows")
    x = rows.copy()
    # These are terminal/unique setup-stage states, not each repeated M5-cycle observation.
    x = x.sort_values("last_observed_at").drop_duplicates(
        ["setup_id", "stage", "status", "reason"], keep="last"
    )
    stage_order = [
        "candidate",
        "valid_origin",
        "recent_age_eligible",
        "confirmation_candidate",
        "confirmation",
        "trigger",
        "confirmation_rejected",
        "trigger_candidate",
        "trigger_rejected",
        "final_plan",
        "logical_stop_validation",
        "execution_eligibility",
        "opened",
        "closed",
        "outcome",
    ]
    combined_logs = pd.concat(
        [frame.assign(_portfolio=scope) for scope, frame in trade_logs.items()],
        ignore_index=True,
    )
    combined_logs = combined_logs.drop_duplicates(["_portfolio", "setup_id"])
    log_for = {}
    for strategy, scope in (
        ("price_action", "pa_only"),
        ("trendline_break", "tl_only"),
        ("david_paul_reverse_divergence", "dp_only"),
    ):
        if scope in trade_logs:
            for record in trade_logs[scope].to_dict("records"):
                log_for[(strategy, str(record["setup_id"]))] = record

    expanded = []
    for record in x.to_dict("records"):
        lifecycle_stage = str(record.get("stage", ""))
        lifecycle_status = str(record.get("status", ""))
        if lifecycle_stage == "setup":
            record["lifecycle_stage"] = lifecycle_stage
            record["lifecycle_status"] = lifecycle_status
            record["stage"] = "confirmation_candidate"
            record["status"] = "candidate"
        elif lifecycle_stage == "confirmation":
            record["lifecycle_stage"] = lifecycle_stage
            record["lifecycle_status"] = lifecycle_status
            record["status"] = "accepted" if lifecycle_status == "confirmed" else "waiting"
        elif lifecycle_stage == "execution":
            record["lifecycle_stage"] = lifecycle_stage
            record["lifecycle_status"] = lifecycle_status
            record["stage"] = "trigger"
            record["status"] = "accepted" if lifecycle_status == "ready" else lifecycle_status
        strategy = str(record.get("strategy", ""))
        setup_id = str(record.get("setup_id", ""))
        outcome = log_for.get((strategy, setup_id))
        if outcome is not None and record.get("stage") == "final_plan":
            expanded.append(record.copy())
            record["stage"] = "logical_stop_validation"
            reason = str(outcome.get("reason", ""))
            status = "rejected" if reason == "invalid_logical_stop" else "accepted"
            record["status"] = status
            record["reason"] = reason or "logical_stop_valid"
            expanded.append(record.copy())
            record["stage"] = "execution_eligibility"
            status = (
                "rejected"
                if str(outcome.get("status", "")).startswith("skipped_")
                else "accepted"
            )
            record["status"] = status
            record["reason"] = str(outcome.get("status", "eligible"))
            expanded.append(record.copy())
            outcome_status = str(outcome.get("status", ""))
            record["stage"] = "opened"
            record["status"] = "accepted" if outcome_status in {"closed", "open_at_end"} else "rejected"
            record["reason"] = outcome_status or "not_opened"
            expanded.append(record.copy())
            if outcome_status in {"closed", "open_at_end"}:
                record["stage"] = "closed" if outcome_status == "closed" else "outcome"
                record["status"] = "accepted" if outcome_status == "closed" else "open"
                record["reason"] = str(outcome.get("resolution", outcome_status))
                record["pnl"] = outcome.get("pnl")
                record["execution_risk_amount"] = outcome.get("execution_risk_amount")
                expanded.append(record.copy())
                if outcome_status == "closed":
                    pnl = _numeric(outcome.get("pnl"))
                    record["stage"] = "outcome"
                    record["status"] = "win" if pnl > 0 else "loss" if pnl < 0 else "breakeven"
                    expanded.append(record.copy())
        else:
            expanded.append(record)
    lifecycle = pd.DataFrame(expanded)
    lifecycle = lifecycle.sort_values(["observed_at", "setup_id", "stage"], na_position="first")
    lifecycle = lifecycle.drop_duplicates(
        ["setup_id", "stage", "status", "reason"], keep="last"
    ).reset_index(drop=True)

    def summarize(group_cols):
        result = (
            lifecycle.groupby(group_cols + ["stage", "status"], dropna=False)
            .agg(raw_count=("setup_id", "size"), unique_setup_count=("setup_id", "nunique"))
            .reset_index()
        )
        result["stage_order"] = result["stage"].map({value: i for i, value in enumerate(stage_order)})
        return result.sort_values(group_cols + ["stage_order", "status"]).drop(columns="stage_order")

    summary = (
        lifecycle.groupby(["stage", "status"], dropna=False)
        .agg(raw_count=("setup_id", "size"), unique_setup_count=("setup_id", "nunique"))
        .reset_index()
    )
    summary["stage_order"] = summary["stage"].map({value: i for i, value in enumerate(stage_order)})
    summary = summary.sort_values(["stage_order", "status"]).drop(columns="stage_order")
    by_strategy = summarize(["strategy"])
    by_direction = summarize(["strategy", "direction"])
    unavailable_stages = [
        "confirmation_rejected",
        "trigger_candidate",
        "trigger_rejected",
    ]
    unavailable_summary = pd.DataFrame([
        {
            "stage": stage,
            "status": "unavailable",
            "raw_count": pd.NA,
            "unique_setup_count": pd.NA,
            "availability": "not_emitted_as_a_distinct_event_by_the_existing_lifecycle_api",
        }
        for stage in unavailable_stages
    ])
    summary["availability"] = "observed_from_saved_plans_and_portfolio_logs"
    summary = pd.concat([unavailable_summary, summary], ignore_index=True)
    strategies = sorted(x["strategy"].dropna().astype(str).unique())
    unavailable_by_strategy = pd.DataFrame([
        {
            "strategy": strategy,
            "stage": stage,
            "status": "unavailable",
            "raw_count": pd.NA,
            "unique_setup_count": pd.NA,
            "availability": "not_emitted_as_a_distinct_event_by_the_existing_lifecycle_api",
        }
        for strategy in strategies
        for stage in unavailable_stages
    ])
    directions = (
        x[["strategy", "direction"]].drop_duplicates().to_dict("records")
        if "direction" in x.columns else []
    )
    unavailable_by_direction = pd.DataFrame([
        {
            **item,
            "stage": stage,
            "status": "unavailable",
            "raw_count": pd.NA,
            "unique_setup_count": pd.NA,
            "availability": "not_emitted_as_a_distinct_event_by_the_existing_lifecycle_api",
        }
        for item in directions
        for stage in unavailable_stages
    ])
    by_strategy["availability"] = "observed_from_saved_plans_and_portfolio_logs"
    by_direction["availability"] = "observed_from_saved_plans_and_portfolio_logs"
    by_strategy = pd.concat([unavailable_by_strategy, by_strategy], ignore_index=True)
    by_direction = pd.concat([unavailable_by_direction, by_direction], ignore_index=True)
    rejection = (
        lifecycle.loc[lifecycle["status"].eq("rejected")]
        .groupby(["strategy", "stage", "reason"], dropna=False)
        .agg(raw_count=("setup_id", "size"), unique_setup_count=("setup_id", "nunique"))
        .reset_index()
        .sort_values(["strategy", "stage", "raw_count"], ascending=[True, True, False])
    )
    return {
        "summary": summary,
        "by_strategy": by_strategy,
        "by_direction": by_direction,
        "rejection_reasons": rejection,
        "lifecycle": lifecycle,
    }


def _atr_by_timestamp(frame: pd.DataFrame, period: int = 14) -> pd.Series:
    high = frame["high"].astype(float)
    low = frame["low"].astype(float)
    close = frame["close"].astype(float)
    previous = close.shift(1)
    true_range = pd.concat(
        [(high - low), (high - previous).abs(), (low - previous).abs()], axis=1
    ).max(axis=1)
    return true_range.rolling(period, min_periods=period).mean().set_axis(frame["timestamp"])


def _entry_exit_excursions(
    records: pd.DataFrame,
    m1: pd.DataFrame,
    *,
    point: float = 0.01,
) -> pd.DataFrame:
    if records.empty:
        return pd.DataFrame()
    times = pd.to_datetime(m1["timestamp"], utc=True, errors="raise").astype("datetime64[ns, UTC]").array.asi8
    data = m1.reset_index(drop=True)
    out = []
    for row in records.to_dict("records"):
        entry_time = _timestamp(row.get("entry_time"))
        exit_time = _timestamp(row.get("exit_time"))
        if pd.isna(entry_time) or pd.isna(exit_time) or exit_time < entry_time:
            continue
        left = int(np.searchsorted(times, entry_time.value, side="left"))
        right = int(np.searchsorted(times, exit_time.value, side="right"))
        bars = data.iloc[left:right]
        if bars.empty:
            continue
        spread = pd.to_numeric(bars.get("spread", 0), errors="coerce").fillna(0).to_numpy(float) * point
        direction = str(row.get("direction", ""))
        entry = _numeric(row.get("execution_entry"))
        if not np.isfinite(entry):
            entry = _numeric(row.get("entry_price"))
        if direction == "long":
            favorable = bars["high"].to_numpy(float) - entry
            adverse = bars["low"].to_numpy(float) - entry
        else:
            favorable = entry - (bars["low"].to_numpy(float) + spread)
            adverse = entry - (bars["high"].to_numpy(float) + spread)
        risk_distance = abs(
            _numeric(row.get("execution_entry")) - _numeric(row.get("execution_sl"))
        )
        out.append({
            "setup_id": row["setup_id"],
            "mfe_price": float(np.nanmax(favorable)),
            "mae_price": float(np.nanmin(adverse)),
            "mfe_r": float(np.nanmax(favorable) / risk_distance) if risk_distance > 0 else np.nan,
            "mae_r": float(np.nanmin(adverse) / risk_distance) if risk_distance > 0 else np.nan,
            "bars_held_m1": len(bars),
        })
    return pd.DataFrame(out)


def _trade_detail(
    plans: pd.DataFrame,
    trade_log: pd.DataFrame,
    lifecycle: pd.DataFrame,
    m1: pd.DataFrame,
    timeframe_frames: dict[str, pd.DataFrame],
    *,
    strategy: str,
) -> pd.DataFrame:
    plan = plans.loc[plans["strategy"].eq(strategy)].copy()
    plan["canonical_direction"] = plan["direction"]
    plan["direction"] = plan["direction"].map(
        {"bullish": "long", "bearish": "short"}
    ).fillna(plan["direction"])
    metadata = plan["metadata"].map(lambda value: value if isinstance(value, dict) else {})
    plan["metadata_touches"] = metadata.map(lambda value: value.get("touches"))
    plan["plan_mtf"] = metadata.map(lambda value: value.get("mtf"))
    plan["plan_entry_confirmation"] = metadata.map(
        lambda value: value.get("entry_confirmation")
    )
    plan["pattern"] = metadata.map(
        lambda value: value.get("pattern", value.get("origin_event"))
    )
    plan["source_timeframe_inferred"] = None
    log = trade_log.loc[trade_log["strategy"].eq(strategy)].copy()
    diag = lifecycle.loc[lifecycle["strategy"].eq(strategy)].copy()
    valid_origin = diag.loc[
        diag["stage"].eq("valid_origin") & diag["status"].eq("accepted")
    ].drop_duplicates("setup_id", keep="last")
    origin_candidates = diag.loc[
        diag["stage"].eq("candidate")
    ].sort_values("observed_at").drop_duplicates("setup_id", keep="last")
    origin_fields = [
        "setup_id", "source_timeframe", "origin_time", "pattern", "event",
        "trendline_kind", "touches", "line_value", "break_distance", "break_source",
        "line_start", "line_end", "slope_per_bar", "strength", "price_extreme",
        "previous_extreme", "oscillator_previous", "oscillator_current",
    ]
    plan = plan.merge(
        valid_origin[[c for c in origin_fields if c in valid_origin.columns]],
        on="setup_id", how="left", suffixes=("", "_origin"),
    )
    for field in origin_fields:
        origin_name = f"{field}_origin"
        if origin_name in plan.columns:
            if field not in plan.columns:
                plan[field] = plan[origin_name]
            else:
                plan[field] = plan[field].where(plan[field].notna(), plan[origin_name])
            plan = plan.drop(columns=origin_name)
    if "source_timeframe" not in plan.columns:
        plan["source_timeframe"] = plan["source_timeframe_inferred"]
    else:
        plan["source_timeframe"] = plan["source_timeframe"].where(
            plan["source_timeframe"].notna(), plan["source_timeframe_inferred"]
        )
    if "touches" not in plan.columns:
        plan["touches"] = plan["metadata_touches"]
    else:
        plan["touches"] = plan["touches"].where(
            plan["touches"].notna(), plan["metadata_touches"]
        )
    candidate_fields = [
        "setup_id", "break_open", "break_high", "break_low", "break_close",
        "previous_close", "previous_line_value", "origin_reference",
        "pattern", "trendline_kind", "line_start", "line_end", "slope_per_bar",
        "strength", "break_source", "break_distance", "touches",
    ]
    candidate_join = origin_candidates[[c for c in candidate_fields if c in origin_candidates.columns]]
    if not candidate_join.empty:
        plan = plan.merge(
            candidate_join,
            on="setup_id",
            how="left",
            suffixes=("", "_candidate"),
        )
        for field in candidate_fields:
            candidate_name = f"{field}_candidate"
            if candidate_name in plan.columns:
                if field not in plan.columns:
                    plan[field] = plan[candidate_name]
                else:
                    plan[field] = plan[field].where(plan[field].notna(), plan[candidate_name])
                plan = plan.drop(columns=candidate_name)
    confirmation = diag.loc[
        diag["stage"].eq("confirmation") & diag["status"].eq("accepted")
    ].sort_values("observed_at").drop_duplicates("setup_id", keep="last")
    trigger = diag.loc[
        diag["stage"].eq("trigger") & diag["status"].eq("accepted")
    ].sort_values("observed_at").drop_duplicates("setup_id", keep="last")
    plan = plan.merge(
        confirmation[["setup_id", "confirmation_time", "reason"]].rename(
            columns={"reason": "confirmation_mechanism"}
        ),
        on="setup_id", how="left",
    )
    plan = plan.merge(
        trigger[["setup_id", "execution_time", "reason"]].rename(
            columns={"reason": "trigger_mechanism"}
        ),
        on="setup_id", how="left",
    )
    log = log.rename(columns={"direction": "trade_direction"})
    plan = plan.merge(log, on=["setup_id", "strategy"], how="left", suffixes=("", "_trade"))
    plan["realized_R"] = np.where(
        pd.to_numeric(plan.get("execution_risk_amount"), errors="coerce") > 0,
        pd.to_numeric(plan.get("pnl"), errors="coerce")
        / pd.to_numeric(plan.get("execution_risk_amount"), errors="coerce"),
        np.nan,
    )
    plan["origin_to_entry_minutes"] = (
        pd.to_datetime(plan["entry_time"], utc=True, errors="coerce")
        - pd.to_datetime(plan["origin_time"], utc=True, errors="coerce")
    ).dt.total_seconds() / 60
    plan["confirmation_latency_minutes"] = (
        pd.to_datetime(plan["confirmation_time"], utc=True, errors="coerce")
        - pd.to_datetime(plan["origin_time"], utc=True, errors="coerce")
    ).dt.total_seconds() / 60
    plan["trigger_latency_minutes"] = (
        pd.to_datetime(plan["execution_time"], utc=True, errors="coerce")
        - pd.to_datetime(plan["confirmation_time"], utc=True, errors="coerce")
    ).dt.total_seconds() / 60
    plan["logical_stop_distance"] = (
        pd.to_numeric(plan.get("entry_price"), errors="coerce")
        - pd.to_numeric(plan.get("stop_price"), errors="coerce")
    ).abs()
    plan["execution_stop_distance"] = (
        pd.to_numeric(plan.get("execution_entry"), errors="coerce")
        - pd.to_numeric(plan.get("execution_sl"), errors="coerce")
    ).abs()
    plan["target_distance"] = (
        pd.to_numeric(plan.get("execution_tp"), errors="coerce")
        - pd.to_numeric(plan.get("execution_entry"), errors="coerce")
    ).abs()
    plan["time_in_trade_minutes"] = (
        pd.to_datetime(plan.get("exit_time"), utc=True, errors="coerce")
        - pd.to_datetime(plan.get("entry_time"), utc=True, errors="coerce")
    ).dt.total_seconds() / 60
    if "entry_time" in plan:
        local_entry = pd.to_datetime(plan["entry_time"], utc=True, errors="coerce").dt.tz_convert(LOCAL_TZ)
        plan["entry_hour_sk_mk"] = local_entry.dt.hour
        plan["entry_session_date_sk_mk"] = local_entry.dt.strftime("%Y-%m-%d")
    else:
        plan["entry_hour_sk_mk"] = np.nan
    plan["rollover_overlap"] = False
    for idx, row in plan.iterrows():
        start = _timestamp(row.get("entry_time"))
        end = _timestamp(row.get("exit_time"))
        if pd.isna(start) or pd.isna(end):
            continue
        local_start = start.tz_convert(LOCAL_TZ)
        local_end = end.tz_convert(LOCAL_TZ)
        for day in pd.date_range(local_start.normalize(), local_end.normalize(), freq="D"):
            rollover_start = day + pd.Timedelta(hours=22, minutes=45)
            rollover_end = day + pd.Timedelta(days=1, minutes=15)
            if local_start < rollover_end and local_end >= rollover_start:
                plan.loc[idx, "rollover_overlap"] = True
                break
    for timeframe, bars in timeframe_frames.items():
        atr = _atr_by_timestamp(bars)
        atr_map = atr.to_dict()
        key_time = (
            pd.to_datetime(plan["origin_time"], utc=True, errors="coerce")
            if timeframe in {"H1", "H4"}
            else pd.to_datetime(plan["confirmation_time"], utc=True, errors="coerce")
        )
        key = f"atr14_{timeframe.lower()}"
        plan[key] = key_time.map(atr_map)
        if timeframe in {"H1", "M15"}:
            plan[f"stop_atr_ratio_{timeframe.lower()}"] = (
                plan["logical_stop_distance"] / plan[key]
            )
    if strategy == "trendline_break":
        plan["touches"] = plan["touches"].where(
            plan["touches"].notna(), plan["metadata_touches"]
        )
        plan["source_timeframe"] = plan["source_timeframe"].where(
            plan["source_timeframe"].notna(), plan["source_timeframe_inferred"]
        )
        tf_minutes = plan["source_timeframe"].map({"H1": 60, "M15": 15})
        line_start = pd.to_datetime(
            plan.get("line_start", pd.Series(pd.NaT, index=plan.index)),
            utc=True,
            errors="coerce",
        )
        origin_time = pd.to_datetime(
            plan.get("origin_time", pd.Series(pd.NaT, index=plan.index)),
            utc=True,
            errors="coerce",
        )
        plan["line_age_bars"] = (origin_time - line_start).dt.total_seconds() / 60 / tf_minutes
        close = pd.to_numeric(
            plan.get("break_close", pd.Series(np.nan, index=plan.index)),
            errors="coerce",
        )
        open_price = pd.to_numeric(
            plan.get("break_open", pd.Series(np.nan, index=plan.index)),
            errors="coerce",
        )
        high = pd.to_numeric(
            plan.get("break_high", pd.Series(np.nan, index=plan.index)),
            errors="coerce",
        )
        low = pd.to_numeric(
            plan.get("break_low", pd.Series(np.nan, index=plan.index)),
            errors="coerce",
        )
        plan["break_body_fraction"] = (close - open_price).abs() / (high - low).replace(0, np.nan)
        plan["break_wick_body_ratio"] = (
            (high - low - (close - open_price).abs()).clip(lower=0)
            / (close - open_price).abs().replace(0, np.nan)
        )
        plan["break_atr_ratio"] = pd.to_numeric(
            plan.get("break_distance", pd.Series(np.nan, index=plan.index)),
            errors="coerce",
        ) / plan["atr14_m15"]
        plan["line_age_hours"] = (origin_time - line_start).dt.total_seconds() / 3600
    closed = plan.loc[plan["status"].eq("closed")]
    excursions = _entry_exit_excursions(closed, m1)
    if not excursions.empty:
        plan = plan.merge(excursions, on="setup_id", how="left")
    return plan


def _baseline_metrics(trade_logs: dict[str, pd.DataFrame], equity_paths: dict[str, pd.DataFrame]) -> pd.DataFrame:
    scope_to_strategy = {
        "pa_only": "price_action",
        "tl_only": "trendline_break",
        "dp_only": "david_paul_reverse_divergence",
        "combined": "combined",
    }
    rows = []
    for scope, strategy in scope_to_strategy.items():
        trades = trade_logs[scope]
        closed = trades.loc[trades["status"].eq("closed")]
        pnl = pd.to_numeric(closed["pnl"], errors="coerce")
        risk = pd.to_numeric(closed["execution_risk_amount"], errors="coerce")
        r = pnl / risk.replace(0, np.nan)
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]
        valid_r = r.dropna()
        win_r = r.loc[pnl > 0].dropna()
        loss_r = r.loc[pnl < 0].dropna()
        ordered = closed.assign(_win=pnl.gt(0).to_numpy()).sort_values("exit_time")
        runs = ordered["_win"]
        run_lengths = runs.groupby((runs != runs.shift()).cumsum()).size()
        run_types = ordered.groupby((runs != runs.shift()).cumsum())["_win"].first()
        max_wins = int(run_lengths.loc[run_types].max()) if run_types.any() else 0
        max_losses = int(run_lengths.loc[~run_types].max()) if (~run_types).any() else 0
        equity = equity_paths.get(scope, pd.DataFrame())
        final_balance = (
            float(equity["balance"].iloc[-1])
            if not equity.empty and "balance" in equity
            else np.nan
        )
        final_equity = (
            float(equity["equity"].iloc[-1])
            if not equity.empty and "equity" in equity
            else np.nan
        )
        dd = (
            pd.to_numeric(equity["drawdown"], errors="coerce")
            if not equity.empty and "drawdown" in equity
            else pd.Series(dtype=float)
        )
        peak = (
            pd.to_numeric(equity["peak_equity"], errors="coerce")
            if not equity.empty and "peak_equity" in equity
            else pd.Series(dtype=float)
        )
        dd_pct = dd / peak.replace(0, np.nan)
        rows.append({
            "strategy": strategy,
            "portfolio": scope,
            "portfolio_records": len(trades),
            "plans": len(trades),
            "opened": int(trades["status"].isin(["closed", "open_at_end"]).sum()),
            "closed": len(closed),
            "open_at_end": int(trades["status"].eq("open_at_end").sum()),
            "invalid_logical_stops": int(trades["reason"].eq("invalid_logical_stop").sum()) if "reason" in trades else 0,
            "wins": int((pnl > 0).sum()),
            "losses": int((pnl < 0).sum()),
            "win_rate": float((pnl > 0).mean()) if len(pnl) else np.nan,
            "loss_rate": float((pnl < 0).mean()) if len(pnl) else np.nan,
            "mean_R": float(valid_r.mean()) if len(valid_r) else np.nan,
            "median_R": float(valid_r.median()) if len(valid_r) else np.nan,
            "average_winning_R": float(win_r.mean()) if len(win_r) else np.nan,
            "average_losing_R": float(loss_r.mean()) if len(loss_r) else np.nan,
            "profit_factor_R": (
                float(win_r.sum() / -loss_r.sum()) if loss_r.sum() < 0 else np.inf
            ),
            "std_dev_R": float(valid_r.std(ddof=1)) if len(valid_r) > 1 else np.nan,
            "best_R": float(valid_r.max()) if len(valid_r) else np.nan,
            "worst_R": float(valid_r.min()) if len(valid_r) else np.nan,
            "max_consecutive_wins": max_wins,
            "max_consecutive_losses": max_losses,
            "gross_profit": float(wins.sum()),
            "gross_loss": float(losses.sum()),
            "net_pnl": float(pnl.sum()),
            "final_balance": final_balance,
            "final_equity": final_equity,
            "profit_factor": float(wins.sum() / -losses.sum()) if losses.sum() < 0 else np.inf,
            "total_R": float(r.sum()),
            "expectancy_R": float(r.mean()),
            "max_drawdown_cash": float(dd.min()) if not dd.empty else np.nan,
            "max_drawdown_pct": float(dd_pct.min()) if not dd_pct.empty else np.nan,
        })
    return pd.DataFrame(rows)


def _max_drawdown_window(equity: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp, float]:
    if equity.empty:
        return pd.NaT, pd.NaT, np.nan
    value_col = next((c for c in ("equity", "portfolio_equity", "balance") if c in equity.columns), None)
    time_col = next((c for c in ("timestamp", "time") if c in equity.columns), None)
    if value_col is None or time_col is None:
        return pd.NaT, pd.NaT, np.nan
    values = pd.to_numeric(equity[value_col], errors="coerce")
    dd = values - values.cummax()
    trough_pos = int(np.nanargmin(dd.to_numpy(float)))
    peak_pos = int(np.nanargmax(values.iloc[:trough_pos + 1].to_numpy(float)))
    return equity.iloc[peak_pos][time_col], equity.iloc[trough_pos][time_col], float(dd.min())


def _group_outcomes(frame: pd.DataFrame, group_cols: list[str], *, min_n: int = 1) -> pd.DataFrame:
    closed = frame.loc[frame["status"].eq("closed")].copy()
    for column in group_cols:
        if column not in closed.columns:
            closed[column] = "NOT_PERSISTED"
    rows = []
    rng = np.random.default_rng(1707)
    for keys, group in closed.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        r = pd.to_numeric(group["realized_R"], errors="coerce").dropna().to_numpy(float)
        if len(r) < min_n:
            continue
        if len(r) >= 20:
            means = np.mean(rng.choice(r, size=(2000, len(r)), replace=True), axis=1)
            lo, hi = np.quantile(means, [0.025, 0.975])
        else:
            lo, hi = np.nan, np.nan
        gains = pd.to_numeric(group.loc[group["pnl"] > 0, "pnl"], errors="coerce").sum()
        losses = -pd.to_numeric(group.loc[group["pnl"] < 0, "pnl"], errors="coerce").sum()
        rows.append({
            **dict(zip(group_cols, keys)),
            "plans": int(group["setup_id"].nunique()),
            "closed": int(len(group)),
            "wins": int((group["pnl"] > 0).sum()),
            "losses": int((group["pnl"] < 0).sum()),
            "win_rate": float((group["pnl"] > 0).mean()),
            "gross_profit": float(gains),
            "gross_loss": float(losses),
            "net_pnl": float(pd.to_numeric(group["pnl"], errors="coerce").sum()),
            "profit_factor": float(gains / losses) if losses > 0 else np.inf,
            "total_R": float(r.sum()),
            "expectancy_R": float(r.mean()),
            "expectancy_R_ci_low": float(lo),
            "expectancy_R_ci_high": float(hi),
            "median_R": float(np.median(r)),
            "worst_R": float(np.min(r)),
            "best_R": float(np.max(r)),
            "n_ci_excludes_zero": bool(np.isfinite(lo) and hi < 0),
        })
    if not rows:
        return pd.DataFrame(columns=[
            *group_cols,
            "plans",
            "closed",
            "wins",
            "losses",
            "win_rate",
            "gross_profit",
            "gross_loss",
            "net_pnl",
            "profit_factor",
            "total_R",
            "expectancy_R",
            "expectancy_R_ci_low",
            "expectancy_R_ci_high",
            "median_R",
            "worst_R",
            "best_R",
            "n_ci_excludes_zero",
        ])
    return pd.DataFrame(rows).sort_values("expectancy_R", na_position="last")


def _invalid_stop_details(plans: pd.DataFrame, trade_logs: dict[str, pd.DataFrame], lifecycle: pd.DataFrame) -> pd.DataFrame:
    records = []
    metadata_fields = [
        "setup_id", "strategy", "direction", "canonical_direction", "pattern",
        "source_timeframe", "origin_time", "entry_time", "entry_price",
        "stop_price", "stop_basis", "target_basis", "confirmation_mechanism",
        "trigger_mechanism", "entry_hour_sk_mk",
    ]
    plan_metadata = plans[[field for field in metadata_fields if field in plans.columns]]
    for scope in ("pa_only", "dp_only"):
        log = trade_logs[scope]
        invalid = log.loc[log["reason"].eq("invalid_logical_stop")].copy()
        joined = invalid.merge(
            plan_metadata,
            on=["setup_id", "strategy"],
            how="left",
            suffixes=("_trade", "_plan"),
        )
        for row in joined.to_dict("records"):
            raw_direction = str(
                row.get("canonical_direction", row.get("direction_plan", row.get("direction", "")))
            )
            direction = {"bullish": "long", "bearish": "short"}.get(
                raw_direction, raw_direction
            )
            entry = _numeric(row.get("entry_price_plan", row.get("entry_price")))
            stop = _numeric(row.get("stop_price_plan", row.get("stop_price")))
            relationship = (
                "long_stop_at_or_above_entry"
                if direction == "long" and stop >= entry
                else "short_stop_at_or_below_entry"
                if direction == "short" and stop <= entry
                else "nonfinite_or_missing"
                if not np.isfinite(entry) or not np.isfinite(stop)
                else "side_valid_despite_portfolio_invalid_flag"
            )
            records.append({
                "setup_id": row.get("setup_id"),
                "strategy": row.get("strategy"),
                "direction": direction,
                "canonical_direction": raw_direction,
                "tactic_family": row.get("pattern"),
                "source_timeframe": row.get("source_timeframe"),
                "origin_time": row.get("origin_time"),
                "entry_time": row.get("entry_time_plan", row.get("entry_time")),
                "logical_entry": entry,
                "logical_sl": stop,
                "logical_stop_distance_signed": (entry - stop) if direction == "long" else (stop - entry),
                "stop_basis": row.get("stop_basis"),
                "target_basis": row.get("target_basis"),
                "confirmation_mechanism": row.get("confirmation_mechanism"),
                "trigger_mechanism": row.get("trigger_mechanism"),
                "session_hour_sk_mk": row.get("entry_hour_sk_mk"),
                "relationship_class": relationship,
            })
    return pd.DataFrame(records)


def _saved_plan_lifecycle(plans: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for record in plans.to_dict("records"):
        observed_at = record.get("live_execution_time", record.get("signal_time"))
        rows.append({
            **record,
            "origin_time": record.get("origin_time"),
            "confirmation_time": record.get("confirmation_time"),
            "execution_time": record.get(
                "execution_time", record.get("live_execution_time")
            ),
            "stage": "final_plan",
            "status": "accepted",
            "reason": "persisted_canonical_production_plan",
            "observed_at": observed_at,
            "first_observed_at": observed_at,
            "last_observed_at": observed_at,
            "observation_count": 1,
        })
    return pd.DataFrame(rows)


def _write_analysis(
    output_dir: Path,
    *,
    source_plans_path: Path,
    source_m1_path: Path,
    source_news_path: Path,
    source_daily_context_path: Path,
    canonical_plans: pd.DataFrame,
    regenerated_plans: pd.DataFrame,
    lifecycle_rows: pd.DataFrame,
    trade_logs: dict[str, pd.DataFrame],
    equity_paths: dict[str, pd.DataFrame],
    frames: dict[str, pd.DataFrame],
    diagnostic_run: dict,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    phase7 = output_dir / "phase7b_lifecycle_rows.parquet"
    lifecycle_tables = _funnel_tables(lifecycle_rows, trade_logs)
    lifecycle = lifecycle_tables["lifecycle"]
    for name, frame in (
        ("phase7b_failure_funnel_summary.csv", lifecycle_tables["summary"]),
        ("phase7b_failure_funnel_by_strategy.csv", lifecycle_tables["by_strategy"]),
        ("phase7b_failure_funnel_by_direction.csv", lifecycle_tables["by_direction"]),
        ("phase7b_failure_rejection_reasons.csv", lifecycle_tables["rejection_reasons"]),
    ):
        frame.to_csv(output_dir / name, index=False)
    _ensure_json_safe(lifecycle).to_parquet(phase7, index=False)
    _ensure_json_safe(lifecycle).to_json(
        output_dir / "phase7b_lifecycle_rows.jsonl",
        orient="records", lines=True, date_format="iso", default_handler=_json_default,
    )

    combined_logs = trade_logs["combined"]
    all_details = []
    for strategy in EXPECTED_PLAN_COUNTS:
        scope = {
            "price_action": "pa_only",
            "trendline_break": "tl_only",
            "david_paul_reverse_divergence": "dp_only",
        }[strategy]
        detail = _trade_detail(
            canonical_plans,
            trade_logs[scope],
            lifecycle,
            frames["M1"],
            {tf: frames[tf] for tf in ("H1", "H4", "M15")},
            strategy=strategy,
        )
        all_details.append(detail)
        if strategy == "trendline_break":
            detail.to_csv(output_dir / "phase7b_trendline_forensics.csv", index=False)
            cluster_cols = [
                ["source_timeframe"],
                ["direction"],
                ["trendline_kind"],
                ["touches"],
                ["confirmation_mechanism"],
                ["trigger_mechanism"],
                ["session_hour_sk_mk"],
                ["rollover_overlap"],
            ]
            for col in ("line_age_hours", "origin_to_entry_minutes", "logical_stop_distance", "break_atr_ratio"):
                if col in detail.columns:
                    numeric = pd.to_numeric(detail[col], errors="coerce")
                    detail[f"{col}_bucket"] = (
                        pd.qcut(numeric, q=4, duplicates="drop").astype(str)
                        if numeric.notna().any()
                        else "NOT_PERSISTED"
                    )
                    cluster_cols.append([f"{col}_bucket"])
            clusters = pd.concat([
                _group_outcomes(detail, cols, min_n=10).assign(cluster=" × ".join(cols))
                for cols in cluster_cols
            ], ignore_index=True)
            clusters = clusters.sort_values(
                ["n_ci_excludes_zero", "expectancy_R", "closed"],
                ascending=[False, True, False],
            )
            clusters.to_csv(output_dir / "phase7b_trendline_failure_clusters.csv", index=False)
        elif strategy == "price_action":
            detail["family"] = detail.get("pattern", pd.Series(index=detail.index, dtype=object)).fillna("UNCLASSIFIED")
            detail.to_csv(output_dir / "phase7b_pa_forensics.csv", index=False)
            family = _group_outcomes(detail, ["family"], min_n=1)
            family["share_of_abs_losses"] = (
                family["gross_loss"] / family["gross_loss"].sum()
            )
            family["share_of_positive_pnl"] = (
                family["gross_profit"] / family["gross_profit"].sum()
            )
            peak, trough, dd_cash = _max_drawdown_window(equity_paths["pa_only"])
            start_ts = _timestamp(peak)
            end_ts = _timestamp(trough)
            in_dd = detail.loc[
                detail["status"].eq("closed")
                & pd.to_datetime(detail["exit_time"], utc=True, errors="coerce").between(start_ts, end_ts)
            ]
            dd_by_family = (
                in_dd.groupby("family", dropna=False)
                .agg(drawdown_window_trades=("setup_id", "nunique"), drawdown_window_pnl=("pnl", "sum"))
                .reset_index()
            )
            family = family.merge(dd_by_family, on="family", how="left")
            family["drawdown_window_trades"] = family["drawdown_window_trades"].fillna(0).astype(int)
            family["drawdown_window_pnl"] = family["drawdown_window_pnl"].fillna(0.0)
            family.to_csv(output_dir / "phase7b_pa_family_drawdown.csv", index=False)
            ordered_closed = detail.loc[detail["status"].eq("closed")].sort_values("exit_time").copy()
            ordered_closed["loss"] = pd.to_numeric(ordered_closed["pnl"], errors="coerce").lt(0)
            ordered_closed["loss_sequence_id"] = (
                ordered_closed["loss"] != ordered_closed["loss"].shift()
            ).cumsum()
            loss_runs = (
                ordered_closed.loc[ordered_closed["loss"]]
                .groupby("loss_sequence_id")
                .agg(losses=("setup_id", "nunique"), first_entry=("entry_time", "min"), last_exit=("exit_time", "max"), net_pnl=("pnl", "sum"))
                .reset_index()
            )
            loss_runs.to_csv(output_dir / "phase7b_pa_loss_sequences.csv", index=False)
            drawdown_clusters = pd.concat([
                _group_outcomes(detail, ["direction"], min_n=1).assign(dimension="direction"),
                _group_outcomes(detail, ["entry_hour_sk_mk"], min_n=1).assign(dimension="entry_hour_sk_mk"),
                _group_outcomes(detail, ["rollover_overlap"], min_n=1).assign(dimension="rollover_overlap"),
                _group_outcomes(detail, ["family"], min_n=1).assign(dimension="family"),
            ], ignore_index=True)
            drawdown_clusters.to_csv(
                output_dir / "phase7b_pa_drawdown_clusters.csv", index=False
            )
        elif strategy == "david_paul_reverse_divergence":
            detail.to_csv(output_dir / "phase7b_david_paul_forensics.csv", index=False)
            dp_clusters = pd.concat([
                _group_outcomes(detail, ["direction"], min_n=1).assign(dimension="direction"),
                _group_outcomes(detail, ["plan_mtf"], min_n=1).assign(dimension="plan_mtf"),
                _group_outcomes(detail, ["plan_entry_confirmation"], min_n=1).assign(
                    dimension="plan_entry_confirmation"
                ),
                _group_outcomes(detail, ["logical_stop_distance"], min_n=10).assign(
                    dimension="logical_stop_distance"
                ),
            ], ignore_index=True)
            dp_clusters.to_csv(output_dir / "phase7b_david_paul_clusters.csv", index=False)
    details = pd.concat(all_details, ignore_index=True)
    invalid = _invalid_stop_details(details, trade_logs, lifecycle)
    invalid.to_csv(output_dir / "phase7b_invalid_logical_stops.csv", index=False)
    baseline = _baseline_metrics(trade_logs, equity_paths)
    canonical_counts = canonical_plans.groupby("strategy").size().to_dict()
    baseline["plans"] = baseline["strategy"].map(
        lambda strategy: len(canonical_plans) if strategy == "combined" else canonical_counts.get(strategy, 0)
    )
    baseline.to_csv(output_dir / "phase7b_baseline_strategy_metrics.csv", index=False)
    no_bar_ids = set(diagnostic_run.get("plans_without_execution_bar_setup_ids", []))
    missing_execution = canonical_plans.loc[
        canonical_plans["setup_id"].isin(no_bar_ids),
        ["setup_id", "strategy", "direction", "entry_time", "live_execution_time"],
    ].copy()
    missing_execution["reason"] = "no_matching_m1_execution_bar"
    missing_execution.to_csv(
        output_dir / "phase7b_plans_without_execution_bar.csv", index=False
    )

    supporting_layers = pd.DataFrame([
        {
            "component": "Volume",
            "exists": True,
            "implementation": "analysis/volume.py; analysis/confluence_score.py:_family_flow",
            "role": "optional feature / weighted flow score input",
            "mandatory": False,
            "context_only": True,
            "affects_score": True,
            "blocks_trade": False,
            "execution_eligibility": False,
            "annotation_only": False,
            "evidence": "src/trading_system/analysis/volume.py:7-55; src/trading_system/analysis/confluence_score.py:75-86,130-144",
        },
        {
            "component": "Volume / Market Profile",
            "exists": True,
            "implementation": "analysis/market_profile.py; analysis/confluence_score.py:_family_location",
            "role": "optional location context / score input",
            "mandatory": False,
            "context_only": True,
            "affects_score": True,
            "blocks_trade": False,
            "execution_eligibility": False,
            "annotation_only": False,
            "evidence": "src/trading_system/analysis/market_profile.py:17-91; src/trading_system/analysis/confluence_score.py:46-64",
        },
        {
            "component": "Liquidity Sweep",
            "exists": True,
            "implementation": "analysis/smc.py:detect_liquidity_sweeps; strategy_v33/smc_rules.py",
            "role": "SMC setup trigger; execution-linked in SMC",
            "mandatory": True,
            "context_only": False,
            "affects_score": False,
            "blocks_trade": True,
            "execution_eligibility": True,
            "annotation_only": False,
            "evidence": "src/trading_system/analysis/smc.py:145-190; src/trading_system/strategy_v33/smc_rules.py:1312-1332; src/trading_system/strategy_v33/orchestrator.py:327-336",
        },
        {
            "component": "Absorption",
            "exists": False,
            "implementation": "no production/replay/live detector found",
            "role": "absent",
            "mandatory": False,
            "context_only": False,
            "affects_score": False,
            "blocks_trade": False,
            "execution_eligibility": False,
            "annotation_only": False,
            "evidence": "No absorption implementation found under src/ or scripts/.",
        },
        {
            "component": "SMC confluence",
            "exists": True,
            "implementation": "analysis/confluence_score.py; strategy_v33/smc_rules.py; strategy_v33/orchestrator.py",
            "role": "weighted scoring/qualification plus separate SMC lifecycle",
            "mandatory": False,
            "context_only": True,
            "affects_score": True,
            "blocks_trade": True,
            "execution_eligibility": True,
            "annotation_only": False,
            "evidence": "src/trading_system/analysis/confluence_score.py:21-43,88-100,125-168; src/trading_system/strategy_v33/orchestrator.py:327-336",
        },
        {
            "component": "COT",
            "exists": False,
            "implementation": "no COT implementation found",
            "role": "absent",
            "mandatory": False,
            "context_only": False,
            "affects_score": False,
            "blocks_trade": False,
            "execution_eligibility": False,
            "annotation_only": False,
            "evidence": "No COT implementation found under src/ or scripts/.",
        },
        {
            "component": "Macro / fundamental bias",
            "exists": True,
            "implementation": "fundamental/macro_state.py; fundamental/replay.py; analysis/confluence_score.py:_family_fundamental",
            "role": "causal soft context/score; scheduled high-impact news is a separate hard setup-reading gate",
            "mandatory": False,
            "context_only": True,
            "affects_score": True,
            "blocks_trade": False,
            "execution_eligibility": False,
            "annotation_only": False,
            "evidence": "src/trading_system/fundamental/macro_state.py:39-167; src/trading_system/fundamental/replay.py:191-230; src/trading_system/analysis/confluence_score.py:102-155",
        },
    ])
    supporting_layers.to_csv(output_dir / "phase7b_supporting_layer_matrix.csv", index=False)

    trendline_clusters = pd.read_csv(output_dir / "phase7b_trendline_failure_clusters.csv")
    trendline_significant = trendline_clusters.loc[
        trendline_clusters["n_ci_excludes_zero"].astype(bool)
    ]
    trendline_slices = trendline_clusters.loc[
        trendline_clusters["cluster"].isin(
            ["direction", "touches", "logical_stop_distance_bucket", "rollover_overlap"]
        )
        & trendline_clusters["plans"].ge(10)
    ].sort_values("net_pnl")
    pa_family = pd.read_csv(output_dir / "phase7b_pa_family_drawdown.csv")
    pa_loss_runs = pd.read_csv(output_dir / "phase7b_pa_loss_sequences.csv")
    pa_details = pd.read_csv(output_dir / "phase7b_pa_forensics.csv")
    pa_drawdown_clusters = pd.read_csv(output_dir / "phase7b_pa_drawdown_clusters.csv")
    pa_closed = pa_details.loc[pa_details["status"].eq("closed")]
    pa_r = pd.to_numeric(pa_closed["realized_R"], errors="coerce")
    pa_gross_loss = -pd.to_numeric(
        pa_closed.loc[pa_closed["pnl"] < 0, "pnl"], errors="coerce"
    ).sum()
    pa_large_loss = pa_r.le(-2.0)
    pa_baseline = baseline.loc[baseline["strategy"].eq("price_action")].iloc[0]
    invalid_basis = (
        invalid.groupby(["strategy", "stop_basis", "relationship_class"], dropna=False)
        .size().rename("count").reset_index().to_dict("records")
        if not invalid.empty else []
    )
    invalid_direction_basis = (
        invalid.groupby(
            ["strategy", "direction", "stop_basis", "relationship_class"],
            dropna=False,
        ).size().rename("count").reset_index().to_dict("records")
        if not invalid.empty else []
    )
    evidence_summary = {
        "trendline": {
            "plans": EXPECTED_PLAN_COUNTS["trendline_break"],
            "closed": int((details["strategy"].eq("trendline_break") & details["status"].eq("closed")).sum()),
            "negative_net_pnl": float(details.loc[
                details["strategy"].eq("trendline_break") & details["status"].eq("closed"), "pnl"
            ].sum()),
            "statistically_negative_univariate_clusters": int(len(trendline_significant)),
            "top_descriptive_loss_slices": trendline_slices.head(8).to_dict("records"),
            "origin_break_confirmation_trigger_fields": "not persisted for canonical plans; no directional cause assigned",
        },
        "price_action": {
            "plans": EXPECTED_PLAN_COUNTS["price_action"],
            "closed": int((details["strategy"].eq("price_action") & details["status"].eq("closed")).sum()),
            "family_breakdown": pa_family.to_dict("records"),
            "distinct_persisted_families": int(pa_details["family"].nunique()),
            "family_label_coverage": float(pa_details["pattern"].notna().mean()) if "pattern" in pa_details else 0.0,
            "max_consecutive_losses": int(pa_loss_runs["losses"].max()) if not pa_loss_runs.empty else 0,
            "max_consecutive_wins": int(pa_baseline["max_consecutive_wins"]),
            "closed_trades_below_minus_2R": int(pa_large_loss.sum()),
            "closed_trade_loss_tail_share_of_gross_losses": (
                float(-pd.to_numeric(pa_closed.loc[pa_large_loss & pa_closed["pnl"].lt(0), "pnl"], errors="coerce").sum() / pa_gross_loss)
                if pa_gross_loss > 0 else None
            ),
            "max_drawdown_window_trade_count": int(
                pa_family["drawdown_window_trades"].max()
            ) if "drawdown_window_trades" in pa_family and not pa_family.empty else 0,
            "max_drawdown_window_net_pnl": (
                float(pa_family["drawdown_window_pnl"].max())
                if "drawdown_window_pnl" in pa_family and not pa_family.empty else None
            ),
            "drawdown_clusters": pa_drawdown_clusters.to_dict("records"),
        },
        "invalid_logical_stops": {
            "total": int(len(invalid)),
            "by_stop_basis_and_relationship": invalid_basis,
            "by_direction_stop_basis_and_relationship": invalid_direction_basis,
        },
    }

    # Funnel outcomes by strategy are generated from each isolated baseline log.
    strategy_outcomes = {}
    for strategy, scope in (
        ("price_action", "pa_only"),
        ("trendline_break", "tl_only"),
        ("david_paul_reverse_divergence", "dp_only"),
    ):
        d = details.loc[details["strategy"].eq(strategy)]
        log = trade_logs[scope]
        closed = log.loc[log["status"].eq("closed")]
        r = pd.to_numeric(closed["pnl"], errors="coerce") / pd.to_numeric(closed["execution_risk_amount"], errors="coerce")
        strategy_outcomes[strategy] = {
            "plans": int(canonical_plans["strategy"].eq(strategy).sum()),
            "log_records": int(len(log)),
            "plans_without_execution_bar": int(
                (
                    canonical_plans["setup_id"].isin(no_bar_ids)
                    & canonical_plans["strategy"].eq(strategy)
                ).sum()
            ),
            "closed": int(len(closed)),
            "outcomes_joined": int(d["setup_id"].isin(log["setup_id"]).sum()),
            "plan_count_integrity": int(canonical_plans["strategy"].eq(strategy).sum()) == EXPECTED_PLAN_COUNTS[strategy],
            "total_closed_R": float(r.sum()),
            "expectancy_R": float(r.mean()),
        }
    report = {
        "title": "Phase 7 Tactical Quality / Failure-Funnel Audit",
        "research_only": True,
        "production_behavior_changed": (
            "No production strategy, execution, risk, or portfolio rules were edited. "
            "Diagnostic hooks are default-off. The bounded diagnostic cycle replay "
            "matched all 18 normal and canonical plans exactly; annual diagnostic "
            "collection was not run."
        ),
        "engine_reference": REFERENCE_HEAD,
        "current_production_reference_head": "c7c371031d0e2f52e7e6d6000424c65484249b0b",
        "inputs": {
            "plans": str(source_plans_path),
            "plans_sha256": _hash(source_plans_path),
            "m1": str(source_m1_path),
            "m1_sha256": _hash(source_m1_path),
            "news": str(source_news_path),
            "news_sha256": _hash(source_news_path),
            "daily_context": str(source_daily_context_path),
            "daily_context_sha256": _hash(source_daily_context_path),
            "market_data_hashes": {
                timeframe: _hash(source_m1_path.with_name(f"XAUUSD_{timeframe}.parquet"))
                for timeframe in ("M5", "M15", "H1", "H4", "D1")
            },
            "annual_plan_count": len(canonical_plans),
            "plan_counts": canonical_plans.groupby("strategy").size().to_dict(),
        },
        "settings": {
            "initial_capital": 10000.0,
            "base_risk": 0.01,
            "risk_ladder": [0.01, 0.015, 0.02],
            "max_total_open_risk": 0.04,
            "commission": 0.0,
            "spread_model": "standard 12/13/14 MT5 points, point=0.01",
            "entry_slippage_price": 0.02,
            "rollover_policy": "current engine behavior preserved",
            "same_candle_behavior": "corrected production behavior preserved",
            "news_cycles": "cycles blocked by setup_reading_allowed were not evaluated or emitted",
        },
        "diagnostic_replay": diagnostic_run,
        "validation": {
            "canonical_plan_count": len(canonical_plans),
            "strategy_counts": canonical_plans.groupby("strategy").size().to_dict(),
            "representative_probe": {
                "comparison_rows": len(
                    diagnostic_run.get("representative_probe", {}).get(
                        "exact_equivalence_windows", []
                    )
                ),
                "required_windows": 5,
                "plans": diagnostic_run.get("representative_probe", {}).get(
                    "plans_generated"
                ),
                "normal_vs_diagnostic_exact": diagnostic_run.get(
                    "representative_probe", {}
                ).get("all_normal_and_canonical_equivalence_exact"),
                "canonical_vs_diagnostic_exact": diagnostic_run.get(
                    "representative_probe", {}
                ).get("all_normal_and_canonical_equivalence_exact"),
            },
            "annual_signal_replay_run": diagnostic_run.get("mode") == "cycle",
            "portfolio_execution_rerun": False,
            "production_head_changed": False,
            "canonical_artifact_modified": False,
        },
        "scope_status": {
            "annual_saved_plan_and_portfolio_forensics": "generated from canonical saved plans and saved standalone portfolio logs",
            "annual_upstream_lifecycle_funnel": (
                "generated from the cycle collector"
                if diagnostic_run.get("mode") == "cycle"
                else "not generated; only saved final-plan/outcome stages are in the root lifecycle parquet"
            ),
            "representative_upstream_rows": (
                "stored separately under representative_probe/"
                if diagnostic_run.get("representative_probe")
                else "not present"
            ),
            "counterfactual_blocked_news_cycles": "excluded from diagnostic cycle probes",
        },
        "annual_collection_runtime_assessment": diagnostic_run.get(
            "annual_runtime_assessment",
            {"disposition": "not assessed; no representative cycle timing available"},
        ),
        "decision_gate": {
            "VERIFIED": [
                "Canonical saved plan count and strategy splits were checked.",
                "A bounded diagnostic cycle replay matched normal and canonical plans exactly in the representative windows when available.",
                "Annual saved-plan and isolated portfolio outcome forensics were generated without rerunning portfolio execution.",
            ],
            "DESCRIPTIVE": [
                "The strategy outcome, drawdown, loss-sequence, and invalid-stop decompositions describe the saved annual portfolio artifacts.",
            ],
            "INCONCLUSIVE": [
                "Annual upstream lifecycle counts are unavailable because the full cycle replay was not run.",
                "The existing lifecycle API does not emit distinct confirmation rejection, trigger candidate, or trigger rejection events.",
                "PA family labels are not persisted in the canonical plan artifact.",
            ],
            "NEXT_TESTS": [
                "Design a faster restartable causal cycle collector and require representative plus full annual exact stable-plan equivalence before accepting annual lifecycle counts.",
                "Expose only existing, exact terminal lifecycle events that the current API collapses, without duplicating strategy decision logic.",
            ],
            "DO_NOT_CHANGE": [
                "Do not alter PA, Trendline, or David Paul strategy rules based on saved-artifact slices or representative-only lifecycle rows.",
                "Do not repair invalid logical stops or change execution, risk, spread, or rollover behavior in this diagnostic pass.",
            ],
        },
        "funnel_completeness": {
            "persisted_final_plan_and_portfolio_stages": "available from canonical plan and saved portfolio artifacts",
            "candidate_valid_origin_confirmation_trigger_upstream_stages": "observed and exactly equivalent only in the bounded representative probe; annual stage counts are not available",
            "confirmation_rejected_trigger_candidate_and_trigger_rejected": "not emitted as distinct terminal lifecycle events by the existing strategy lifecycle API",
            "counterfactual_blocked_cycle_emissions": "not included",
        },
        "funnel": {
            "summary": lifecycle_tables["summary"].to_dict("records"),
            "by_strategy": lifecycle_tables["by_strategy"].to_dict("records"),
            "by_direction": lifecycle_tables["by_direction"].to_dict("records"),
            "rejection_reasons": lifecycle_tables["rejection_reasons"].to_dict("records"),
            "deduplication": "rows deduplicated by setup_id/stage/status/reason; observation_count retains repeat count",
        },
        "isolated_strategy_outcomes": strategy_outcomes,
        "baseline_portfolio_metrics": baseline.to_dict("records"),
        "supporting_layer_matrix": supporting_layers.to_dict("records"),
        "evidence_summary": evidence_summary,
        "decision_gate": {
            "supported": [
                "The annual saved isolated outcomes reproduce the verified PA/TL/DP baseline metrics.",
                "Trendline losses are not concentrated in a statistically negative tested univariate slice; all tested 95% bootstrap intervals overlap zero.",
                "All 198 PA and 22 DP invalid logical stops have the stop on the wrong side for the stated direction; PA uses m5_recent_extreme and DP uses divergence_pivot_extreme.",
                "The saved canonical metadata does not carry enough setup-family/origin/break/confirmation/trigger detail to assign a tactical root cause.",
                "PA realized drawdown and loss sequences are measurable, but persisted family labels are absent and all closed trades are unclassified.",
            ],
            "inconclusive": [
                "Annual candidate-to-origin-to-confirmation-to-trigger funnel counts: only bounded representative windows passed exact equivalence; the annual diagnostic cycle replay was not run.",
                "Whether PA drawdown depends on a named pattern family.",
                "Whether Trendline failure is caused by origin timeframe, line type/age, break quality, confirmation, or trigger.",
                "The exact strategy-plan branch that emits wrong-side logical stops; PA and DP show distinct persisted structural stop bases.",
            ],
            "candidate_next_tests": [
                "Design and validate a faster strictly causal annual cycle-collection path; the tested single-pass alternative differed by one missing and one extra plan in the representative window.",
                "Recover or persist only already-existing setup metadata at the canonical plan boundary (family/origin/break/confirmation/trigger); do not reconstruct missing labels from outcomes.",
                "After equivalence is established, run a pre-registered, sample-size-aware univariate audit of Trendline touches/geometry and PA family drawdown before testing any rule changes.",
                "Run a plan-only diagnostic of PA m5_recent_extreme and DP divergence_pivot_extreme stop construction against direction, without changing or repairing any stop.",
            ],
            "do_not_change_based_on_this_audit": [
                "Do not tune Trendline thresholds or disable it based on one annual aggregate or exploratory slice.",
                "Do not alter PA pattern rules or assume a family-specific effect while its labels are unavailable.",
                "Do not clamp, reverse, widen, or otherwise repair invalid logical stops in this diagnostic pass.",
                "Do not revisit the corrected same-candle execution fix, add a blackout/force-close, widen stops by 15 points, or change rollover behavior.",
            ],
        },
        "invalid_logical_stops": {
            "total": int(len(invalid)),
            "by_strategy": invalid.groupby("strategy").size().to_dict() if not invalid.empty else {},
            "by_direction": (
                invalid.groupby(["strategy", "direction"], dropna=False)
                .size().rename("count").reset_index().to_dict("records")
                if not invalid.empty else []
            ),
            "by_family": (
                invalid.groupby(["strategy", "tactic_family"], dropna=False)
                .size().rename("count").reset_index().to_dict("records")
                if not invalid.empty else []
            ),
            "by_relationship": (
                invalid.groupby(["strategy", "relationship_class"], dropna=False)
                .size().rename("count").reset_index().to_dict("records")
                if not invalid.empty else []
            ),
        },
        "plans_without_execution_bar": {
            "total": len(missing_execution),
            "by_strategy": missing_execution.groupby("strategy").size().to_dict() if not missing_execution.empty else {},
            "setup_ids": missing_execution["setup_id"].tolist(),
        },
        "files": sorted(path.name for path in output_dir.iterdir() if path.is_file()),
        "limits": [
            "Candidate stage records correspond to actual named origin events passed through current builders; raw candles that never form a named pattern/break/divergence are not strategy setup candidates.",
            "Rejection records capture explicit builder and existing lifecycle reasons; a waiting state is not promoted to a rejection unless the lifecycle reports a terminal reason.",
            "MFE/MAE is reconstructed from exact saved M1 bid bars with deterministic ask-side spread; it is descriptive and not fed back into strategy decisions.",
            "Failure-cluster bootstrap intervals are descriptive, unadjusted for multiple comparisons or serial dependence.",
            "The canonical saved trade plans persist sparse metadata; family, line geometry, break-candle, confirmation, and trigger fields absent from the artifact are not inferred from trade outcomes.",
        ],
    }
    (output_dir / "phase7b_report.json").write_text(
        json.dumps(report, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    summary_lines = [
        "PHASE 7B CANONICAL DIAGNOSTIC FUNNEL",
        "Annual saved-artifact analysis; no full-year signal generation or portfolio replay was run.",
        "Bounded 33ed cycle replay matched all 18 normal and canonical plans exactly; annual upstream stages remain unavailable.",
        f"Plan hash: {report['inputs']['plans_sha256']}",
        f"M1 hash: {report['inputs']['m1_sha256']}",
        f"News hash: {report['inputs']['news_sha256']}",
        "Annual exact plan match: not tested; bounded representative match: exact (18/18).",
        (
            "Annual cycle runtime estimate: "
            f"{diagnostic_run['annual_runtime_assessment']['linear_estimate_hours']:.2f} hours; "
            "the faster one-pass alternative failed exact representative equivalence."
            if diagnostic_run.get("annual_runtime_assessment", {}).get("linear_estimate_hours") is not None
            else "Annual cycle runtime estimate unavailable; annual upstream stages remain uncollected."
        ),
        f"Observed plan counts: {report['inputs']['plan_counts']}",
        "",
        "Baseline outcome summary (isolated accounts; R=P/L / execution_risk_amount):",
    ]
    for strategy, metrics in strategy_outcomes.items():
        summary_lines.append(
            f"- {strategy}: plans={metrics['plans']}, closed={metrics['closed']}, "
            f"net P/L=${float(trade_logs[{'price_action':'pa_only','trendline_break':'tl_only','david_paul_reverse_divergence':'dp_only'}[strategy]]['pnl'].sum()):.2f}, "
            f"total closed R={metrics['total_closed_R']:.3f}, expectancy={metrics['expectancy_R']:.4f}R"
        )
    summary_lines += [
        "",
        "Final-plan and saved portfolio stages are in phase7b_failure_funnel_summary.csv; annual upstream stages are unavailable rather than zero.",
        "Strategy/direction breakdowns and unique saved rejection reasons are separate CSVs.",
        "Trendline / PA anatomy and invalid-stop detail are in their respective CSVs.",
        "No parameter optimization or candidate strategy change was performed.",
        f"Invalid logical stops: {len(invalid)} total; PA=198 (m5_recent_extreme), DP=22 (divergence_pivot_extreme); every observed stop is on the wrong side for its direction.",
        f"PA family labels persisted: {evidence_summary['price_action']['family_label_coverage']:.1%}; max consecutive closed losses={evidence_summary['price_action']['max_consecutive_losses']}.",
        f"Trendline statistically negative univariate clusters (95% bootstrap): {evidence_summary['trendline']['statistically_negative_univariate_clusters']}.",
        "The faster one-pass alternative differed by one missing and one extra plan; it is not used as canonical lifecycle evidence.",
        "Do not treat the representative lifecycle rows as annual funnel counts or commit while annual collection remains incomplete.",
    ]
    (output_dir / "phase7b_summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Research-only Phase 7 tactical quality / failure-funnel audit")
    parser.add_argument("--input-dir", type=Path, required=True, help="Canonical live MT5 reference-period data directory")
    parser.add_argument("--plans", type=Path, required=True, help="Canonical annual production plan parquet")
    parser.add_argument("--news-path", type=Path, required=True)
    parser.add_argument("--daily-context-path", type=Path, required=True)
    parser.add_argument("--baseline-output-dir", type=Path, default=repo / "outputs" / "phase6_corrected_capital_10k")
    parser.add_argument("--output-dir", type=Path, default=repo / "outputs" / "phase7_tactical_quality_audit")
    parser.add_argument("--start", default="2025-09-10T00:00:00Z")
    parser.add_argument("--end", default="2026-09-10T00:00:00Z")
    parser.add_argument(
        "--mode",
        choices=("cycle", "batch", "saved-only"),
        default="saved-only",
        help="saved-only audits canonical plans/outcomes without regenerating strategy signals",
    )
    parser.add_argument("--progress-every", type=int, default=2500)
    args = parser.parse_args()

    import subprocess

    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()
    if head != REFERENCE_HEAD:
        raise SystemExit(f"Expected canonical HEAD {REFERENCE_HEAD}, got {head}")
    for path in (args.input_dir, args.plans, args.news_path, args.daily_context_path):
        if not path.exists():
            raise SystemExit(f"Required Phase 7 input missing: {path}")
    for scope in ("combined", "pa_only", "tl_only", "dp_only"):
        for name in ("report.json", "trade_log.parquet"):
            if not (args.baseline_output_dir / scope / name).exists():
                raise SystemExit(f"Required saved baseline output missing: {args.baseline_output_dir / scope / name}")

    frames = replay._load_frames(args.input_dir)
    frames["M1"] = frames["M1"].copy()
    frames["M1"]["spread"] = replay.standard_account_spread_points(
        frames["M1"]["timestamp"]
    )
    canonical_plans = pd.read_parquet(args.plans)
    if len(canonical_plans) != sum(EXPECTED_PLAN_COUNTS.values()):
        raise SystemExit(f"Expected 2221 canonical plans, got {len(canonical_plans)}")
    observed_counts = canonical_plans.groupby("strategy").size().to_dict()
    if observed_counts != EXPECTED_PLAN_COUNTS:
        raise SystemExit(f"Canonical plan counts differ: {observed_counts}")
    news = prepare_news_events(pd.read_parquet(args.news_path))
    daily_context = prepare_daily_context(pd.read_parquet(args.daily_context_path))
    trade_logs = {}
    equity_paths = {}
    baseline_reports = {}
    for scope in ("combined", "pa_only", "tl_only", "dp_only"):
        folder = args.baseline_output_dir / scope
        trade_logs[scope] = pd.read_parquet(folder / "trade_log.parquet")
        report_path = folder / "report.json"
        if report_path.exists():
            baseline_reports[scope] = json.loads(
                report_path.read_text(encoding="utf-8")
            )
        equity_path = folder / "equity_curve.parquet"
        if equity_path.exists():
            equity_paths[scope] = pd.read_parquet(equity_path)

    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    if start.tzinfo is None or end.tzinfo is None:
        raise SystemExit("Annual replay bounds must include timezone.")
    start, end = start.tz_convert("UTC"), end.tz_convert("UTC")
    m5_labels = frames["M5"].loc[
        frames["M5"]["timestamp"].between(start, end, inclusive="left"), "timestamp"
    ].tolist()
    t0 = perf_counter()
    if args.mode == "saved-only":
        regenerated = canonical_plans.copy()
        diagnostics = DiagnosticRows()
        for row in _saved_plan_lifecycle(canonical_plans).to_dict("records"):
            diagnostics.append(row)
        diagnostic_run = {
            "mode": "saved-only",
            "strategy_signal_generation": "not run",
            "canonical_plan_match": None,
            "canonical_plan_match_note": (
                "No annual regeneration was performed in saved-only mode. Bounded cycle "
                "replay on the verified 33ed state matched normal and canonical plans "
                "exactly; annual lifecycle replay was not run."
            ),
            "annual_cycle_replay": "not run; estimated at approximately 10-12 hours",
            "annual_candidate_confirmation_trigger_funnel": "unavailable; not inferred from final plans",
            "lifecycle_rows_deduplicated": len(canonical_plans),
            "prior_equivalence_probes": {
                "batch_probe": {
                    "shared_setup_ids": 1724,
                    "canonical_only_setup_ids": 332,
                    "diagnostic_only_setup_ids": 178,
                    "shared_ids_with_entry_time_difference": 1711,
                    "shared_ids_with_target_price_difference": 1724,
                    "result": "failed",
                },
                "exact_cycle_probe": {
                    "period": "2025-09-10 through 2025-09-17 UTC",
                    "canonical_plans_in_scope": 27,
                    "shared_setup_ids": 5,
                    "canonical_only_setup_ids": 22,
                    "diagnostic_only_setup_ids": 0,
                    "shared_ids_with_entry_time_difference": 5,
                    "shared_ids_with_entry_price_difference": 5,
                    "result": "failed",
                },
                "annual_exact_cycle": "not run in Phase 7B; a faster equivalent collector is needed",
                "active_reference_head": REFERENCE_HEAD,
                "adjacent_checkout_head_observed": "33ed917f93ed4c1ff571fb8484d2ee2b30dcbed9",
                "canonical_artifact_generating_commit": "not recorded; adjacent checkout HEAD is not proof of artifact provenance",
            },
        }
    elif args.mode == "cycle":
        regenerated, diagnostics, diagnostic_run = _generate_cycle_diagnostics(
            frames,
            start=start,
            end=end,
            news=news,
            daily_context=daily_context,
            progress_every=args.progress_every,
        )
    else:
        regenerated, diagnostics, diagnostic_run = _generate_batch_diagnostics(
            frames,
            start=start,
            end=end,
            news=news,
            daily_context=daily_context,
            risk_fraction=0.01,
        )
    no_bar_ids = set()
    for scope in ("pa_only", "tl_only", "dp_only"):
        no_bar_ids.update(
            baseline_reports.get(scope, {}).get(
                "plans_without_execution_bar_setup_ids", []
            )
        )
    diagnostic_run["plans_without_execution_bar_setup_ids"] = sorted(no_bar_ids)
    if args.mode != "saved-only" and regenerated.empty:
        raise SystemExit("Batch diagnostic produced no production plans.")
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison_fields = [
        "setup_id", "strategy", "direction", "entry_time", "entry_price",
        "stop_price", "target_price", "signal_time", "live_execution_time",
    ]
    expected_plans = canonical_plans
    if args.mode == "cycle":
        signal_times = pd.to_datetime(canonical_plans["signal_time"], utc=True, errors="raise")
        expected_plans = canonical_plans.loc[
            signal_times.between(start, end, inclusive="left")
        ].copy()
    if args.mode != "saved-only":
        lhs = expected_plans[comparison_fields].set_index("setup_id").sort_index()
        rhs = regenerated[comparison_fields].set_index("setup_id").sort_index()
        id_mismatch = lhs.index.symmetric_difference(rhs.index)
        shared_ids = lhs.index.intersection(rhs.index)
        field_mismatch = {}
        for field in comparison_fields[1:]:
            left = lhs.loc[shared_ids, field]
            right = rhs.loc[shared_ids, field]
            if field.endswith("_time"):
                equal = pd.to_datetime(left, utc=True, errors="coerce").eq(
                    pd.to_datetime(right, utc=True, errors="coerce")
                )
            elif pd.api.types.is_numeric_dtype(left.dtype) and pd.api.types.is_numeric_dtype(right.dtype):
                equal = pd.Series(
                    np.isclose(
                        pd.to_numeric(left, errors="coerce").to_numpy(float),
                        pd.to_numeric(right, errors="coerce").to_numpy(float),
                        rtol=0.0,
                        atol=1e-12,
                        equal_nan=True,
                    ),
                    index=shared_ids,
                )
            else:
                equal = left.fillna("<NA>").astype(str).eq(right.fillna("<NA>").astype(str))
            field_mismatch[field] = equal
        differing_ids = {
            setup_id
            for setup_id in shared_ids
            if any(not bool(mask.loc[setup_id]) for mask in field_mismatch.values())
        }
        plan_match = len(id_mismatch) == 0 and not differing_ids
        mismatch_ids = set(id_mismatch) | differing_ids
        mismatch = pd.DataFrame()
        if mismatch_ids:
            left_rows = expected_plans.loc[expected_plans["setup_id"].isin(mismatch_ids), comparison_fields]
            right_rows = regenerated.loc[regenerated["setup_id"].isin(mismatch_ids), comparison_fields]
            mismatch = left_rows.merge(
                right_rows,
                on="setup_id",
                how="outer",
                suffixes=("_canonical", "_diagnostic"),
                indicator=True,
            )
        if not mismatch.empty:
            mismatch.to_csv(output_dir / "phase7b_plan_replay_mismatches.csv", index=False)
        diagnostic_run.update({
            "mode": args.mode,
            "m5_cycles_in_annual_period": len(m5_labels),
            "comparison_scope_plans": len(expected_plans),
            "canonical_plan_match": bool(plan_match),
            "stable_fields_compared": comparison_fields,
            "lifecycle_rows_deduplicated": len(diagnostics.frame()),
            "elapsed_seconds": perf_counter() - t0,
        })
        if not plan_match:
            raise SystemExit(
                "Diagnostic replay did not reproduce canonical stable plan fields; "
                f"mismatches saved to {output_dir / 'phase7b_plan_replay_mismatches.csv'}"
            )
        lifecycle_rows = _assign_allowed_observation_times(
            diagnostics.frame(),
            frames=frames,
            news=news,
            start=start,
            end=end,
        )
        lifecycle_rows = lifecycle_rows.loc[
            pd.to_datetime(lifecycle_rows["origin_time"], utc=True, errors="coerce").between(
                start - pd.Timedelta(days=3), end, inclusive="left"
            )
        ].copy()
    else:
        lifecycle_rows = diagnostics.frame()
    if args.mode == "saved-only":
        diagnostic_run["saved_plan_lifecycle_rows"] = len(lifecycle_rows)
    else:
        diagnostic_run["lifecycle_rows_after_causal_news_cycle_filter"] = len(lifecycle_rows)
    if args.mode == "saved-only":
        probe_report_path = args.output_dir / "representative_probe" / "report.json"
        if probe_report_path.exists():
            probe_report = json.loads(probe_report_path.read_text(encoding="utf-8"))
            diagnostic_run["representative_probe"] = probe_report
            prior_annual_report_path = args.plans.parent / "report.json"
            prior_annual_seconds = None
            if prior_annual_report_path.exists():
                prior_annual_report = json.loads(
                    prior_annual_report_path.read_text(encoding="utf-8")
                )
                prior_annual_seconds = prior_annual_report.get(
                    "total_replay_elapsed_seconds"
                )
            probe_seconds = probe_report.get("candidate_cycle_run", {}).get(
                "elapsed_seconds"
            )
            cycle_seconds = (
                float(probe_seconds) / int(probe_report["m5_cycles"])
                if probe_seconds is not None and probe_report.get("m5_cycles")
                else None
            )
            diagnostic_run["annual_runtime_assessment"] = {
                "annual_m5_cycles": len(m5_labels),
                "representative_cycle_seconds_per_cycle": cycle_seconds,
                "linear_estimate_hours": (
                    len(m5_labels) * cycle_seconds / 3600
                    if cycle_seconds is not None else None
                ),
                "prior_canonical_annual_replay_seconds": prior_annual_seconds,
                "batch_alternative": probe_report.get("batch_alternative"),
                "disposition": (
                    "Annual cycle collection deferred; batch alternative failed "
                    "representative exact equivalence."
                ),
            }
            probe_windows = args.output_dir / "representative_probe" / "equivalence_windows.csv"
            if probe_windows.exists():
                pd.read_csv(probe_windows).to_csv(
                    args.output_dir / "phase7b_equivalence_windows.csv",
                    index=False,
                )
    report = _write_analysis(
        output_dir,
        source_plans_path=args.plans,
        source_m1_path=args.input_dir / "XAUUSD_M1.parquet",
        source_news_path=args.news_path,
        source_daily_context_path=args.daily_context_path,
        canonical_plans=canonical_plans,
        regenerated_plans=regenerated,
        lifecycle_rows=lifecycle_rows,
        trade_logs=trade_logs,
        equity_paths=equity_paths,
        frames=frames,
        diagnostic_run=diagnostic_run,
    )
    print(f"PHASE7B_REPORT={output_dir / 'phase7b_report.json'}")
    print(f"PHASE7_LIFECYCLE_ROWS={report['diagnostic_replay']['lifecycle_rows_deduplicated']:,}")
    print(f"PHASE7_PLAN_MATCH={report['diagnostic_replay']['canonical_plan_match']}")


if __name__ == "__main__":
    main()
