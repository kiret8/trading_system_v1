from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import pandas as pd

from trading_system.backtesting.portfolio import (
    PortfolioBacktestConfig,
    simulate_portfolio_backtest,
    standard_account_spread_points,
)
from trading_system.fundamental.replay import (
    daily_context_missing_days,
    prepare_daily_context,
    prepare_news_events,
    setup_reading_allowed,
    snapshot_at,
)
from trading_system.live_mt5.features import build_live_feature_layers
from trading_system.live_mt5.market_data import MarketDataConfig
from trading_system.strategy_v33.orchestrator import StrategyOrchestratorV33


PRODUCTION = (
    "price_action",
    "trendline_break",
    "david_paul_reverse_divergence",
)

LIVE_COUNTS = MarketDataConfig().resolved_counts()

TF_MINUTES = {
    "M5": 5,
    "M15": 15,
    "H1": 60,
    "H4": 240,
    "D1": 1440,
}

TRENDLINE_MAX_M5_AGE = 64
PRICE_ACTION_MAX_M5_AGE = 112


def _trendline_feature_cutoff(
    m5_frame: pd.DataFrame,
    timeframe: str,
    *,
    max_m5_age: int = TRENDLINE_MAX_M5_AGE,
) -> pd.Timestamp:
    """Earliest event-bar label whose close can remain inside the lifecycle."""
    close_lag = TF_MINUTES[timeframe] // TF_MINUTES["M5"]
    history = int(max_m5_age) + close_lag
    position = max(0, len(m5_frame) - 1 - history)
    return pd.Timestamp(m5_frame["timestamp"].iloc[position])


def _trendline_feature_start(
    m5_frame: pd.DataFrame,
    timeframe: str,
    source_frame: pd.DataFrame,
    *,
    max_m5_age: int,
) -> pd.Timestamp:
    """Include one source bar before the oldest eligible event for crossings."""
    event_cutoff = _trendline_feature_cutoff(
        m5_frame,
        timeframe,
        max_m5_age=max_m5_age,
    )
    source_ts = pd.to_datetime(
        source_frame["timestamp"], utc=True, errors="raise"
    ).astype("datetime64[ns, UTC]")
    position = int(source_ts.searchsorted(event_cutoff, side="left"))
    return pd.Timestamp(source_ts.iloc[max(0, position - 1)])


class CausalCycleCache:
    """Reuse unchanged causal windows/features/origin sets across adjacent M5 cycles."""

    def __init__(self):
        self._window_cache: dict[str, tuple[tuple, pd.DataFrame]] = {}
        # Keep only the latest value per feature/origin stream. Older signatures
        # are never revisited during chronological replay; retaining them would
        # grow memory linearly with the number of M5 cycles.
        self._feature_cache: dict[str, tuple[tuple, pd.DataFrame]] = {}
        self._origin_cache: dict[str, tuple[tuple, pd.DataFrame]] = {}

    @staticmethod
    def _signature(frame: pd.DataFrame) -> tuple:
        if frame is None or frame.empty:
            return (0, None, None)
        time_column = next(
            (
                column
                for column in (
                    "timestamp",
                    "created_at",
                    "event_at",
                    "origin_timestamp",
                )
                if column in frame.columns
            ),
            None,
        )
        if time_column is None:
            return (
                len(frame),
                tuple(frame.columns),
                frame.index[0],
                frame.index[-1],
            )
        return (
            len(frame),
            frame[time_column].iloc[0],
            frame[time_column].iloc[-1],
        )

    def windows(self, frames: dict[str, pd.DataFrame], observation_time: pd.Timestamp) -> dict[str, pd.DataFrame]:
        out: dict[str, pd.DataFrame] = {}
        for tf in ("D1", "H4", "H1", "M15", "M5"):
            candidate = _causal_closed_window(
                frames[tf],
                observation_time=observation_time,
                timeframe=tf,
                max_bars=LIVE_COUNTS[tf],
            )
            sig = self._signature(candidate)
            cached = self._window_cache.get(tf)
            if cached is not None and cached[0] == sig:
                out[tf] = cached[1]
            else:
                self._window_cache[tf] = (sig, candidate)
                out[tf] = candidate
        return out

    def _feature(
        self,
        name: str,
        frame: pd.DataFrame,
        builder,
        *,
        cache_context: tuple = (),
    ) -> pd.DataFrame:
        key = (self._signature(frame), cache_context)
        cached = self._feature_cache.get(name)
        if cached is not None and cached[0] == key:
            return cached[1]
        value = builder(frame)
        self._feature_cache[name] = (key, value)
        return value

    def features(self, windows: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        from trading_system.analysis.market_structure import (
            detect_structure_events,
            detect_swings,
            events_to_frame,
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

        out: dict[str, pd.DataFrame] = {}

        for tf in ("H1", "M15", "M5"):
            out[f"price_action_{tf}"] = self._feature(
                f"price_action_{tf}",
                windows[tf],
                prepare_price_action,
            )

        for tf in ("M15", "M5"):
            def structure_builder(frame, _detect_swings=detect_swings, _detect_events=detect_structure_events, _to_frame=events_to_frame):
                swings = _detect_swings(frame)
                return _to_frame(_detect_events(frame, swings), swings)

            out[f"structure_{tf}"] = self._feature(
                f"structure_{tf}",
                windows[tf],
                structure_builder,
            )

            def smc_builder(frame, _detect_swings=detect_swings, _fvg=detect_fair_value_gaps,
                            _disp=detect_displacement, _ob=detect_order_block_candidates,
                            _sweeps=detect_liquidity_sweeps, _swings_to_frame=swings_to_frame,
                            _to_frame=smc_events_to_frame):
                swings = _detect_swings(frame)
                fvg = _fvg(frame)
                displacement = _disp(frame)
                order_blocks = _ob(frame, displacement)
                sweeps = _sweeps(frame, _swings_to_frame(swings))
                events = sorted(
                    fvg + displacement + order_blocks + sweeps,
                    key=lambda e: (e.timestamp, e.event),
                )
                return _to_frame(events)

            out[f"smc_{tf}"] = self._feature(
                f"smc_{tf}",
                windows[tf],
                smc_builder,
            )

        # Trendline outputs are only consumed for origins that can still
        # reach the current M5 cycle. The detector retains exactly the historical
        # pivots needed to reconstruct the same active lines at that cutoff.
        h1_trend_cutoff = _trendline_feature_start(
            windows["M5"],
            "H1",
            windows["H1"],
            max_m5_age=PRICE_ACTION_MAX_M5_AGE,
        )
        m15_trend_cutoff = _trendline_feature_start(
            windows["M5"],
            "M15",
            windows["M15"],
            max_m5_age=TRENDLINE_MAX_M5_AGE,
        )
        trend_cutoffs = {"H1": h1_trend_cutoff, "M15": m15_trend_cutoff}
        for tf in ("H1", "M15"):
            cutoff = trend_cutoffs[tf]
            out[f"trendlines_{tf}"] = self._feature(
                f"trendlines_{tf}",
                windows[tf],
                lambda frame, cutoff=cutoff: detect_trendlines(
                    frame,
                    min_touches=3,
                    min_timestamp=cutoff,
                ),
                cache_context=(cutoff,),
            )

        out["supply_demand_H1"] = self._feature(
            "supply_demand_H1",
            windows["H1"],
            lambda frame: annotate_zones(frame, detect_zones(frame)),
        )
        return out

    def production_origins(
        self,
        windows: dict[str, pd.DataFrame],
        features: dict[str, pd.DataFrame],
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        from trading_system.strategy_v33.price_action_strategy import build_pa_origins
        from trading_system.strategy_v33.trendline_strategy import build_trendline_origins
        from trading_system.strategy_v33.david_paul_reverse import build_reverse_divergence_setups

        pa_key = ("pa_origins",) + tuple(
            self._signature(windows[tf]) for tf in ("D1", "H4", "H1")
        ) + tuple(
            self._signature(features.get(name))
            for name in (
                "price_action_H1",
                "trendlines_H1",
                "supply_demand_H1",
            )
        )
        pa_cached = self._origin_cache.get("pa_origins")
        pa = pa_cached[1] if pa_cached is not None and pa_cached[0] == pa_key else None
        if pa is None:
            pa = build_pa_origins(
                features.get("price_action_H1"),
                features.get("price_action_M15"),
                d1=windows["D1"],
                h4=windows["H4"],
                h1=windows["H1"],
                trend_h1=features.get("trendlines_H1"),
                zones_h1=features.get("supply_demand_H1"),
            )
            self._origin_cache["pa_origins"] = (pa_key, pa)

        tl_key = ("tl_origins",) + tuple(
            self._signature(windows[tf]) for tf in ("H1", "M15")
        ) + tuple(
            self._signature(features.get(name))
            for name in ("trendlines_H1", "trendlines_M15")
        )
        tl_cached = self._origin_cache.get("tl_origins")
        tl = tl_cached[1] if tl_cached is not None and tl_cached[0] == tl_key else None
        if tl is None:
            # One shared cutoff must preserve the longer H1 bar-close offset.
            tl_cutoff = _trendline_feature_cutoff(
                windows["M5"],
                "H1",
                max_m5_age=TRENDLINE_MAX_M5_AGE,
            )
            tl = build_trendline_origins(
                features.get("trendlines_H1"),
                features.get("trendlines_M15"),
                base_h1=windows["H1"],
                base_m15=windows["M15"],
                min_timestamp=tl_cutoff,
            )
            self._origin_cache["tl_origins"] = (tl_key, tl)

        dp_key = ("dp_origins",) + tuple(
            self._signature(windows[tf]) for tf in ("H4", "H1")
        )
        dp_cached = self._origin_cache.get("dp_origins")
        dp = dp_cached[1] if dp_cached is not None and dp_cached[0] == dp_key else None
        if dp is None:
            origins = []
            for tf in ("H4", "H1"):
                s = build_reverse_divergence_setups(
                    windows[tf],
                    timeframe=tf,
                    max_gap=24,
                )
                if not s.empty:
                    origins.append(s)
            if not origins:
                dp = pd.DataFrame()
            else:
                dp = (
                    pd.concat(origins, ignore_index=True)
                    .sort_values(["timestamp", "setup_tf"])
                    .drop_duplicates(["timestamp", "direction", "setup_tf"])
                    .reset_index(drop=True)
                )
            self._origin_cache["dp_origins"] = (dp_key, dp)

        return pa, tl, dp


def _load_frames(input_dir: Path) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for tf in ("M1", "M5", "M15", "H1", "H4", "D1"):
        path = input_dir / f"XAUUSD_{tf}.parquet"
        if not path.exists():
            raise SystemExit(f"Missing required historical MT5 frame: {path}")
        frame = pd.read_parquet(path).copy()
        if "timestamp" not in frame.columns:
            raise SystemExit(f"Missing timestamp column in {path}")
        frame["timestamp"] = pd.to_datetime(
            frame["timestamp"], utc=True, errors="raise"
        )
        frame = (
            frame.sort_values("timestamp")
            .drop_duplicates("timestamp", keep="last")
            .reset_index(drop=True)
        )
        frames[tf] = frame
        print(
            f"LOAD_{tf}: rows={len(frame):,} "
            f"range={frame['timestamp'].min()}->{frame['timestamp'].max()}"
        )
    return frames


def _causal_closed_window(
    frame: pd.DataFrame,
    *,
    observation_time: pd.Timestamp,
    timeframe: str,
    max_bars: int,
) -> pd.DataFrame:
    if frame.empty:
        return frame.iloc[0:0].copy()
    duration = pd.Timedelta(minutes=TF_MINUTES[timeframe])
    cutoff = pd.Timestamp(observation_time) - duration
    timestamps = pd.to_datetime(
        frame["timestamp"], utc=True, errors="raise"
    ).astype("datetime64[ns, UTC]")
    idx = timestamps.searchsorted(cutoff, side="right")
    start = max(0, int(idx) - int(max_bars))
    # Feature/strategy helpers use positional .iloc access. Reset the sliced
    # window index so reusing already-normalized frames is safe.
    return frame.iloc[start:int(idx)].reset_index(drop=True)


def _recent_production_origins(
    origins: pd.DataFrame,
    *,
    m5_frame: pd.DataFrame,
    latest_m5: pd.Timestamp,
    max_m5_age: int,
) -> pd.DataFrame:
    """Keep only origins that can still reach the current M5 cycle.

    The production cycle ultimately keeps only plans whose entry_time equals
    latest_m5. Each strategy has bounded MTF confirmation/trigger windows:
      price_action: 32 M15 bars + 16 M5 bars
      trendline_break: 16 M15 bars + 16 M5 bars
      david_paul: 16 M15 bars + 24 M5 bars
    Converting the M15 portion to M5 bars gives a conservative positional
    horizon that remains causal even across weekend/session gaps. Positional
    distance is used instead of wall-clock time because max_bars is defined
    in observed bars, not elapsed hours.
    """
    if origins is None or origins.empty or "timestamp" not in origins.columns:
        return origins
    if m5_frame is None or m5_frame.empty or "timestamp" not in m5_frame.columns:
        return origins

    target = pd.Timestamp(latest_m5).value
    # Timestamp.value is always nanoseconds, while parquet/pandas 3 frames may
    # carry ms/us resolution. Normalize before comparing raw integers.
    m5_ts = m5_frame["timestamp"].astype("datetime64[ns, UTC]").array.asi8
    latest_pos = int(pd.Series(m5_ts).searchsorted(target, side="right") - 1)
    if latest_pos < 0:
        return origins.iloc[0:0].copy()

    age_timestamp = (
        "availability_time"
        if "availability_time" in origins.columns
        else "timestamp"
    )
    origin_ts = (
        pd.to_datetime(origins[age_timestamp], utc=True, errors="raise")
        .astype("datetime64[ns, UTC]")
        .array.asi8
    )
    origin_pos = pd.Series(m5_ts).searchsorted(origin_ts, side="right") - 1
    keep = (origin_pos >= 0) & ((latest_pos - origin_pos) <= int(max_m5_age))
    return origins.loc[keep].reset_index(drop=True)


def _production_plans_at_cycle(
    frames: dict[str, pd.DataFrame],
    observation_time: pd.Timestamp,
    *,
    risk_fraction: float,
    cache: CausalCycleCache | None = None,
    orchestrator: StrategyOrchestratorV33 | None = None,
) -> list:
    cache = cache or CausalCycleCache()
    orchestrator = orchestrator or StrategyOrchestratorV33(
        risk_fraction=risk_fraction,
        default_reward_r=2.0,
    )
    windows = cache.windows(frames, observation_time)
    if any(windows[tf].empty for tf in windows):
        return []

    features = cache.features(windows)
    pa_origins, tl_origins, dp_origins = cache.production_origins(
        windows, features
    )

    latest_m5 = windows["M5"]["timestamp"].max()
    # Only origins that are still within the strategy's finite confirmation +
    # trigger horizon can possibly produce a plan at latest_m5. Filtering here
    # preserves the exact strategy logic while avoiding repeated scans of stale
    # historical origins on every M5 cycle.
    pa_origins = _recent_production_origins(
        pa_origins,
        m5_frame=frames["M5"],
        latest_m5=latest_m5,
        max_m5_age=112,
    )
    tl_origins = _recent_production_origins(
        tl_origins,
        m5_frame=frames["M5"],
        latest_m5=latest_m5,
        max_m5_age=TRENDLINE_MAX_M5_AGE,
    )
    dp_origins = _recent_production_origins(
        dp_origins,
        m5_frame=frames["M5"],
        latest_m5=latest_m5,
        max_m5_age=72,
    )

    plans = []
    _, pa = orchestrator.price_action(
        windows["H1"], windows["M15"], windows["M5"],
        d1=windows["D1"], h4=windows["H4"],
        pa_h1=features.get("price_action_H1"),
        pa_m15=features.get("price_action_M15"),
        pa_m5=features.get("price_action_M5"),
        trend_h1=features.get("trendlines_H1"),
        zones_h1=features.get("supply_demand_H1"),
        precomputed_origins=pa_origins,
    )
    plans.extend(pa)

    _, tl = orchestrator.trendline_break(
        windows["H1"], windows["M15"], windows["M5"],
        d1=windows["D1"], h4=windows["H4"],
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
    plans.extend(tl)

    _, dp = orchestrator.david_paul(
        windows["M15"], windows["M5"],
        d1=windows["D1"], h4=windows["H4"], h1=windows["H1"],
        precomputed_origins=dp_origins,
    )
    plans.extend(dp)

    return [
        plan
        for plan in plans
        if plan.strategy in PRODUCTION
        and pd.Timestamp(plan.entry_time) == latest_m5
    ]


def _attach_execution_and_fundamental_context(
    plans: list,
    *,
    signal_time: pd.Timestamp,
    execution_time: pd.Timestamp,
    news: pd.DataFrame,
    daily_context: pd.DataFrame,
    execution_mark_price: float | None,
) -> list[dict]:
    rows: list[dict] = []
    for plan in plans:
        signal_available_time = pd.Timestamp(execution_time)
        signal_allowed, signal_reason = setup_reading_allowed(
            signal_available_time, news
        )
        execution_allowed, execution_reason = setup_reading_allowed(
            execution_time, news
        )
        if not signal_allowed or not execution_allowed:
            continue

        snap = snapshot_at(
            news,
            execution_time,
            daily_context=daily_context,
        )
        row = dict(plan.__dict__)
        row["signal_time"] = pd.Timestamp(signal_time)
        row["signal_available_time"] = signal_available_time
        row["live_execution_time"] = pd.Timestamp(execution_time)

        # Preserve the production strategy entry model exactly. The M1 open
        # is retained only as an execution-time observation/audit field; it is
        # NOT used to replace plan.entry_price or to re-size the trade.
        row["execution_mark_price_m1_open"] = (
            float(execution_mark_price)
            if execution_mark_price is not None
            else None
        )

        # The portfolio replay uses the execution timestamp for chronological
        # processing, while the strategy-produced entry_price remains unchanged.
        row["entry_time"] = pd.Timestamp(execution_time)
        row["signal_gate_reason"] = signal_reason
        row["execution_gate_reason"] = execution_reason
        row.update(
            {
                "fundamental_available": bool(snap.available),
                "gold_bias": snap.gold_bias,
                "usd_bias": snap.usd_bias,
                "geopolitical_risk": snap.geopolitical_risk,
                "inflation_pressure": snap.inflation_pressure,
                "monetary_policy_bias": snap.monetary_policy_bias,
                "energy_pressure": snap.energy_pressure,
                "macro_confidence": float(snap.macro_confidence),
                "macro_conflict": bool(snap.macro_conflict),
                "active_high_impact_events": int(snap.active_high_impact_events),
                "news_lock_active": bool(snap.news_lock_active),
                "news_lock_reason": snap.news_lock_reason,
            }
        )
        rows.append(row)
    return rows


def _m1_open_at(frames: dict[str, pd.DataFrame], ts: pd.Timestamp) -> float | None:
    m1 = frames["M1"]
    row = m1.loc[m1["timestamp"] == ts, "open"]
    return float(row.iloc[0]) if not row.empty else None


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Final causal historical replay of the production Python V33 "
            "execution path: M5-cycle technical reconstruction, causal "
            "scheduled + breaking fundamentals, daily macro context, "
            "live execution-time alignment, and chronological M1 portfolio execution."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/processed/live_mt5_reference_period"),
    )
    parser.add_argument("--start", default="2025-09-10T00:00:00Z")
    parser.add_argument("--end", default="2026-09-10T00:00:00Z")
    parser.add_argument(
        "--news-path",
        type=Path,
        default=Path("data/processed/fundamental/news_events_true_replay.parquet"),
    )
    parser.add_argument(
        "--daily-context-path",
        type=Path,
        default=Path("data/processed/fundamental/gdelt_daily_context.parquet"),
    )
    parser.add_argument("--initial-capital", type=float, default=100_000.0)
    parser.add_argument("--risk-fraction", type=float, default=0.005)
    parser.add_argument("--max-total-open-risk", type=float, default=0.04)
    parser.add_argument(
        "--commission-rate",
        type=float,
        default=None,
        help="Override the historical commission schedule; use 0 for no commission.",
    )
    parser.add_argument(
        "--spread-model",
        choices=("historical", "standard-12-14"),
        default="historical",
        help=(
            "M1 spread model: preserve recorded MT5 points, or deterministically "
            "map UTC minute timestamps to 12, 13, or 14 points."
        ),
    )
    parser.add_argument(
        "--entry-slippage",
        type=float,
        default=0.02,
        help="Adverse entry slippage in XAUUSD price units; does not delay entry.",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--progress-every", type=int, default=500)
    args = parser.parse_args()

    start = pd.Timestamp(args.start)
    end = pd.Timestamp(args.end)
    if start.tzinfo is None or end.tzinfo is None:
        raise SystemExit("--start and --end must be timezone-aware.")
    start = start.tz_convert("UTC")
    end = end.tz_convert("UTC")
    if start >= end:
        raise SystemExit("--start must be before --end.")

    output_dir = args.output_dir or (
        args.input_dir
        / f"final_causal_replay_{start.strftime('%Y%m%d')}_{end.strftime('%Y%m%d')}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = _load_frames(args.input_dir)

    if not args.news_path.exists():
        raise SystemExit(
            f"Final causal news dataset missing: {args.news_path}. "
            "Run scripts/build_true_replay_fundamentals.py first."
        )
    news = prepare_news_events(pd.read_parquet(args.news_path))
    if news.empty:
        raise SystemExit(f"Final causal news dataset is empty: {args.news_path}")

    if not args.daily_context_path.exists():
        raise SystemExit(
            f"Daily context missing: {args.daily_context_path}"
        )
    daily_context = prepare_daily_context(
        pd.read_parquet(args.daily_context_path)
    )
    if daily_context.empty:
        raise SystemExit(f"Daily context is empty: {args.daily_context_path}")
    missing_daily = daily_context_missing_days(daily_context, start, end)
    if missing_daily:
        raise SystemExit(
            f"Daily context {args.daily_context_path} has {len(missing_daily):,} "
            f"missing days for the replay window (first: {missing_daily[0]}). "
            "Rebuild it with scripts/build_historical_fundamental.py."
        )

    m5_labels = frames["M5"].loc[
        (frames["M5"]["timestamp"] >= start)
        & (frames["M5"]["timestamp"] < end),
        "timestamp",
    ].tolist()
    if not m5_labels:
        raise SystemExit("No M5 cycles exist in the requested period.")

    scheduled_count = int(
        news["scheduled"].fillna(False).astype(bool).sum()
    )
    breaking_count = int(
        (~news["scheduled"].fillna(False).astype(bool)).sum()
    )

    print(f"FINAL_CAUSAL_REPLAY_WINDOW={start.isoformat()}->{end.isoformat()}")
    print(
        "LIVE_WINDOW_COUNTS="
        + ";".join(f"{k}={v}" for k, v in LIVE_COUNTS.items())
    )
    print(
        f"FUNDAMENTAL_DATASET={args.news_path.resolve()} "
        f"scheduled={scheduled_count:,} breaking={breaking_count:,}"
    )
    print(f"DAILY_CONTEXT_ROWS={len(daily_context):,}")
    print(f"M5_CYCLES_TO_PROCESS={len(m5_labels):,}")

    generated_rows: list[dict] = []
    blocked_cycles = 0
    cycle_count = 0
    cycle_cache = CausalCycleCache()
    cycle_orchestrator = StrategyOrchestratorV33(
        risk_fraction=float(args.risk_fraction),
        default_reward_r=2.0,
    )
    t_signal_start = perf_counter()

    for i, label in enumerate(m5_labels, start=1):
        signal_time = pd.Timestamp(label)
        execution_time = signal_time + pd.Timedelta(minutes=5)

        allowed, _ = setup_reading_allowed(execution_time, news)
        if not allowed:
            blocked_cycles += 1
            cycle_count += 1
            continue

        plans = _production_plans_at_cycle(
            frames,
            execution_time,
            risk_fraction=float(args.risk_fraction),
            cache=cycle_cache,
            orchestrator=cycle_orchestrator,
        )
        mark_price = _m1_open_at(frames, execution_time)
        generated_rows.extend(
            _attach_execution_and_fundamental_context(
                plans,
                signal_time=signal_time,
                execution_time=execution_time,
                news=news,
                daily_context=daily_context,
                execution_mark_price=mark_price,
            )
        )
        cycle_count += 1

        if i % max(1, int(args.progress_every)) == 0:
            elapsed = perf_counter() - t_signal_start
            rate = i / elapsed if elapsed > 0 else 0.0
            print(
                f"PROGRESS cycles={i:,}/{len(m5_labels):,} "
                f"plans={len(generated_rows):,} "
                f"blocked={blocked_cycles:,} "
                f"elapsed_s={elapsed:.1f} "
                f"rate_cycles_s={rate:.2f}"
            )

    signal_elapsed = perf_counter() - t_signal_start
    plans = pd.DataFrame(generated_rows)
    if plans.empty:
        raise SystemExit(
            "Final causal replay produced no production plans."
        )

    plans = (
        plans.sort_values(["entry_time", "strategy", "setup_id"])
        .drop_duplicates("setup_id", keep="last")
        .reset_index(drop=True)
    )

    # Causal invariants: plans cannot execute before the candle closes, and
    # the fundamental snapshot is taken at the same logical moment as live
    # execution. The raw signal candle timestamp remains preserved separately.
    execution_ok = (
        plans["signal_available_time"] > plans["signal_time"]
    ) & (
        plans["live_execution_time"] >= plans["signal_available_time"]
    )
    if not bool(execution_ok.all()):
        raise SystemExit("Causal execution invariant failed.")
    snapshot_times = pd.to_datetime(
        plans["live_execution_time"], utc=True
    )
    if snapshot_times.lt(
        pd.to_datetime(plans["signal_available_time"], utc=True)
    ).any():
        raise SystemExit("Fundamental snapshot timestamp is not causal.")

    plans_path = output_dir / "generated_production_trade_plans.parquet"
    fundamentals_path = output_dir / "fundamental_replay_audit.parquet"
    plans.to_parquet(plans_path, index=False)

    audit_cols = [
        "setup_id", "strategy", "direction", "signal_time",
        "signal_available_time", "live_execution_time",
        "execution_mark_price_m1_open",
        "fundamental_available", "gold_bias",
        "usd_bias", "geopolitical_risk", "inflation_pressure",
        "monetary_policy_bias", "energy_pressure", "macro_confidence",
        "macro_conflict", "active_high_impact_events",
        "news_lock_active", "news_lock_reason",
    ]
    plans.loc[:, [c for c in audit_cols if c in plans.columns]].to_parquet(
        fundamentals_path,
        index=False,
    )

    config = PortfolioBacktestConfig(
        initial_capital=float(args.initial_capital),
        risk_fraction=float(args.risk_fraction),
        max_total_open_risk=float(args.max_total_open_risk),
        commission_rate_override=args.commission_rate,
        entry_slippage_price=float(args.entry_slippage),
    )

    portfolio_m1 = frames["M1"]
    spread_summary = {
        "spread_model": args.spread_model,
    }
    if args.spread_model == "standard-12-14":
        portfolio_m1 = portfolio_m1.copy()
        portfolio_m1["spread"] = standard_account_spread_points(
            portfolio_m1["timestamp"]
        )
        spread_counts = portfolio_m1["spread"].value_counts().sort_index()
        spread_summary.update(
            {
                "applied_m1_spread_min_points": int(portfolio_m1["spread"].min()),
                "applied_m1_spread_max_points": int(portfolio_m1["spread"].max()),
                "applied_m1_spread_counts": {
                    str(int(points)): int(count)
                    for points, count in spread_counts.items()
                },
            }
        )

    t_portfolio = perf_counter()
    equity, trade_log, result = simulate_portfolio_backtest(
        plans,
        m1=portfolio_m1,
        news_events=news,
        config=config,
    )
    portfolio_elapsed = perf_counter() - t_portfolio
    total_elapsed = perf_counter() - t_signal_start

    result = {
        **result,
        "final_causal_replay": True,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "m5_cycles": int(cycle_count),
        "blocked_cycles": int(blocked_cycles),
        "fundamental_scheduled_events": scheduled_count,
        "fundamental_breaking_events": breaking_count,
        "daily_context_rows": int(len(daily_context)),
        "entry_slippage_price": float(args.entry_slippage),
        **spread_summary,
        "signal_generation_elapsed_seconds": float(signal_elapsed),
        "portfolio_execution_elapsed_seconds": float(portfolio_elapsed),
        "total_replay_elapsed_seconds": float(total_elapsed),
        "runtime_cycles_per_second": float(
            cycle_count / signal_elapsed if signal_elapsed > 0 else 0.0
        ),
    }

    equity_path = output_dir / "equity_curve.parquet"
    trade_log_path = output_dir / "trade_log.parquet"
    report_path = output_dir / "report.json"
    equity.to_parquet(equity_path, index=False)
    trade_log.to_parquet(trade_log_path, index=False)
    report_path.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print(f"STATUS={result['status']}")
    print(f"FINAL_CAUSAL_REPLAY={result['final_causal_replay']}")
    print(f"M5_CYCLES={result['m5_cycles']:,}")
    print(f"BLOCKED_CYCLES={result['blocked_cycles']:,}")
    print(f"FUNDAMENTAL_SCHEDULED={scheduled_count:,}")
    print(f"FUNDAMENTAL_BREAKING={breaking_count:,}")
    print(f"COMMISSION_RATE_OVERRIDE={args.commission_rate}")
    print(f"ENTRY_SLIPPAGE_PRICE={float(args.entry_slippage):.4f}")
    print(f"SPREAD_MODEL={args.spread_model}")
    if "applied_m1_spread_min_points" in spread_summary:
        print(
            "APPLIED_M1_SPREAD_POINTS="
            f"{spread_summary['applied_m1_spread_min_points']}-"
            f"{spread_summary['applied_m1_spread_max_points']}"
        )
    print(f"PRODUCTION_PLANS={result['plans_considered']:,}")
    print(f"TRADES_OPENED={result['trades_opened']:,}")
    print(f"TRADES_SKIPPED={result['trades_skipped']:,}")
    print(f"OPEN_POSITIONS_AT_END={result['open_positions_at_end']:,}")
    print(f"FINAL_BALANCE={result['final_balance']:.2f}")
    print(f"FINAL_EQUITY={result['final_equity']:.2f}")
    print(
        f"MAX_DRAWDOWN={result['max_drawdown_amount']:.2f} "
        f"({result['max_drawdown_fraction']:.4%})"
    )
    print(
        f"MAX_DAILY_DRAWDOWN={result['max_daily_drawdown_amount']:.2f} "
        f"({result['max_daily_drawdown_fraction_of_initial']:.4%})"
    )
    print(f"SIGNAL_REPLAY_TIME_S={signal_elapsed:.2f}")
    print(f"PORTFOLIO_EXECUTION_TIME_S={portfolio_elapsed:.2f}")
    print(f"TOTAL_REPLAY_TIME_S={total_elapsed:.2f}")
    print(f"SIGNAL_REPLAY_RATE_CYCLES_S={result['runtime_cycles_per_second']:.2f}")
    print(f"PLANS_FILE={plans_path.resolve()}")
    print(f"FUNDAMENTAL_AUDIT={fundamentals_path.resolve()}")
    print(f"EQUITY_CURVE={equity_path.resolve()}")
    print(f"TRADE_LOG={trade_log_path.resolve()}")
    print(f"REPORT={report_path.resolve()}")


if __name__ == "__main__":
    main()
