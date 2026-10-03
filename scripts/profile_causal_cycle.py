from __future__ import annotations

import cProfile
import importlib.util
import io
import pstats
from pathlib import Path
from time import perf_counter

import pandas as pd

from trading_system.analysis.market_structure import detect_structure_events, detect_swings
from trading_system.analysis.price_action import prepare as prepare_price_action
from trading_system.analysis.smc import (
    detect_displacement,
    detect_fair_value_gaps,
    detect_liquidity_sweeps,
    detect_order_block_candidates,
)
from trading_system.analysis.supply_demand import annotate_zones, detect_zones
from trading_system.analysis.trendlines import detect_trendlines
from trading_system.analysis.market_structure import swings_to_frame
from trading_system.strategy_v33.orchestrator import StrategyOrchestratorV33


def _load_module():
    path = Path(__file__).resolve().with_name("simulate_final_causal_portfolio_backtest.py")
    spec = importlib.util.spec_from_file_location("final_causal_profile", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _timed(name, fn):
    t0 = perf_counter()
    value = fn()
    elapsed = perf_counter() - t0
    print(f"STAGE {name}: {elapsed:.4f}s")
    return value, elapsed


def _windows(module, frames, label):
    observation_time = pd.Timestamp(label) + pd.Timedelta(minutes=5)
    windows = {
        tf: module._causal_closed_window(
            frames[tf],
            observation_time=observation_time,
            timeframe=tf,
            max_bars=module.LIVE_COUNTS[tf],
        )
        for tf in ("D1", "H4", "H1", "M15", "M5")
    }
    return observation_time, windows


def main() -> None:
    module = _load_module()
    input_dir = Path("data/processed/live_mt5_reference_period")
    frames = module._load_frames(input_dir)

    start = pd.Timestamp("2025-09-10T00:00:00Z")
    end = pd.Timestamp("2026-09-10T00:00:00Z")
    labels = frames["M5"].loc[
        (frames["M5"]["timestamp"] >= start)
        & (frames["M5"]["timestamp"] < end),
        "timestamp",
    ].tolist()

    # Use a known unblocked interior sample from the existing benchmark spread.
    label = labels[len(labels) // 2]
    observation_time, w = _windows(module, frames, label)

    print(f"PROFILE_LABEL={label}")
    print(f"PROFILE_OBSERVATION_TIME={observation_time}")
    print(
        "WINDOW_SIZES="
        + ";".join(f"{tf}={len(w[tf])}" for tf in ("D1", "H4", "H1", "M15", "M5"))
    )

    total_stage = 0.0

    _, s = _timed("price_action_H1", lambda: prepare_price_action(w["H1"]))
    total_stage += s
    _, s = _timed("price_action_M15", lambda: prepare_price_action(w["M15"]))
    total_stage += s
    _, s = _timed("price_action_M5", lambda: prepare_price_action(w["M5"]))
    total_stage += s

    _, s = _timed(
        "structure_M15",
        lambda: detect_structure_events(w["M15"], detect_swings(w["M15"])),
    )
    total_stage += s
    _, s = _timed(
        "structure_M5",
        lambda: detect_structure_events(w["M5"], detect_swings(w["M5"])),
    )
    total_stage += s

    def smc_m15():
        swings = detect_swings(w["M15"])
        fvg = detect_fair_value_gaps(w["M15"])
        displacement = detect_displacement(w["M15"])
        ob = detect_order_block_candidates(w["M15"], displacement)
        sweeps = detect_liquidity_sweeps(w["M15"], swings_to_frame(swings))
        return fvg, displacement, ob, sweeps

    def smc_m5():
        swings = detect_swings(w["M5"])
        fvg = detect_fair_value_gaps(w["M5"])
        displacement = detect_displacement(w["M5"])
        ob = detect_order_block_candidates(w["M5"], displacement)
        sweeps = detect_liquidity_sweeps(w["M5"], swings_to_frame(swings))
        return fvg, displacement, ob, sweeps

    _, s = _timed("smc_M15", smc_m15)
    total_stage += s
    _, s = _timed("smc_M5", smc_m5)
    total_stage += s

    _, s = _timed("trendlines_H1", lambda: detect_trendlines(w["H1"], min_touches=3))
    total_stage += s
    _, s = _timed("trendlines_M15", lambda: detect_trendlines(w["M15"], min_touches=3))
    total_stage += s

    _, s = _timed(
        "supply_demand_H1",
        lambda: annotate_zones(w["H1"], detect_zones(w["H1"])),
    )
    total_stage += s

    features, full_feature_s = _timed(
        "build_live_feature_layers_total",
        lambda: __import__(
            "trading_system.live_mt5.features",
            fromlist=["build_live_feature_layers"],
        ).build_live_feature_layers(w),
    )

    orch = StrategyOrchestratorV33(risk_fraction=0.005, default_reward_r=2.0)
    _, s = _timed(
        "strategy_price_action",
        lambda: orch.price_action(
            w["H1"], w["M15"], w["M5"],
            d1=w["D1"], h4=w["H4"],
            pa_h1=features.get("price_action_H1"),
            pa_m15=features.get("price_action_M15"),
            pa_m5=features.get("price_action_M5"),
            trend_h1=features.get("trendlines_H1"),
            zones_h1=features.get("supply_demand_H1"),
        ),
    )
    total_stage += s

    _, s = _timed(
        "strategy_trendline_break",
        lambda: orch.trendline_break(
            w["H1"], w["M15"], w["M5"],
            d1=w["D1"], h4=w["H4"],
            trend_h1=features.get("trendlines_H1"),
            trend_m15=features.get("trendlines_M15"),
            pa_m15=features.get("price_action_M15"),
            pa_m5=features.get("price_action_M5"),
            smc_m15=features.get("smc_M15"),
            smc_m5=features.get("smc_M5"),
            structure_m15=features.get("structure_M15"),
            structure_m5=features.get("structure_M5"),
        ),
    )
    total_stage += s

    _, s = _timed(
        "strategy_david_paul",
        lambda: orch.david_paul(
            w["M15"], w["M5"],
            d1=w["D1"], h4=w["H4"], h1=w["H1"],
        ),
    )
    total_stage += s

    # Exact production call under cProfile, used only for hotspot attribution.
    profiler = cProfile.Profile()
    profiler.enable()
    plans = module._production_plans_at_cycle(
        frames,
        observation_time,
        risk_fraction=0.005,
    )
    profiler.disable()

    stream = io.StringIO()
    stats = pstats.Stats(profiler, stream=stream).sort_stats("cumulative")
    stats.print_stats(30)

    print("\n=== STAGE SUMMARY ===")
    print(f"EXPLICIT_STAGE_SUM_S={total_stage:.4f}")
    print(f"BUILD_FEATURES_TOTAL_S={full_feature_s:.4f}")
    print(f"PRODUCTION_PLANS={len(plans)}")
    print("\n=== cProfile TOP 30 BY CUMULATIVE TIME ===")
    print(stream.getvalue())


if __name__ == "__main__":
    main()
