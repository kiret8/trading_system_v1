from __future__ import annotations

import pandas as pd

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


def _structure(frame: pd.DataFrame) -> pd.DataFrame:
    swings = detect_swings(frame)
    events = detect_structure_events(frame, swings)
    return events_to_frame(events, swings)


def _smc_events(frame: pd.DataFrame) -> pd.DataFrame:
    # SMC exists here only as an existing event layer consumed by the
    # Trendline Break confirmation path. No SMC setup generation occurs.
    swings = detect_swings(frame)
    fvg = detect_fair_value_gaps(frame)
    displacement = detect_displacement(frame)
    order_blocks = detect_order_block_candidates(frame, displacement)
    sweeps = detect_liquidity_sweeps(frame, swings_to_frame(swings))
    events = sorted(
        fvg + displacement + order_blocks + sweeps,
        key=lambda e: (e.timestamp, e.event),
    )
    return smc_events_to_frame(events)


def build_live_feature_layers(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Build the analysis layers consumed by the three live strategy flows."""
    required = {"D1", "H4", "H1", "M15", "M5"}
    if not required.issubset(frames):
        raise ValueError(f"Missing required frames: {sorted(required - set(frames))}")

    out: dict[str, pd.DataFrame] = {}

    for tf in ("H1", "M15", "M5"):
        out[f"price_action_{tf}"] = prepare_price_action(frames[tf])

    for tf in ("M15", "M5"):
        out[f"structure_{tf}"] = _structure(frames[tf])
        out[f"smc_{tf}"] = _smc_events(frames[tf])

    for tf in ("H1", "M15"):
        out[f"trendlines_{tf}"] = detect_trendlines(frames[tf], min_touches=3)

    h1_zones = detect_zones(frames["H1"])
    out["supply_demand_H1"] = annotate_zones(frames["H1"], h1_zones)

    return out
