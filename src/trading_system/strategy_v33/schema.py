from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

STRATEGIES = (
    "smc",
    "supply_demand",
    "trendline_break",
    "TrendFollowingBreakoutStrategy",
    "price_action",
    "regular_divergence_reversal",
    "david_paul_reverse_divergence",
)
STAGES = ("context", "setup", "confirmation", "execution", "completed", "invalidated")

@dataclass(frozen=True)
class SetupCandidate:
    setup_id: str
    strategy: str
    direction: str
    setup_tf: str
    setup_time: Any
    confirmation_tf: str = "M15"
    execution_tf: str = "M5"
    confirmation_time: Any | None = None
    execution_time: Any | None = None
    trigger_price: float | None = None
    location_type: str | None = None
    reference_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class SetupLifecycle:
    setup_id: str
    strategy: str
    direction: str
    setup_tf: str
    stage: str
    origin_time: Any
    confirmation_time: Any | None
    execution_time: Any | None
    status: str
    reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class TradePlanV33:
    setup_id: str
    strategy: str
    direction: str
    entry_time: Any
    entry_price: float
    stop_price: float
    target_price: float | None
    risk_r: float = 1.0
    reward_r: float = 2.0
    stop_basis: str = "strategy_specific"
    target_basis: str = "strategy_specific"
    metadata: dict[str, Any] = field(default_factory=dict)
    target1_price: float | None = None
    target2_price: float | None = None
    target1_r: float | None = None
    target2_r: float | None = None
    target1_fraction: float | None = None
    target3_price: float | None = None
    target3_r: float | None = None
    target2_fraction: float | None = None
    target3_fraction: float | None = None
    move_stop_to_break_even_at_target1: bool = False
