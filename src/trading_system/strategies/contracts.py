from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StrategyContract:
    strategy_id: str
    min_evidence_strength: float
    needs_location: bool
    needs_structure: bool
    needs_trigger: bool
    needs_zone_retest: bool
    allows_standalone: bool


CONTRACTS = {
    "trendline_break": StrategyContract("trendline_break", 60.0, False, False, True, False, True),
    "smc_continuation": StrategyContract("smc_continuation", 60.0, False, True, True, False, True),
    "supply_demand_retest": StrategyContract("supply_demand_retest", 60.0, True, False, True, True, True),
    "price_action": StrategyContract("price_action", 45.0, False, False, True, False, True),
    "regular_divergence_reversal": StrategyContract("regular_divergence_reversal", 60.0, True, True, True, False, False),
    "david_paul_reverse_divergence": StrategyContract("david_paul_reverse_divergence", 60.0, True, True, True, False, False),
}
