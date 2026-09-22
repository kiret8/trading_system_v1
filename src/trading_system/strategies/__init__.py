"""Independent strategy candidate detectors.

Each strategy is evaluated independently.  Context, confluence and risk are
applied later and are not prerequisites for strategy discovery.
"""

STRATEGY_IDS = (
    "trendline_break",
    "smc_continuation",
    "supply_demand_retest",
    "price_action",
    "david_paul_reverse_divergence",
    "regular_divergence_reversal",
)
