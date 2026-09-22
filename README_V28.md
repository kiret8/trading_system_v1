# V28 — Independent Strategy Evaluation

V28 adds a strategy-specific evaluation layer on top of the independent strategy candidate framework.

The goal is to keep each entry strategy independent while sharing common context inputs later.

Strategy contracts:
- trendline_break: standalone break candidate can be strategy-ready without a zone prerequisite.
- smc_continuation: candidate requires structure + trigger readiness.
- supply_demand_retest: candidate requires a confirmed zone retest and location evidence.
- price_action: standalone PA candidate remains possible.
- regular_divergence_reversal: requires location + structure; divergence is not standalone.
- david_paul_reverse_divergence: requires location + structure; baseline only, not a claim to reproduce a full proprietary methodology.

This layer does not place orders, size positions, or optimize parameters on historical PnL.
