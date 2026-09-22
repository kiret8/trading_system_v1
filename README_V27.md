# V27 — Independent Strategy Framework

V27 replaces the prior one-size-fits-all setup archetype model with independent strategy candidates.

Strategy modules:
- trendline_break
- smc_continuation
- supply_demand_retest
- price_action
- david_paul_reverse_divergence (configurable baseline)
- regular_divergence_reversal

Each strategy produces candidates independently. Confluence, macro/news gates and risk are downstream layers and do not define whether a strategy exists.

The David Paul reverse-divergence module is intentionally a configurable baseline based on publicly described concepts (trend filter + reverse divergence using an oscillator); it is not a claim to reproduce a proprietary/full course methodology.
