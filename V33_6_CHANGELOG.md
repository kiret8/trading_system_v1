# V33.6 CHANGELOG

## Added
- Full lifecycle wiring for `trendline_break`.
- Full lifecycle wiring for `price_action`.
- Public-reference baseline implementation for `david_paul_reverse_divergence` using causal Stochastic 14-3-3 and 89 EMA trend filtering.
- Strategy-specific lifecycle tests.

## Preserved
- One `setup_id` per lifecycle.
- At most one trade plan per `setup_id`.
- Existing V33.5 feature fusion and terminal-state ordering.
- 1% maximum risk fraction.

## Important
- This version does not represent an exact reproduction of proprietary David Paul discretionary rules.
- No final performance/backtest claim is made here.
