# V32 Changelog — Causal Backtest & Trade Construction

- Added a research-only causal backtest engine.
- Evaluates unique trade events using only bars strictly after the event bar.
- Resolves first-touch TP/SL with configurable same-bar policy; default is conservative `stop_first`.
- Supports timeout/end-of-data outcomes.
- Adds spread and slippage cost estimates in R units.
- Produces per-strategy/per-timeframe metrics: trades, wins, losses, win rate, expectancy, profit factor, total R, max drawdown R, average win/loss.
- Added causal Supply/Demand `zone_id`/`distal` attachment for `supply_demand_retest` where a matching retest exists.
- Existing trade-plan baseline remains 2R target and 1% maximum risk; these are research defaults, not optimized parameters.
- No live orders or execution are performed.
