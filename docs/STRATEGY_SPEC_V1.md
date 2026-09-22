# Trading Strategy Specification V1.0

## Confirmed rules

### Timeframes
- D1: macro context
- H4: directional bias
- H1: setup formation
- M15: confirmation
- M5: execution

### Divergence / Reverse
- Divergence is evaluated on M15 and M5 only.
- Reverse trades are divergence-driven.
- Divergence alone is not sufficient for an entry.
- A reverse setup requires location and structure confirmation.
- The first implementation should support regular divergence; hidden divergence remains a configurable extension.

### Trendlines
- A validated trendline requires at least 3 touches.

### Risk
- Hard maximum risk per trade: 1% of current account equity.
- Position size must be calculated from entry, stop, instrument specification, and monetary loss per unit.
- Broker-specific tick/pip/contract conventions must be normalized before sizing.

### Initial score thresholds
- <75: no trade
- 75-84.99: valid
- 85-89.99: strong
- >=90: A+

These thresholds are starting parameters, not claims of optimality. They must be tested on unseen data.

## Still to formalize
- Exact swing-high/swing-low algorithm
- Exact BOS/CHOCH definitions
- Exact SMC/FVG/order-block definitions
- Exact supply/demand zone construction and freshness rules
- Exact volume/order-flow measurements available from the chosen data feed
- Exact market-profile session definitions
- Exact entry trigger on M5
- Stop-loss placement rules
- Take-profit hierarchy
- News severity classification
- Daily/weekly loss limits
- Correlation/exposure limits
- Instrument universe


## V1.1 quantitative-design changes

- Maximum risk per trade is now hard-capped at 1% of current equity.
- Divergence is restricted to M15 and M5 and is used by the reverse module rather than as a standalone entry trigger.
- The initial weighted score remains a research baseline. Before optimization, related evidence must be tested for overlap so SMC, Supply/Demand, Market Profile and Price Action are not rewarded multiple times for the same underlying event.
- The backtest must preserve information availability at each decision timestamp and include costs/slippage.
- Score thresholds are hypotheses to test, not assumed optimal values.

## V1.2 analysis design

### SMC / Price Action first implementation
- Fair Value Gap (FVG) events are detected only when the third bar closes and are timestamped at that bar, preserving causal availability.
- Displacement is measured against a rolling median of prior bar ranges; the current bar is never included in its own baseline.
- Order-block candidates are derived from the immediately preceding opposite-direction candle to a detected displacement event. They are candidates only; freshness, mitigation and validity remain to be formalized.
- Liquidity sweeps require a previously confirmed structural swing and a wick through that level followed by a close back across it.
- Price-action features include body/range ratios, wick ratios, close location, rejection, inside/outside bars and engulfing patterns.
- These outputs are evidence/features, not standalone trade entries.
