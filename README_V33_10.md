# V33.10 — Price Action + Trendline Calibration

V33.10 is the calibration layer on top of V33.9. It keeps the true MTF lifecycle and tightens two strategy families that were visibly mis-calibrated in V33.9.

## Price Action rules encoded

- D1/H4 provide higher-timeframe trend/structure and major-level context.
- H1 is the primary setup/location timeframe in the lifecycle.
- A setup requires a named PA pattern at/near a key level rather than a generic bullish/bearish candle.
- Supported named patterns: pin bar/rejection, engulfing, inside-bar breakout, break+retest.
- M15 must later produce a PA confirmation event.
- M5 remains the execution timeframe.
- Stops use the M15 confirmation structure in the lifecycle baseline; target remains at least 2R.
- Consecutive duplicate PA signals are cooldown-deduplicated.

## Trendline Break rules encoded

The existing V16 trendline parquet schema has no `event` column. V33.10 reconstructs breaks causally from the line geometry:

- minimum 3 touches remains mandatory;
- resistance break = previous close at/below line, current close above line -> bullish;
- support break = previous close at/above line, current close below line -> bearish;
- the break is derived using only the completed bar and the prior completed bar;
- explicit break-event columns remain supported when present.

## MTF lifecycle

D1 -> H4 -> H1 -> strategy setup -> M15 confirmation -> M5 execution -> one setup_id -> one trade plan.

D1/H4/H1 context is recorded for every strategy path. This release does not turn context alignment into a universal hard gate; strategy-specific filtering will be calibrated after observing the resulting distributions.
