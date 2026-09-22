# V33.17

- Corrected SMC TP1 selection to the nearest confirmed opposing M5/M15 internal swing relative to the actual FVG-origin entry.
- TP2 now uses the next larger confirmed H1 structure.
- TP3 uses the next causal HTF liquidity pool and remains optional.
- Target selection now occurs at FVG creation rather than the earlier sweep timestamp, eliminating the incorrect structure-time reference.
- Preserved structural sweep-based SL with configurable XAUUSD buffer and wrong-side stop rejection.
- Preserved FVG-origin entry and passive post-FVG M5 fill.
- Added target provenance metadata and regression coverage.
