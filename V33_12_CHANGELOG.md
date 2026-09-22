# V33.12

- Moved SMC liquidity sweep / MSS / displacement / FVG detection to M5, matching the user's LTF confirmation/execution rules.
- Kept D1/H4 as hard HTF directional bias.
- Kept H1/M15 as liquidity/location layers.
- Required a causal post-sweep M5 swing break for MSS/CHoCH.
- Required the displacement bar to create a valid FVG.
- Kept 50% FVG consequent-encroachment limit entry and passive M5 fill.
- Added one-time pool consumption and sweep deduplication.
- Added SMC stage-gate diagnostics to CLI output.
- Added regression tests for the new causal M5 MSS logic.
