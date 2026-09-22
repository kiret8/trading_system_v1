# V33.13 CHANGELOG

## Performance hardening
- Replaced repeated pandas scans in the SMC M15/M5 chain with cached numpy arrays and binary-search lookups.
- Precomputed M5 killzone membership and displacement range baseline.
- Vectorized liquidity-level overlap and wick-sweep detection.
- Kept the V33.12 rule chain intact.
- Added regression coverage for optimized MSS and causal direction lookup.

## Operational safety
- Existing V33 lifecycle, serialization, and strategy APIs remain backward compatible.
- No backtest behavior should be changed except where V33.12 would previously time out before completing; this release is intended as an execution-performance change.

### V33.13.1 hotfix
- Fixed the V33.13 performance test using a read-only NumPy view from pandas.
- The test now requests an explicit writable copy with `to_numpy(copy=True)`.
- No trading logic or SMC rule behavior changed.
