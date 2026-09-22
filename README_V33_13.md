# V33.13 — SMC performance hardening

V33.13 preserves the V33.12 SMC rule semantics and optimizes only the execution path.

## Preserved SMC chain
- D1/H4 HTF bias alignment
- H1/M15 liquidity and location
- M5 London/New York killzone
- M5 liquidity sweep
- M5 MSS/CHoCH
- displacement + mandatory FVG
- 50% FVG/CE limit entry
- M5 fill
- sweep-extreme stop
- TP1 >= 3R
- TP2 causal HTF liquidity

## Performance changes
- numpy-backed timestamp/pivot caches
- precomputed M5 killzone flags
- precomputed M5 20-bar range median for displacement
- vectorized M15 liquidity overlap checks
- vectorized sweep detection
- binary-search MSS pivot lookup
- binary-search prior-structure and liquidity lookup
- avoids repeated full-dataframe scans inside the M15/M5 loop

No strategy-rule relaxation or widening was introduced by this release.
