# V33.16 — SMC execution geometry

V33.16 preserves the causal SMC lifecycle: D1/H4 context, H1/M15 liquidity/location, M5 killzone liquidity sweep, causal MSS/CHoCH, displacement + mandatory FVG, passive M5 execution.

## Entry
- Default entry model is the FVG origin/start (0% into the FVG), not CE.
- The fill must occur strictly after the FVG creation bar.

## Stop
- BUY: below the lowest low of the M5 liquidity sweep.
- SELL: above the highest high of the M5 liquidity sweep.
- XAUUSD baseline price buffer: $0.25, configurable.
- The setup is rejected if the structural stop would be on the wrong side of entry; this prevents inverted risk geometry when the sweep extreme has been reclaimed before entry.

## Targets
- TP1 is mandatory, nearest opposing M5/M15 swing/internal structure, reward-side, and minimum `TP1_R >= 1.0` by default.
- TP2 is optional and must be beyond TP1.
- TP3 is optional; it must be beyond TP2 when TP2 exists, otherwise beyond TP1.
- TP3 >= 3R is descriptive only and never a gate.

## Position management baseline
- Baseline allocation: TP1 60%, TP2 25%, TP3 15% when all three are available.
- At TP1 the remaining position stop moves to break-even.
- TP2 and TP3 fractions are configurable within the requested ranges; unavailable optional targets leave their unallocated remainder under the TP1 break-even management.
