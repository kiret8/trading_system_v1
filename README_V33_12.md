# V33.12 — SMC M5 execution-chain calibration

V33.12 corrects the SMC timeframe interpretation used in V33.11.

## Exact chain

- D1: macro/structure context
- H4: directional bias; D1+H4 must align with the setup direction
- H1/M15: liquidity mapping and location (PDH/PDL, PWH/PWL, EQH/EQL)
- M5: killzone sweep → MSS/CHoCH → displacement + FVG
- Entry: 50% of FVG (CE) as a limit order
- Fill: passive M5 touch
- SL: beyond sweep extreme
- TP1: nearest confirmed opposing structure and must be >= 3R
- TP2: next causal HTF liquidity beyond TP1

FVG is mandatory for the SMC chain. An order block is retained as contextual confluence but does not replace the required imbalance.

The implementation is independent and uses public SMC concepts; it does not copy proprietary indicator code.

The CLI prints stage-gate diagnostics so the exact bottleneck can be measured before any backtest.
