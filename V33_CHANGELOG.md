## V33.20 — SMC execution-event arbitration and TP ordering

- Added a deterministic SMC Setup Arbiter after full candidate validation and M5 fill.
- One execution event is defined by `(m5_fill_time, direction, entry_price)` with entry price normalized to 6 decimals.
- Only one SMC candidate is retained per execution event; all discarded candidates are recorded in diagnostics.
- Arbiter ordering: highest validated TP1_R, then liquidity priority (`PWH/PWL > PDH/PDL > EQH/EQL > M15_EQH/M15_EQL`), then sweep depth, then deterministic `setup_id` tie-break.
- Removed the earlier sweep-time-only de-duplication that could discard different liquidity candidates before arbitration. Different liquidity candidates may now reach the arbiter.
- TP1 remains mandatory; TP2 remains optional; TP3 is optional but is only materialized and accepted when TP2 exists.
- Updated diagnostic comparison and regression tests to reject orphan TP3.
- CLI reports arbiter counts and writes `smc_arbiter_rejections.csv` when overlap candidates are discarded.

# V33 — True MTF Strategy Lifecycle Overlay

This is an overlay for the existing V32 project, not a replacement of the working market-data and detector stack.

## Architectural corrections

- One `setup_id` per strategy setup across its full lifecycle.
- Strategy origin is created on the intended higher timeframe; M15 is confirmation and M5 is execution where applicable.
- No independent "M15 trades" plus "M5 trades" for the same setup.
- SMC is treated as a full framework: structure/BOS/CHoCH + liquidity/FVG/displacement/OB concepts, rather than a generic `smc_continuation` signal.
- Supply/Demand lifecycle: H1 zone -> M15 retest -> M5 trigger.
- Divergence lifecycle: M15 divergence -> M5 trigger.
- Stop placement is strategy-specific instead of a universal signal-bar-extreme rule.
- Risk constructor hard-caps `risk_fraction` at 1%.
- Confluence is not used as a universal trade generator.

## Current V33 scope

Implemented and wired:
- SMC lifecycle
- Supply/Demand lifecycle when an H1 zone parquet is supplied
- Regular divergence lifecycle when M15 divergence parquet is supplied

Next integration targets:
- Trendline lifecycle: H1/M15 formation or break -> M5 execution
- Price Action lifecycle: location -> M15/M5 trigger
- David Paul reverse divergence: exact rule set should be formalized before coding, especially trend filter and oscillator settings
- Fundamental/news gate and historical causal news replay
- Single-event backtest engine consuming V33 `trade_plans`

## Important

This overlay is intentionally feature-column driven because the current V32 source tree is not present in the build workspace. It therefore avoids guessing V32 file names and avoids destructive replacement. Merge it into the existing project, then wire the CLI to the exact parquet paths produced by V32.


### V33.1 hotfix — nullable feature safety
- Added scalar-safe boolean coercion for `pandas.NA` / `NaN`.
- Fixed SMC setup-origin evaluation that could raise `TypeError: boolean value of NA is ambiguous`.
- Applied the same safe coercion to M15 FVG checks in the SMC confirmation stage.
- Added regression coverage for nullable SMC feature columns.
