# V33.7 Change Log

## Fixed
- Added D1 to the required MTF input chain.
- All six strategy families now receive D1/H4/H1 context at setup time.
- Added causal latest-at-or-before context snapshots; no future forward-fill.
- Added explicit context stage rows to lifecycle output for every strategy setup.
- SMC setup origins are now H1-only; H4 is treated as directional context.
- David Paul reverse divergence now forms on H4 and H1, then confirms on M15 and executes on M5.
- Replaced generic David Paul M5 trigger usage with explicit short-term swing-break / four-bar fractal rules.
- Added explicit 89 EMA + Stochastic 14-3-3 reverse divergence fields to David Paul setup records.

## Design note
D1/H4/H1 context is recorded but not yet a universal hard gate. Strategy-specific context gates will be calibrated after observing the V33.7 distributions; forcing all strategies to require perfect alignment at this stage would risk over-filtering.
