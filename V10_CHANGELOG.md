# V10 CHANGELOG

## Supply/Demand performance fix
- Reworked supply/demand zone lifecycle annotation to use a segment tree over OHLC/close ranges instead of scanning the entire dataframe for every zone.
- Preserves the existing causal semantics and three-touch lifecycle behavior while avoiding the previous quadratic-time behavior that made M15/M5 runs take hours.
- Fixed timezone-safe timestamp indexing for zone creation lookup.
- All project tests pass: 22/22.

V11 preparation notes are in V11_CHANGELOG.md.
