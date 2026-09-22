
# V33.9 — Performance Hardened True MTF Lifecycle

V33.8 can become extremely slow on the full multi-year XAUUSD dataset because repeated pandas filters and full-frame event scans were performed once per setup. V33.9 preserves the lifecycle logic while replacing the hot paths with cached timestamp indexes and exact-timestamp signal indexes.

## Use

Stop any V33.8 run with Ctrl+C before installing this version. Then install editable and run the full test suite. The existing V33 CLI command remains unchanged.

## Key changes
- O(log N) causal timeframe windows using cached timestamp arrays.
- Exact-timestamp signal lookup for PA/SMC/structure triggers.
- Avoids rescanning full M15/M5 frames for each origin.
- David Paul M15 stochastic is computed once per run and reused.
- No change to the intended D1 → H4 → H1 → setup → M15 → confirmation → M5 → execution lifecycle.
- No future-data forward filling.
