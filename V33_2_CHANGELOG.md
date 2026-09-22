# V33.2 CHANGELOG

- Fixed raw-vs-feature confusion that produced `SETUPS=0` in V33.
- Added automatic loading of existing V32 SMC, structure and price-action parquet layers.
- Added sparse event normalization keyed by exact causal timestamp.
- Added supply/demand zone timestamp normalization (`created_at` -> `timestamp`).
- Updated SMC origin builder to accept the real V32 sparse SMC/structure event schema.
- Updated M15 SMC confirmation to use existing SMC/structure/price-action events rather than expecting dense raw columns.
- Kept the true lifecycle: setup origin -> M15 confirmation -> M5 execution -> one `setup_id` -> one trade plan.
- Added regression tests for feature fusion, zone normalization and future-row protection.
