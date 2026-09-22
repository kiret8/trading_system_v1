# V23 — Setup Qualification Engine

## Added
- Descriptive setup qualification layer for M15/M5.
- Continuation candidate logic using MTF context + location + trigger.
- Reverse candidate logic requiring divergence + location + structure confirmation.
- Hard blocking for incomplete bars, upstream hard blocks, macro/MTF conflict, news lock, and directional conflict.
- Optional merge of zone-retest and news datasets when present.
- Research outputs in `data/processed/setup/`.
- Unit tests for continuation, reverse gating, divergence non-standalone behavior, and hard blocks.

## Design guardrails
- No order placement.
- No automatic BUY/SELL execution.
- Existing confluence thresholds remain research baselines and are not optimized on the full sample.
