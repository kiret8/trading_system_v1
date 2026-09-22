# V29 — Strategy-Specific Entry Readiness

V29 adds a strategy-specific entry-readiness layer on top of V28 independent strategy candidates.

## Design

Each strategy keeps its own entry semantics. The layer does not place orders and does not calculate position size.

- Trendline break: the validated break itself can become `ENTRY_READY_REVIEW`.
- Supply/demand retest: a detected retest/rejection candidate can become `ENTRY_READY_REVIEW`.
- Price action: standalone PA trigger can become `ENTRY_READY_REVIEW`.
- SMC continuation: waits when a candidate has evidence but no final trigger.
- Regular divergence reversal: requires location + structure confirmation.
- David Paul reverse divergence: treated as its own reversal strategy and requires context confirmation; this remains a configurable baseline, not a claim of reproducing a full proprietary methodology.

Outputs are written to `data/processed/strategy_entry/`.
