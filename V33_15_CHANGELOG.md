# V33.15

- Corrected SMC target gating: TP1 is mandatory; TP2 and TP3 are optional.
- Removed TP3 existence and TP3 >= 3R as production execution gates.
- Enforced reward-side and sequential ordering for any supplied TP2/TP3.
- Made TP1 the primary SMC trade-plan target.
- Aligned materialized SMC diagnostics and regression tests with the production semantics.
