# V14
- Added `flow_context.py` to join causal volume features and prior-session market-profile features into a single context dataset.
- Added explicit flag that `delta_proxy` is not true bid/ask order flow.
- Added value-area position and distance-to-POC context features.
- Kept Supply/Demand equivalence regression coverage from V13.
- No order execution or autonomous trade-decision logic added in this release.
