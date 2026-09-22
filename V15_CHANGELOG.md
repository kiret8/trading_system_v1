# V15 Changelog

- Added a unified descriptive confluence/context dataset.
- Joins Market Structure, SMC, Price Action, Supply/Demand and Flow Context.
- Adds recent SMC activity counts and zone-location features.
- Explicitly leaves Fundamental, Trendline and Divergence statuses unimplemented (`NA`) rather than treating them as neutral.
- Does not emit entries, orders, or trade decisions.
- Added causal regression coverage for the unified confluence join.
- Fixed pandas boolean handling so the confluence test suite is warning-free on current pandas.
