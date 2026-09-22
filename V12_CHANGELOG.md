# V12
- Fixed Supply/Demand equivalence regression caused by timestamp-unit mismatch in optimized annotation.
- Uses pandas DatetimeIndex.searchsorted for causal zone creation lookup, avoiding ns/us storage-unit assumptions.
- Restored exact equivalence with the legacy reference implementation.
- Existing Volume, Market Profile, Structure, SMC, Price Action, and Supply/Demand functionality unchanged.
- Test suite: 25 passed.
