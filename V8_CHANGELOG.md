# V8 Changelog

- Added causal SMC event engine: FVG, displacement, order-block candidates and liquidity sweeps.
- Added price-action feature engine: candle geometry, rejection, inside/outside bars and engulfing patterns.
- Added batch context runner for H4/H1/M15/M5.
- Added unit tests for SMC and price-action modules.
- Total project test suite: 18 tests passing.

Important: SMC/price-action outputs are evidence/features only. Entry logic, scoring interactions, freshness/mitigation, and exact trade rules remain to be validated on unseen data.
