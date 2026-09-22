V33.18.1 test compatibility hotfix

This patch only updates tests/test_v33_13_smc_semantics.py so its expected FVG-origin semantics match V33.18:
- bullish FVG 0% origin = proximal retracement edge (upper boundary)
- bearish FVG 0% origin = proximal retracement edge (lower boundary)
No production code is changed by this hotfix.
