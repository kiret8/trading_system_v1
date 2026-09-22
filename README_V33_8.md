# V33.8 — Full MTF Context Hotfix

V33.8 fixes a V33.7 runtime bug in the Trendline Break and Price Action branches where `context_enabled` was referenced before assignment.

It also makes context availability checks consistent across the six strategy paths: D1, H4 and H1 are considered available when any supplied context frame is present, while `run()` always supplies all three.

The core lifecycle remains:

D1 context → H4 directional context → H1 setup/location → M15 confirmation → M5 execution.

No strategy is allowed to silently drop D1/H4/H1 context because of a stale boolean condition.

V33.8 is a research architecture increment; it does not imply profitability and does not enable live trading.
