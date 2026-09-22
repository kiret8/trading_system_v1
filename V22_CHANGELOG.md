# V22 Changelog

- Kept verified MT5 BUY/SELL-flag CVD unchanged.
- Added explicit tick-direction flow PROXY for feeds without BUY/SELL flags.
- Proxy uses successive Last price when available, otherwise mid/Bid/Ask.
- Proxy status is always `PROXY` and `flow_verified=False`; it can never masquerade as true CVD.
- Added bar-aligned cumulative proxy flow.
- Zone retest layer can consume optional proxy flow evidence.
- Added regression tests.
