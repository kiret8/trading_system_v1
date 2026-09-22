# V21 — Zone Retest + Verified Tick-Flow/CVD Research Layer

- Added a dedicated MT5 historical tick client and downloader using the official tick-range API.
- Added explicit MT5 BUY/SELL flag classification for verified signed flow.
- Added bar-aligned CVD with VERIFIED/PARTIAL/UNAVAILABLE status and flow coverage.
- Added descriptive positive/negative delta imbalance features.
- Added Supply/Demand zone-retest event annotation with optional CVD evidence.
- CVD is intentionally optional and is not a standalone trade signal.
- Production logic does not fall back to pretending tick-volume `delta_proxy` is true CVD.
- Added unit tests for tick classification, CVD alignment, and zone-retest/CVD separation.
