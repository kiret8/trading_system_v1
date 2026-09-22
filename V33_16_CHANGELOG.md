# V33.16

- Changed default SMC entry from 50% FVG CE to FVG origin/start.
- Added configurable XAUUSD structural sweep SL buffer (0.25 price units by default).
- Added wrong-side SL rejection to prevent inverted risk geometry.
- TP1 is mandatory and defaults to minimum 1R.
- TP2 and TP3 are optional; TP3 no longer requires TP2.
- TP3 >= 3R remains descriptive only.
- Added multi-target trade-plan fields and baseline 60/25/15 target allocations with TP1 -> break-even management.
- Updated CLI/package version markers and added V33.16 documentation.
