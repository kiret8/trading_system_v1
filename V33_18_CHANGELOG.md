# V33.18 Changelog

## SMC geometry correction

- Corrected FVG 0%/origin to the proximal retracement boundary.
- Centralized FVG fraction mapping: 0% proximal, 50% CE, 100% distal.
- Kept structural sweep-based SL with configurable XAUUSD price buffer.
- Kept TP1 mandatory and TP2/TP3 optional.
- Prevented micro-swings inside the same FVG from being selected as TP1.
- Improved rejection diagnostics so raw TP prices and R multiples remain visible.
