# V33.19 Changelog

## Changed
- Corrected TP1 target construction so the minimum-R requirement participates in target selection.
- The algorithm now selects the first causal opposing M5/M15 swing that is both outside the FVG and at/above the configured TP1 minimum R.
- This prevents a very close micro-swing from being selected as TP1 and then causing the entire setup to be rejected despite a later valid opposing swing.

## Preserved
- FVG Origin / 0% proximal-boundary entry.
- Structural M5 sweep SL plus configurable XAUUSD buffer.
- TP1 mandatory; TP2/TP3 optional.
- TP3 is never an execution gate.
- Causal, entry-time target selection.
