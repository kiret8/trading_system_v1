# V33.17 — Correct SMC execution geometry

V33.17 corrects target selection timing and structure reference while preserving the V33.16 execution rules.

## Entry
- Default entry is the FVG origin/start (0% boundary) after the displacement bar closes.
- Passive M5 fill starts strictly after the FVG creation bar.

## Stop
- BUY: M5 sweep lowest low minus the configured price buffer.
- SELL: M5 sweep highest high plus the configured price buffer.
- XAUUSD baseline buffer: $0.25.
- Stop must be on the correct side of the selected entry; otherwise the setup is invalid.

## Targets
- TP1 is mandatory. It is the nearest causally confirmed opposing M5/M15 internal swing visible at FVG creation, evaluated against the actual selected entry.
- TP1 must be on the reward side and meet minimum TP1 R (default 1.0R).
- TP2 is optional and uses the next larger confirmed H1 structure beyond TP1.
- TP3 is optional and uses the next causal HTF liquidity pool beyond TP2 when TP2 exists, otherwise beyond TP1.
- TP3 >= 3R is descriptive only and never gates execution.

## Important semantic correction
Targets are no longer selected from the sweep timestamp. They are selected at FVG creation, when the entry order is defined, using only information available at that point in time.
