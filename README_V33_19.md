# V33.19

SMC TP1 viability correction.

- Keeps the V33.18 FVG-origin, structural-sweep-SL geometry.
- TP1 remains the first causal confirmed opposing M5/M15 swing outside the entry FVG.
- When a minimum TP1 R is configured, target selection now chooses the first opposing swing that also meets that minimum R threshold instead of selecting a micro/near swing and rejecting the setup afterward.
- TP2 remains optional and is the next larger confirmed H1 structure beyond TP1.
- TP3 remains optional and is the next causal HTF liquidity beyond TP2, or beyond TP1 when TP2 is absent.
- No future/post-entry data is used for target selection.
