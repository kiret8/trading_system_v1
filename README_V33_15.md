# V33.15 — TP1-required SMC targets

V33.15 preserves the causal V33 SMC entry sequence: D1/H4 context, H1/M15
liquidity/location, M5 killzone sweep, causal MSS/CHoCH, displacement, mandatory
FVG, 50% FVG consequent-encroachment entry, and passive M5 fill after the FVG bar.

Target semantics are corrected:

- TP1 is mandatory and must be on the reward side of entry.
- TP2 is optional; if present, it must be beyond TP1 on the reward side.
- TP3 is optional; if present, it must be beyond TP2 on the reward side.
- TP3 R-multiple is recorded for analysis but is not an execution gate.
- All target identities are selected causally from the setup/sweep context.

The stop remains just beyond the liquidity-sweep extreme.
