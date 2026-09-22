# V33.4 — Hardened MTF Lifecycle

V33.4 fixes the next architectural issue revealed by V33.2/V33.3:
- lifecycle output now records the full stage history instead of only the terminal stage;
- `setup_id` is unique across H4/H1/M15/M5 lifecycle;
- raw OHLC candle color is no longer accepted as an M5 trigger; trigger evidence must come from PA/SMC/structure events;
- M15 SMC confirmation likewise requires feature/event evidence;
- CLI auto-loads the existing V32 volume, market-profile, flow, MTF-context and trendline layers as context inputs;
- trade plans remain one-per-setup;
- Parquet-safe metadata remains enabled.

This is still a research/backtest architecture increment, not a profitability claim.
