# V33.4 CHANGELOG

- Added lifecycle stage history: setup -> confirmation -> execution is now represented by separate rows sharing one setup_id.
- Added terminal-state diagnostics in CLI.
- Removed raw candle direction as a sufficient trigger condition.
- Added event-driven M5 triggers from PA/SMC/structure.
- Tightened M15 SMC confirmation to event evidence.
- Auto-loads V32 context layers: volume, market profile, flow, MTF context and trendlines.
- Added regression tests for stage-history integrity and trigger strictness.
