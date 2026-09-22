# V30

- Added event-level consolidation for independent strategy candidates.
- Repeated candidate rows from the same strategy/direction are grouped into one `setup_instance_id` when consecutive within the configured timeframe gap.
- Added setup lifecycle metadata: start/end, trigger timestamp, confirmation timestamp, candidate count, evidence summary and duration.
- Added research-only `trade_events` representation: one `SETUP_TRIGGER` event per unique setup instance; no order execution or PnL logic.
- Kept strategies independent; candidates are grouped only within the same strategy and direction.
- Added unit tests for instance grouping and event generation.
