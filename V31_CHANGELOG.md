# V31 — Risk & Trade Construction

- Added research-only trade geometry from unique setup events.
- Strategy-specific baseline stop anchors.
- Supply/demand zones accept an explicit zone distal when available; otherwise the signal-bar extreme is used as a temporary baseline and is flagged in `stop_basis`.
- Configurable target multiple (default 2R research baseline).
- Hard risk fraction cap remains 1% of current equity.
- Position sizing uses broker symbol tick size/tick value and volume step/min; no universal pip assumptions.
- No live/paper order submission.
