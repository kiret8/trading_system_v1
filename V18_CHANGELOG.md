# V17 CHANGELOG

## Fundamental / News Intelligence Layer
- Added normalized `NewsEvent` schema for scheduled macro events and unscheduled breaking news.
- Added deterministic headline/summary classifier with explicit event type, impact, USD relevance, gold relevance, topics, gold bias, and confidence.
- Added scheduled-news rule: only 3-star calendar events activate the 15-minute pre/post lock by default.
- Added dynamic breaking-news rule for high-impact, high-relevance unscheduled events.
- Added macro-state aggregation with explicit geopolitical, inflation, monetary-policy, energy, USD/gold bias and conflict state.
- Added API adapters for Alpha Vantage News & Sentiment and Trading Economics calendar using environment variables; no credentials are stored in source code.
- Added offline unit tests covering locks, classification, and macro conflict handling.

## Design constraints
- News intelligence is context/evidence; it does not directly emit BUY/SELL decisions.
- A single headline does not automatically redefine the macro regime; events are normalized, weighted, and aggregated over a lookback window.
- Breaking-news classification is intentionally deterministic in V17. An optional external LLM enrichment layer can be added later, but the normalized schema remains the contract.

# V18 change
- Fixed MacroState conflict detection so opposing bullish/bearish gold events are explicitly marked as conflict.
- Preserved V17 news/calendar architecture and 3-star +/-15 minute lock rules.
- Regression suite: 37 passed.
