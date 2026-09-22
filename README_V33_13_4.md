# V33.13.4 — deterministic causal MSS fast path

Fixes the V33.13.x optimized MSS lookup so it no longer relies on correlated
indices between pivot formation and confirmation order. Pivot caches now keep
prefix maxima of formation timestamps, and the MSS query uses confirmation-time
bisect plus the latest causally visible formation pivot. Trading rules are unchanged.
