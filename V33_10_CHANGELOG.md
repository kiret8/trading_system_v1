# V33.10 changelog

- Tightened Price Action origins: named pattern + higher-timeframe key-level location.
- Removed the V33.9 `or True` quality bypass.
- Added causal raw-OHLC detection for pin bars, engulfing, inside-bar breakouts, and break+retest.
- Restricted production Price Action origins to H1; M15 is confirmation and M5 is execution.
- Added PA cooldown deduplication to suppress repeated same-pattern signals during one move.
- Reconstructed V16 trendline breaks from `trendline_kind`, `line_value`, line identity and OHLC because the source schema has no event column.
- Preserved the minimum 3-touch rule for trendline strategies.
- Added regression tests for geometric trendline breaks and strict PA location rules.
- Existing D1/H4/H1 context lifecycle remains intact.
