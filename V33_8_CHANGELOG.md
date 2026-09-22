# V33.8 CHANGELOG

- Fixed `NameError: context_enabled is not defined` in `trendline_break()`.
- Fixed the same latent `context_enabled` bug in `price_action()`.
- Standardized context enablement to recognize D1/H4/H1 consistently across strategy paths.
- Added integration-style tests proving Trendline Break and Price Action can carry D1/H4/H1 context and produce a trade plan on synthetic data.
- Preserved backward-compatible V33 strategy method signatures.
