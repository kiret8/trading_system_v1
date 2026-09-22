# V33.13.4
- Reworked `_m5_mss_after_sweep_fast` for deterministic causal pivot selection.
- Added prefix-max pivot cache metadata.
- Removed dependence on matching `searchsorted` positions across formation/availability arrays.
- Added regression coverage for non-monotonic formation/availability ordering.
- No SMC rule changes.
