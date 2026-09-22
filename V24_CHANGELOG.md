# V24 changelog

- Added deterministic research-only Setup Trigger / Entry Model.
- Continuation triggers require qualified setup, retest, aligned structure, and price-action trigger.
- Reversal triggers require qualified reversal candidate, retest, divergence, aligned structure, and price-action trigger.
- Verified tick flow is preferred when available; proxy flow may provide context but is explicitly labeled.
- Entry readiness is a gate for the risk/validation layer only; no order submission or position sizing occurs here.
