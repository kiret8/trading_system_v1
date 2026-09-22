# V32 — Causal Backtest Layer

This version adds a research-only backtest engine over unique M15/M5 trade events.

Key rules:
- Future bars only; the event bar itself is never used to resolve TP/SL.
- Same-bar TP/SL ambiguity defaults to conservative `stop_first`.
- Spread and slippage are represented as R-cost estimates.
- Strategies are summarized independently.
- Supply/Demand retest plans use the matched zone distal when available.
- No live orders are submitted.

Run:

```powershell
pytest
python -m trading_system.analysis.trade_construction
python -m trading_system.analysis.backtest
```

Outputs are written to `data/processed/backtest/`.
