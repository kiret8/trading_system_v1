# V33.7 — Correct D1/H4/H1 Context + David Paul MTF lifecycle

V33.7 corrects the MTF role assignment in V33.6.

Every strategy now receives and records a **causal D1/H4/H1 context snapshot** at its setup time:

- **D1** = macro context
- **H4** = directional bias / higher-timeframe market structure
- **H1** = setup context / formation
- **M15** = confirmation
- **M5** = execution

Context is evaluated with latest-at-or-before timestamp alignment only; no future forward-fill is used. Context is currently recorded as structured metadata and is **not automatically a hard gate**. This lets the next calibration phase decide strategy-specific context rules instead of accidentally deleting valid setups.

## Strategy lifecycle roles

- SMC: H1 setup → M15 confirmation → M5 execution, with D1/H4/H1 context.
- Supply/Demand: H1 zone → M15 retest/confirmation → M5 trigger, with D1/H4/H1 context.
- Trendline Break: H1 or M15 break → M15 confirmation → M5 trigger, with D1/H4/H1 context.
- Price Action: H1 or M15 pattern → M15 confirmation → M5 trigger, with D1/H4/H1 context.
- Regular Divergence Reversal: M15 divergence → M5 confirmation/entry trigger, with D1/H4/H1 context.
- David Paul Reverse Divergence: **H4 or H1 reverse-divergence setup → M15 confirmation → M5 execution**, with D1/H4/H1 context.

## David Paul implementation baseline

The engine uses the user's supplied rules:

- bullish: price higher low + oscillator lower low in a rising 89 EMA trend;
- bearish: price lower high + oscillator higher high in a falling 89 EMA trend;
- oscillator: Stochastic 14-3-3;
- M15 confirmation: stochastic confirmation, short-term swing break, or four-bar fractal reversal;
- M5 execution: short-term swing break or four-bar fractal reversal.

The implementation keeps the entry/confirmation variants explicit so they can be tested separately later. The "next candle" rule is not enabled by default because it is more permissive and should be benchmarked independently.

## CLI

```powershell
pip install -e .
pytest -q

python -m trading_system.strategy_v33.cli `
  --d1 "data/processed/XAUUSD_D1.parquet" `
  --h4 "data/processed/XAUUSD_H4.parquet" `
  --h1 "data/processed/XAUUSD_H1.parquet" `
  --m15 "data/processed/XAUUSD_M15.parquet" `
  --m5 "data/processed/XAUUSD_M5.parquet" `
  --supply-demand-h1 "data/processed/supply_demand/XAUUSD_H1_supply_demand.parquet" `
  --divergence-m15 "data/processed/divergence/XAUUSD_M15_divergence.parquet"
```

V33.7 is still a research architecture increment; it is not a profitability claim and does not enable live trading.
