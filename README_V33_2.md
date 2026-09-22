# V33.2 — Feature-Fused True MTF Lifecycle

V33.2 fixes the V33 integration problem: raw OHLC bars are now kept separate from the existing V32 feature/event parquet layers, and the lifecycle orchestrator loads those layers automatically from the established `data/processed` directory layout.

## Automatic feature inputs

For each timeframe (H4, H1, M15, M5), the CLI auto-loads when present:

- `smc/XAUUSD_<TF>_smc.parquet`
- `structure/XAUUSD_<TF>_structure.parquet`
- `price_action/XAUUSD_<TF>_price_action.parquet`

Supply/Demand and M15 divergence remain explicit because they have different lifecycle semantics:

- `supply_demand/XAUUSD_H1_supply_demand.parquet`
- `divergence/XAUUSD_M15_divergence.parquet`

Sparse event layers are aligned by exact event timestamp. No forward fill is used, so a future event cannot leak into an earlier bar.

## Run

```powershell
pip install -e .
pytest -q

python -m trading_system.strategy_v33.cli `
  --h4 "data/processed/XAUUSD_H4.parquet" `
  --h1 "data/processed/XAUUSD_H1.parquet" `
  --m15 "data/processed/XAUUSD_M15.parquet" `
  --m5 "data/processed/XAUUSD_M5.parquet" `
  --supply-demand-h1 "data/processed/supply_demand/XAUUSD_H1_supply_demand.parquet" `
  --divergence-m15 "data/processed/divergence/XAUUSD_M15_divergence.parquet"
```

Outputs:

- `data/processed/v33_lifecycle/setup_lifecycle.parquet`
- `data/processed/v33_lifecycle/trade_plans.parquet`

This package is an architecture/integration increment, not a final profitability claim.
