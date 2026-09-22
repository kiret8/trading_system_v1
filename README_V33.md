# V33 installation

Extract the ZIP into the root of `trading_system_v1`, preserving the `src/`, `tests/`, and `docs/` folders.

### Verify

Activate `.venv`, then from project root:

```powershell
pip install -e .
pytest -q tests/test_v33_schema.py
```

### Run the lifecycle overlay

Supply the actual V32 parquet paths:

```powershell
python -m trading_system.strategy_v33.cli `
  --h4 data/processed/<H4_FILE>.parquet `
  --h1 data/processed/<H1_FILE>.parquet `
  --m15 data/processed/<M15_FILE>.parquet `
  --m5 data/processed/<M5_FILE>.parquet `
  --supply-demand-h1 data/processed/<H1_ZONE_FILE>.parquet `
  --divergence-m15 data/processed/<M15_DIVERGENCE_FILE>.parquet
```

Outputs:
- `data/processed/v33_lifecycle/setup_lifecycle.parquet`
- `data/processed/v33_lifecycle/trade_plans.parquet`

The lifecycle output is the key architectural change: one row per setup identity/stage rather than separate M15 and M5 strategy inventories.
