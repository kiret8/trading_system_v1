# V23 — Setup Qualification

This release adds a descriptive setup qualification layer for M15 and M5. It does not place orders.

## Run

```powershell
pytest
python -m trading_system.analysis.setup_qualification
```

Outputs:
- `data/processed/setup/XAUUSD_M15_setup.parquet`
- `data/processed/setup/XAUUSD_M5_setup.parquet`

The engine can consume existing MTF context plus optional `zone_retests` and `news` datasets when those files exist.
