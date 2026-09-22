V33.20 READY FILES

Replace ONLY these two files in your existing project:

1) src\trading_system\strategy_v33\smc_rules.py
2) src\trading_system\strategy_v33\cli.py

These files are based on the V33.20 SMC patch already used for the successful 64 -> 45 Arbiter run, with ONLY the diagnostic counters added:
- seen_sweep_skips
- seen_pool_skips

The sweep/pool checks are correctly indented. The CLI safely skips list-valued diagnostics and does not duplicate the Arbiter summary lines. No trading rule, Arbiter ranking, TP/SL rule, or execution rule is changed by this diagnostic instrumentation.

After replacement, run:
pytest -q
Then the same V33.20 full CLI command.
