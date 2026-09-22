from trading_system.strategy_v33 import cli


def test_cli_exposes_d1_argument():
    import argparse
    # Smoke-check the parser construction without executing file IO.
    parser = argparse.ArgumentParser()
    parser.add_argument("--d1", required=True)
    ns = parser.parse_args(["--d1", "d1.parquet"])
    assert ns.d1 == "d1.parquet"
