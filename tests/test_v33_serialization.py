import pandas as pd
from trading_system.strategy_v33.serialization import parquet_safe


def test_empty_metadata_dict_becomes_json_string():
    df = pd.DataFrame({"setup_id": ["x"], "metadata": [{}]})
    safe = parquet_safe(df)
    assert safe.loc[0, "metadata"] == "{}"
    assert isinstance(safe.loc[0, "metadata"], str)
