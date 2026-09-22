from __future__ import annotations

import json
from collections.abc import Mapping
import pandas as pd


def parquet_safe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with nested Python objects encoded as JSON strings.

    PyArrow cannot write empty struct/object dictionaries (e.g. metadata={})
    reliably. Strategy metadata is intentionally opaque at this layer, so JSON
    is the lossless, portable representation for Parquet output.
    """
    out = df.copy()
    for col in out.columns:
        if out[col].dtype != "object":
            continue
        sample = out[col].dropna()
        if sample.empty:
            continue
        if sample.map(lambda x: isinstance(x, Mapping)).any():
            out[col] = out[col].map(
                lambda x: json.dumps(dict(x), sort_keys=True, default=str)
                if isinstance(x, Mapping) else (None if pd.isna(x) else x)
            )
        elif sample.map(lambda x: isinstance(x, (list, tuple, set))).any():
            out[col] = out[col].map(
                lambda x: json.dumps(list(x), default=str)
                if isinstance(x, (list, tuple, set)) else (None if pd.isna(x) else x)
            )
    return out
