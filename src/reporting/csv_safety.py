"""Protect exported CSVs against spreadsheet formula injection."""
from __future__ import annotations

import pandas as pd

_DANGEROUS = ("=", "+", "-", "@", "\t", "\r")


def _fix(value: object) -> object:
    if isinstance(value, str) and value.startswith(_DANGEROUS):
        return "'" + value
    return value


def sanitize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Prefix text cells that start with = + - @ so Excel does not execute them as formulas."""
    out = df.copy()
    for col in out.columns:
        if not pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].map(_fix)
    return out


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return sanitize_dataframe(df).to_csv(index=False).encode("utf-8")
