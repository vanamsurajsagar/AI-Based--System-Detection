"""Cleaning, label normalisation and train/test splitting.

Design notes (leakage prevention):
* Identifier columns (IPs, timestamps, flow ids) are dropped.
* Duplicates are removed BEFORE splitting so identical rows cannot land in both splits.
* Scaling is NOT done here; it lives inside the sklearn Pipeline so the scaler is fitted on
  training data only.
"""
from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import settings

logger = logging.getLogger(__name__)
_NON_ALNUM = re.compile(r"[^A-Za-z0-9 ]+")


def normalize_label(raw: object) -> str:
    """Map a raw dataset label to a clean attack family.

    CIC-IDS2017 labels contain odd characters (e.g. "Web Attack \x96 Brute Force") and many
    sub-variants ("DoS Hulk", "DoS slowloris"). They are collapsed into families.
    """
    text = " ".join(_NON_ALNUM.sub(" ", str(raw)).split())
    low = text.lower()
    if not low or low == "nan":
        return "UNKNOWN"
    if low == "benign":
        return settings.BENIGN_LABEL
    if "web attack" in low:
        return "Web Attack"
    if low.startswith("ddos"):
        return "DDoS"
    if low.startswith("dos"):
        return "DoS"
    if low.replace(" ", "") == "portscan":
        return "PortScan"
    if "patator" in low:
        return "Brute Force"
    if low.startswith("bot"):
        return "Bot"
    if "infiltration" in low:
        return "Infiltration"
    if "heartbleed" in low:
        return "Heartbleed"
    return text


def clean_dataframe(
    df: pd.DataFrame,
    label_col: str = settings.LABEL_COLUMN,
    drop_duplicates: bool = True,
    require_label: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return (cleaned_df, report). Handles whitespace headers, inf/NaN, identifiers, duplicates."""
    report: dict[str, Any] = {"rows_in": int(len(df))}
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()]

    has_label = label_col in df.columns
    if require_label and not has_label:
        raise ValueError(f"Label column '{label_col}' not found. Columns: {list(df.columns)[:10]}...")

    drop_cols = [c for c in df.columns
                 if c != label_col and (c.lower() in settings.IDENTIFIER_COLUMNS or c.endswith(".1"))]
    feature_cols = [c for c in df.columns if c != label_col and c not in drop_cols]
    report["dropped_columns"] = drop_cols

    numeric = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    report["invalid_cells"] = int(numeric.isna().sum().sum())
    out = numeric
    if has_label:
        raw = df[label_col].astype(str)
        mapping = {v: normalize_label(v) for v in raw.unique()}
        out[label_col] = raw.map(mapping)

    before = len(out)
    out = out.dropna(subset=feature_cols)
    report["rows_dropped_invalid"] = int(before - len(out))
    if drop_duplicates:
        before = len(out)
        out = out.drop_duplicates()
        report["rows_dropped_duplicates"] = int(before - len(out))
    out = out.reset_index(drop=True)
    report["rows_out"] = int(len(out))
    logger.info("clean_dataframe: %s", report)
    return out, report


def get_feature_columns(df: pd.DataFrame, label_col: str = settings.LABEL_COLUMN) -> list[str]:
    """Numeric columns that are not the label."""
    return [c for c in df.columns
            if c != label_col and pd.api.types.is_numeric_dtype(df[c])]


def make_binary_target(labels: pd.Series) -> pd.Series:
    """1 = attack, 0 = benign."""
    return (labels != settings.BENIGN_LABEL).astype(int)


def split_train_test(
    df: pd.DataFrame,
    label_col: str = settings.LABEL_COLUMN,
    test_size: float = settings.TEST_SIZE,
    seed: int = settings.RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified split on attack family; falls back gracefully when a class is too small."""
    labels = df[label_col]
    counts = labels.map(labels.value_counts())
    strat = labels.where(counts >= 2, "_rare")
    if (strat.value_counts() < 2).any():
        strat = None
    train, test = train_test_split(df, test_size=test_size, random_state=seed, stratify=strat)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def cap_per_class(df: pd.DataFrame, label_col: str, cap: int, seed: int) -> pd.DataFrame:
    """Down-sample every class to at most `cap` rows (used on the TRAIN split only)."""
    rng = np.random.default_rng(seed)
    keep: list[np.ndarray] = []
    for cls in df[label_col].unique():
        idx = np.flatnonzero((df[label_col] == cls).to_numpy())
        if len(idx) > cap:
            idx = rng.choice(idx, cap, replace=False)
        keep.append(idx)
    return df.iloc[np.sort(np.concatenate(keep))].reset_index(drop=True)
