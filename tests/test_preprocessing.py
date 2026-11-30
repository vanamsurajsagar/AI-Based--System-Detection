import numpy as np
import pandas as pd
import pytest

from src.data_processing.preprocess import (cap_per_class, clean_dataframe, get_feature_columns,
                                            make_binary_target, normalize_label, split_train_test)
from src.data_processing.synthetic import generate_synthetic_flows


@pytest.mark.parametrize("raw,expected", [
    ("BENIGN", "BENIGN"), ("DoS Hulk", "DoS"), ("DoS slowloris", "DoS"), ("DDoS", "DDoS"),
    ("PortScan", "PortScan"), ("FTP-Patator", "Brute Force"), ("SSH-Patator", "Brute Force"),
    ("Web Attack \x96 Brute Force", "Web Attack"), ("Web Attack - XSS", "Web Attack"),
    ("Bot", "Bot"), ("Infiltration", "Infiltration"), ("Heartbleed", "Heartbleed"),
    ("", "UNKNOWN"), (np.nan, "UNKNOWN"),
])
def test_normalize_label(raw, expected):
    assert normalize_label(raw) == expected


def test_clean_handles_inf_nan_and_identifiers():
    df = generate_synthetic_flows(n=2000, seed=1)
    cleaned, rep = clean_dataframe(df)
    assert "Source IP" not in cleaned.columns and "Destination IP" not in cleaned.columns
    feats = get_feature_columns(cleaned)
    assert not np.isinf(cleaned[feats].to_numpy()).any()
    assert not cleaned[feats].isna().any().any()
    assert rep["rows_dropped_invalid"] > 0 and rep["rows_out"] == len(cleaned)


def test_clean_strips_header_whitespace_and_removes_duplicates():
    df = pd.DataFrame({" Flow Duration": [1, 1, 2], " Label": ["BENIGN", "BENIGN", "DoS Hulk"]})
    cleaned, rep = clean_dataframe(df)
    assert list(cleaned.columns) == ["Flow Duration", "Label"]
    assert len(cleaned) == 2 and rep["rows_dropped_duplicates"] == 1


def test_clean_requires_label():
    with pytest.raises(ValueError):
        clean_dataframe(pd.DataFrame({"a": [1, 2]}))


def test_binary_target():
    y = make_binary_target(pd.Series(["BENIGN", "DoS", "PortScan"]))
    assert y.tolist() == [0, 1, 1]


def test_split_has_no_row_overlap_and_is_stratified():
    cleaned, _ = clean_dataframe(generate_synthetic_flows(n=3000, seed=3))
    train, test = split_train_test(cleaned)
    assert len(train) + len(test) == len(cleaned)
    merged = pd.concat([train, test]).duplicated().sum()
    assert merged == 0, "identical rows appear in both splits (leakage)"
    assert set(train["Label"]) == set(test["Label"])


def test_cap_per_class():
    df = pd.DataFrame({"x": range(100), "Label": ["A"] * 80 + ["B"] * 20})
    out = cap_per_class(df, "Label", 30, 0)
    assert out["Label"].value_counts().to_dict() == {"A": 30, "B": 20}
