"""SYNTHETIC flow generator for smoke tests and demos.

!! This is NOT real network traffic and NOT CIC-IDS2017. Metrics obtained on it must never be
!! presented as real results. Column names follow the CIC-IDS2017 convention (a subset).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Fwd Packet Length Mean",
    "Bwd Packet Length Mean", "Flow Bytes/s", "Flow Packets/s", "Flow IAT Mean", "Flow IAT Std",
    "Fwd IAT Mean", "SYN Flag Count", "ACK Flag Count", "PSH Flag Count", "Average Packet Size",
    "Init_Win_bytes_forward", "Init_Win_bytes_backward", "Packet Length Mean",
]
CLASSES = ["BENIGN", "DoS Hulk", "DDoS", "PortScan", "FTP-Patator", "Bot"]
CLASS_WEIGHTS = [0.55, 0.12, 0.12, 0.09, 0.07, 0.05]
_PORTS = {
    "BENIGN": [80, 443, 53, 8080, 22], "DoS Hulk": [80], "DDoS": [80, 443],
    "FTP-Patator": [21, 22], "Bot": [8080, 6667, 443],
}


def generate_synthetic_flows(n: int = 6000, seed: int = 42, inject_noise: bool = True,
                             with_ips: bool = True, with_labels: bool = True) -> pd.DataFrame:
    """Generate `n` synthetic flows with class-dependent log-normal feature profiles."""
    rng = np.random.default_rng(seed)
    profile_rng = np.random.default_rng(1234)  # fixed so class profiles are stable across seeds
    base = profile_rng.normal(4.0, 1.5, len(FEATURES))
    offsets = {c: profile_rng.normal(0, 0.9, len(FEATURES)) for c in CLASSES}

    labels = rng.choice(CLASSES, size=n, p=CLASS_WEIGHTS)
    data = np.empty((n, len(FEATURES)))
    for cls in CLASSES:
        idx = np.flatnonzero(labels == cls)
        mu = base + offsets[cls]
        data[idx] = np.exp(mu + rng.normal(0, 1.1, (len(idx), len(FEATURES))))
        ports = _PORTS.get(cls)
        data[idx, 0] = rng.choice(ports, len(idx)) if ports else rng.integers(1, 65536, len(idx))
    df = pd.DataFrame(data, columns=FEATURES)
    for c in ("SYN Flag Count", "ACK Flag Count", "PSH Flag Count"):
        df[c] = np.round(np.log1p(df[c])).clip(0, 20)

    if inject_noise and n >= 200:
        k = max(1, n // 200)
        df.loc[rng.choice(n, k, replace=False), "Flow Bytes/s"] = np.inf
        df.loc[rng.choice(n, k, replace=False), "Flow Packets/s"] = np.inf
        df.loc[rng.choice(n, k, replace=False), "Flow IAT Std"] = np.nan
    if with_ips:
        df.insert(0, "Source IP", [f"192.0.2.{i}" for i in rng.integers(1, 255, n)])
        df.insert(1, "Destination IP", [f"198.51.100.{i}" for i in rng.integers(1, 255, n)])
    if with_labels:
        df["Label"] = labels
    return df
